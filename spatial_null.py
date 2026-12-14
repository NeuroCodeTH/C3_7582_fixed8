"""Run the original 16a joint spatial null with the frozen, eight-map C3 ABS model."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

from spatial_backproject_base import backproject, load_atlas, match_templates, order_by_roi, read_table


HERE = Path(__file__).resolve().parent
TAGS = ("m3", "m6", "m12")
OUTCOME = "mrs"
COVARIATES = (
    "gender", "age", "a_nihss", "h_mrs", "h_stroke", "log_volume", "d_hypt", "d_diab", "d_lipid",
    "cst_load(%)", "mean_fdc", "mean_sdc",
)
ENGINE = "16a_fdc_spatial_null_4S156"
ENGINE_SHA = "ebf619e247e432cce982696e4a1e9645bead46ea6b2d840e9d81bc0a5170a115"
ATLAS_SHA = "a0cbe600bd3a8ea4277bcb952919b97c9b0e2607c0dd1f54a926b6de55c5c174"
WORKER_ENGINE = None


def select_file(explicit, candidates, name):
    if explicit is not None:
        candidates = [explicit]
    paths = [Path(candidate).expanduser().resolve() for candidate in candidates]
    existing = next((path for path in paths if path.is_file()), None)
    if existing is None:
        raise FileNotFoundError(f"{name} not found; checked: {', '.join(map(str, paths))}")
    return existing


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def resolve_legacy(args):
    root = (args.legacy_root or args.project_root / "C3_CV").expanduser().resolve()
    cv = [HERE / "legacy" / "core", HERE, HERE / "legacy_analysis", HERE / "legacy",
          *HERE.parents, root / "fdc_nt_cv_sas"]
    core = select_file(args.cv_code_dir / "08_run_repeated_cv.py" if args.cv_code_dir else None,
                       [folder / "08_run_repeated_cv.py" for folder in cv], "Original C3 CV code")
    script_candidates = (root / f"{ENGINE}.py", root / "tran_17" / f"{ENGINE}.py")
    requested = select_file(args.script16, script_candidates, "The released 16a spatial-null engine (--script16)")
    copies = (requested,) if args.script16 else tuple(p for p in script_candidates if p.is_file())
    script = next((path for path in copies if hashlib.sha256(
        path.read_bytes().replace(b"\r\n", b"\n"),
    ).hexdigest() == ENGINE_SHA), None)
    if script is None:
        raise ValueError(f"No 16a copy with validated Analysis17 SHA-256 at {copies}; use --script16.")
    fit = select_file(args.legacy_15e, (root / "15e_gb2_14cov.py", script.parent / "15e_gb2_14cov.py",
                                       root / "tran_17" / "15e_gb2_14cov.py"),
                      "Original 15e dependency (--legacy-15e)")
    return root, core, script, fit


def load_legacy(paths):
    root, core_path, script, fit = paths
    sys.path[:0] = list(dict.fromkeys(map(str, (core_path.parent, root, script.parent, fit.parent))))
    engine = load_module(ENGINE, script)
    engine.ROOT, engine.PROJECT, engine.SAS = root, root.parent, root / "fdc_nt_cv_sas"
    engine.REF = engine.SAS / "results_full_cohort_fixed9" / "recomputed_cst_both_means"
    engine.m = load_module("15e_gb2_14cov", fit)
    engine.ASSETS = engine.unpack_assets()
    return engine, engine.read_geometry()


def read_basis(args, features, weights, engine):
    pet = order_by_roi(read_table(args.templates), args.templates)
    columns = match_templates(pet, features, args.column_map)
    patterns = pet[columns].to_numpy(dtype=float)
    map_values = backproject(patterns, weights)
    if not np.allclose(map_values, engine.build_map(patterns, weights), equal_nan=True, atol=1e-8, rtol=1e-8):
        raise ValueError("The 16a observed map does not reproduce the C3 4S156 backprojection.")
    if args.projection_map is not None:
        expected = order_by_roi(read_table(args.projection_map), args.projection_map, ("roi",))
        if not np.allclose(map_values, expected["risk_map_z"], equal_nan=True, atol=1e-8, rtol=1e-8):
            raise ValueError("Projected risk-map CSV refers to a different formula or PET data.")
    return np.column_stack((patterns, map_values)), columns


def verify_geometry(args, geometry):
    atlas, labels = load_atlas(args.atlas)
    if hashlib.sha256(args.atlas.read_bytes()).hexdigest() != ATLAS_SHA:
        standard, voxels = load_atlas(HERE / "spatial_atlas_4S156.nii.gz")
        if not np.array_equal(atlas.affine, standard.affine) or not np.array_equal(labels, voxels):
            raise ValueError("Atlas differs from the 4S156 MNI152NLin6Asym 1-mm volume used by the null engine.")
    annotation = order_by_roi(read_table(args.labels, sep="\t"), args.labels, ("index",))
    if (not np.array_equal(geometry["roi"], np.arange(1, 157))
            or not np.array_equal(geometry["label"], annotation["label"])
            or not np.array_equal(geometry["voxels"], np.bincount(labels.ravel())[1:])):
        raise ValueError("16a geometry ROI order, labels or volumes do not match the projection atlas.")


def read_models(path, features, coef, intercept, model):
    table = read_table(path)
    required = {"id", "timepoint", *COVARIATES, *features}
    if not required.issubset(table):
        raise ValueError(f"{path}: missing C3 model columns {sorted(required - set(table))}.")
    if set(table["timepoint"]) != set(TAGS):
        raise ValueError(f"{path}: expected separate m3, m6 and m12 rows.")
    table = table.rename(columns={"outcome": OUTCOME}) if OUTCOME not in table and "outcome" in table else table
    if OUTCOME not in table:
        if not all(f"{tag}_mrs" in table for tag in TAGS):
            raise ValueError(f"{path}: supply mrs or the three visit-specific mRS columns.")
        table[OUTCOME] = np.nan
        for tag in TAGS:
            is_visit = table["timepoint"].eq(tag)
            table.loc[is_visit, OUTCOME] = table.loc[is_visit, f"{tag}_mrs"]
    table["id"] = model.normalize_id(table["id"])
    if table["id"].isna().any() or table.duplicated(["id", "timepoint"]).any():
        raise ValueError(f"{path}: invalid or duplicate visit-specific patient IDs.")
    table[OUTCOME] = model.valid_mrs(table[OUTCOME])
    table[list(features)] = table[list(features)].apply(pd.to_numeric, errors="raise")
    table = table.set_index("id")
    ready = table[[OUTCOME, *COVARIATES, *features]].notna().all(axis=1)
    complete = table.loc[ready].copy()
    ids = pd.Index(complete.index.unique(), name="id")
    recorded_score = next((column for column in ("pc1_in_frozen_sd", "frozen_pc1", "pc1_unit")
                           if column in complete), None)
    if recorded_score is not None and not np.allclose(
        complete[list(features)].to_numpy(float) @ coef + intercept,
        complete[recorded_score].to_numpy(float), atol=1e-8, rtol=1e-8,
    ):
        raise ValueError(f"{path}: C3 model PC1 values disagree with the formula.")

    design, expected, counts = [], {}, {}
    for tag in TAGS:
        rows = complete.loc[complete["timepoint"].eq(tag)]
        if len(rows) < 20 or rows[OUTCOME].nunique() < 2:
            raise ValueError(f"{tag}: insufficient complete C3 rows or observed mRS levels.")
        y, x, dropped = model.build_design(rows, OUTCOME, list(COVARIATES))
        if dropped or not y.index.equals(rows.index) or not np.isfinite(x.to_numpy(float)).all():
            raise ValueError(f"{tag}: the spatial-null base model dropped terms or changed the C3 sample: {dropped}.")
        ix = ids.get_indexer(rows.index)
        design.append((tag, ix, y.to_numpy(int), x.to_numpy(float)))
        expected[tag] = rows[list(features)].to_numpy(float)
        counts[tag] = {"input_rows": int(table["timepoint"].eq(tag).sum()), "n_model": len(rows)}
    return ids, design, expected, counts


def bind_statistics(engine, geometry, patient_roi, basis, weights, design):
    null = engine.JointNull(geometry, np.asarray(engine.ASSETS["nonctx"], dtype=float), basis[:, :-1], weights, "mixed")
    projection = engine.Projection(patient_roi, basis, geometry, "all")
    contexts = [(tag, ix, engine.prepare_ordinal(y, x)) for tag, ix, y, x in design]
    return null, projection, contexts


def init_worker(paths, patient_roi, basis, weights, design, coef, intercept, seed):
    global WORKER_ENGINE
    WORKER_ENGINE, geometry = load_legacy(paths)
    null, projection, contexts = bind_statistics(WORKER_ENGINE, geometry, patient_roi, basis, weights, design)
    WORKER_ENGINE.init_worker(null, projection, coef, intercept, contexts, 2, seed)


def trial(index):
    return WORKER_ENGINE.trial(index)


def check_observed_scores(raw, design, expected, coef, intercept):
    if raw.ndim != 2 or raw.shape[1] != len(coef) + 2 or not np.isfinite(raw).all():
        raise ValueError("The original equal-weight projection produced invalid PC1 or map-similarity values.")
    diagnostics = []
    for tag, ix, _, _ in design:
        features_z = raw[ix, 2:]
        z_obs = expected[tag]
        delta = float(np.max(np.abs(features_z - z_obs)))
        pc_delta = float(np.max(np.abs(raw[ix, 0] - (z_obs @ coef + intercept))))
        if not np.allclose(features_z, z_obs, atol=1e-6, rtol=1e-6) or not np.allclose(
            raw[ix, 0], z_obs @ coef + intercept, atol=1e-6, rtol=1e-6,
        ):
            raise ValueError(f"{tag}: original C3 Fisher Z or PC1 differs from the null inputs; maximum feature difference {delta:.5g}.")
        diagnostics.append({"timepoint": tag, "n_model": len(ix), "feature_max_error": delta, "pc1_max_error": pc_delta})
    return pd.DataFrame(diagnostics)


def check_observed_lrt(path, observed, diagnostics):
    if path is None:
        return
    ref = read_table(path).set_index("timepoint", verify_integrity=True).loc[list(TAGS)]
    actual_n = diagnostics["n_model"].to_numpy()
    if not np.array_equal(ref["n_model"].to_numpy(), actual_n) or not np.allclose(
        ref["lrt_chi2"].to_numpy(float), observed[:, 0], atol=1e-5, rtol=1e-5,
    ):
        raise ValueError(f"{path}: the spatial test did not reproduce the primary C3 PC1 analysis N and LRT.")


def input_digest(args, paths, core):
    files = [args.formula, args.templates, args.column_map, args.atlas, args.labels, args.model_inputs,
             args.fdc_roi, *paths[1:], Path(__file__), HERE / "spatial_backproject_base.py"]
    files.extend(path for path in (args.projection_map, args.observed_effects) if path is not None)
    files.extend(sorted((paths[1].parent / "upstream").glob("*.py")))
    state = {
        "sha256": {str(path.resolve()): core.sha256(path) for path in files},
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "pandas", "scipy", "statsmodels")},
        "seed": args.seed,
        "null_method": "16a mixed joint map randomization; frozen C3 4S156 ABS eight-map formula",
    }
    state["digest"] = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    return state


def collect_trials(args, engine, paths, state, patient_roi, basis, weights, design, coef, intercept):
    cache = args.output_dir / "spatial_checkpoints"
    cache.mkdir(exist_ok=True)
    done = engine.collect(cache, state["digest"], args.permutations)
    todo = [index for index in range(1, args.permutations + 1) if index not in done]
    if todo:
        params = (paths, patient_roi, basis, weights, design, coef, intercept, args.seed)
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(args.jobs, len(todo)), mp_context=context,
                                 initializer=init_worker, initargs=params) as pool:
            for start in range(0, len(todo), 100):
                batch = list(pool.map(trial, todo[start:start + 100], chunksize=1))
                failed = [(record[0], record[-1]) for record in batch if record[-1] is not None]
                if failed:
                    engine.dumpj(args.output_dir / "failed_permutations.json", {"failures": failed})
                    raise RuntimeError(f"Spatial permutation fit failed; see failed_permutations.json: {failed[0]}")
                block = cache / f"block_{batch[0][0]:06d}_{batch[-1][0]:06d}.npz"
                engine.write_checkpoint(block, batch, state["digest"])
                print(f"C3 spatial permutations {len(done) + start + len(batch)}/{args.permutations}", flush=True)
        done = engine.collect(cache, state["digest"], args.permutations)
    if set(done) != set(range(1, args.permutations + 1)):
        raise RuntimeError("Incomplete or conflicting spatial checkpoints.")
    return [done[index] for index in range(1, args.permutations + 1)]


def summarize(null_stats, observed, design, names):
    count = len(null_stats)
    exceed = (null_stats >= observed[None, :, :] - 1e-9).sum(axis=0)
    p = (exceed + 1) / (count + 1)
    maximum = null_stats.max(axis=(1, 2))
    rows = []
    for i, (tag, ix, _, _) in enumerate(design):
        for j, name in enumerate(names):
            values = null_stats[:, i, j]
            rows.append(dict(timepoint=tag, score=name, n_model=len(ix), lrt=observed[i, j],
                             p_ordinary_lrt=chi2.sf(observed[i, j], 1), n_null=count,
                             null_median=np.median(values), null_p95=np.quantile(values, .95),
                             exceed=int(exceed[i, j]), p_spatial=p[i, j],
                             p_maxT6=(1 + int((maximum >= observed[i, j] - 1e-9).sum())) / (count + 1),
                             mcse=np.sqrt(p[i, j] * (1 - p[i, j]) / (count + 1))))
    result = pd.DataFrame(rows)
    result["p_holm6"] = multipletests(result["p_spatial"], method="holm")[1]
    return result


def save_trials(args, engine, core, paths, state, patient_roi, basis, features, weights, design, coef,
                intercept, null, observed, diag, columns, counts):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with core.output_lock(args.output_dir):
        results_dir = args.output_dir / f"perm_{args.permutations}"
        results_dir.mkdir(exist_ok=True)
        completion = results_dir / "completed.json"
        if completion.exists():
            if json.loads(completion.read_text(encoding="utf-8"))["digest"] != state["digest"]:
                raise ValueError("This spatial output already contains a different input or seed; select a new output directory.")
            if (results_dir / "spatial_results.csv").is_file():
                print(f"Verified completed spatial run: {results_dir}", flush=True)
                return
        records = collect_trials(args, engine, paths, state, patient_roi, basis, weights, design, coef, intercept)
        statistics = np.stack([record[0] for record in records])[:, :, :, 0]
        moran = np.stack([record[1] for record in records])
        angles = np.array([record[2] for record in records])
        fixed = np.array([record[3] for record in records])
        n_unique = len({str(record[4]) for record in records})
        if n_unique < 2 or statistics.shape != (args.permutations, len(TAGS), 2) or not np.isfinite(statistics).all():
            raise ValueError("Invalid spatial simulations or no effective spatial randomization.")
        names = tuple(engine.FIT_KEYS)
        summary = summarize(statistics, observed, design, names)
        trials = pd.DataFrame(statistics.reshape(args.permutations, -1),
                              columns=[f"{tag}_{name}" for tag in TAGS for name in names])
        trials.insert(0, "replicate", range(1, args.permutations + 1))
        trials["cortex_mean_assignment_degrees"] = angles
        trials["cortex_fixed_roi"] = fixed
        core.write_csv(results_dir / "spatial_results.csv", summary)
        core.write_csv(results_dir / "null_lrt.csv", trials)
        core.write_csv(results_dir / "observed_reproduction.csv", diag)
        core.write_csv(results_dir / "randomization_blocks.csv", pd.DataFrame(null.scopes))
        engine.qcs(null, moran, angles, fixed, results_dir, features + ["risk_map"])
        core.write_json(completion, {**state, "n_null": args.permutations, "unique_map_sets": n_unique,
                                     "n_features": len(features), "pet_columns": dict(zip(features, columns)),
                                     "sample_counts": counts})
    print(f"Spatial null results: {results_dir}", flush=True)


def run_null(args, formula, features, weights):
    if args.permutations < 2 or args.jobs < 1 or args.seed < 0:
        raise ValueError("Require at least two permutations, one worker and a nonnegative seed.")
    paths = resolve_legacy(args)
    engine, geometry = load_legacy(paths)
    sys.path.insert(0, str(paths[1].parent))
    core = load_module("08_run_repeated_cv", paths[1])
    model = core.get_upstream()["06"]
    model.known_continuous_covariates.add("mean_sdc")
    verify_geometry(args, geometry)
    basis, columns = read_basis(args, features, weights, engine)
    intercepts = formula["unit_pc1_intercept"].to_numpy(float)
    coef = formula["unit_pc1_fisher_z_weight"].to_numpy(float)
    if not np.isfinite(coef).all() or not np.isfinite(intercepts).all() or not np.all(intercepts == intercepts[0]):
        raise ValueError("Invalid frozen PC1 score coefficients or intercept.")
    intercept = float(intercepts[0])
    ids, design, expected, counts = read_models(args.model_inputs, features, coef, intercept, model)
    patient_roi = np.abs(np.asarray(engine.fdc_table(args.fdc_roi, ids), dtype=float))
    if patient_roi.shape != (len(ids), 156) or np.isinf(patient_roi).any():
        raise ValueError("The original C3 FDC ROI matrix is not aligned with the visit models.")
    null, projection, contexts = bind_statistics(engine, geometry, patient_roi, basis, weights, design)
    raw = projection.score(basis, coef, intercept)
    diag = check_observed_scores(raw, design, expected, coef, intercept)
    observed = np.asarray(engine.tests_for(raw, contexts, 2))[:, :, 0]
    if observed.shape != (len(TAGS), 2) or not np.isfinite(observed).all():
        raise ValueError("Invalid observed spatial LRT results.")
    check_observed_lrt(args.observed_effects, observed, diag)
    print(diag.to_string(index=False), flush=True)
    if args.audit:
        return

    state = input_digest(args, paths, core)
    save_trials(args, engine, core, paths, state, patient_roi, basis, features, weights, design, coef,
                intercept, null, observed, diag, columns, counts)
