#!/usr/bin/env python3
"""Fit the fixed-eight C3 primary PCA, or matched direction, modality and atlas comparisons."""
from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
CORE = HERE / "legacy" / "core"
TAGS = ("m3", "m6", "m12")
ATLAS = "4S156"
ATLASES = (ATLAS, "4S256", "4S356")
ALIASES = {
    "5ht1a_way_hc36_savli": "5HT1A", "5ht1b_p943_hc65_gallezot": "5HT1B",
    "5ht2a_cimbi_hc29_beliveau": "5HT2A", "5ht6_gsk_hc30_radhakrishnan": "5HT6",
    "5htt_dasb_hc100_beliveau": "5HTT", "a4b2_flubatine_hc30_hillmer": "A4B2",
    "gabaa-bz_flumazenil_hc16_norgaard": "GABAA_BZ", "mglur5_abp_hc22_rosaneto": "mGluR5",
}
FEATURES = list(ALIASES)
DEFAULT_LESION = Path("/data02/linzhenzong/c3/Lesion_NT_4S156/04_lesion_NT_Z_matrix.csv")
COMPARISONS = {
    "directions": (("ABS", "FDC-ABS–NT"), ("POS", "FDC-POS–NT"), ("NEG", "FDC-NEG–NT")),
    "modalities": (("FDC_ABS", "FDC-ABS–NT"), ("SDC", "SDC–NT"), ("LESION", "Lesion–NT")),
    "atlases": tuple((atlas, atlas) for atlas in ATLASES),
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("full_pca", *COMPARISONS))
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--selection-results", type=Path, default=HERE / "selection_bonferroni39.csv")
    parser.add_argument("--baseline-sas", type=Path)
    parser.add_argument("--sdc-mean-csv", type=Path, help="Override the 4S156 mean SDC source.")
    parser.add_argument("--fdc-root", type=Path)
    parser.add_argument("--sdc-root", type=Path)
    parser.add_argument("--sdc-nt-csv", type=Path)
    parser.add_argument("--lesion-fisher-z", type=Path, default=DEFAULT_LESION)
    parser.add_argument("--lesion-id-col")
    parser.add_argument("--lesion-id-regex")
    for mode in ("abs", "pos", "neg"):
        parser.add_argument(f"--{mode}-fisher-z", type=Path, help=f"Override the 4S156 {mode.upper()} direction table.")
    return parser.parse_args()


def bind_inputs(args):
    source = args.source_run.expanduser().resolve(strict=True)
    manifest = json.loads((source / "inputs/input_manifest.json").read_text(encoding="utf-8-sig"))
    if manifest["clinical"]["n_total"] != 7582:
        raise ValueError("The source run must be the expanded C3 clinical roster of 7,582.")
    args.fdc_root = args.fdc_root or args.project_root / "C3/FDC_NT_ABS_POS_NEG"
    args.sdc_root = args.sdc_root or args.project_root / "C3/C3_SDC_NT"
    args.sdc_mean_csv = args.sdc_mean_csv or args.sdc_root / ATLAS / "SDC_mean_matrix_4S156.csv"
    args.sdc_nt_csv = args.sdc_nt_csv or args.sdc_root / ATLAS / "SDC_NT_FisherZ_4S156.csv"
    inputs = source / "inputs"
    paths = dict(clinical_csv1=inputs / "clinical_model.csv", clinical_csv2=inputs / "clinical_supplement.csv",
                 cst_load_csv=inputs / "cst.csv", baseline_sas=args.baseline_sas or args.project_root /
                 "C3_CV/c3_bl_v1y_210714.sas7bdat", sdc_mean_csv=args.sdc_mean_csv,
                 **{f"{tag}_fdnt": inputs / manifest["visits"][tag] for tag in TAGS})
    missing = [f"{key}: {value}" for key, value in paths.items() if not value.is_file()]
    if missing:
        raise FileNotFoundError("Missing C3 modeling inputs:\n  " + "\n  ".join(missing))
    return source, paths, manifest.get("prepared_sha256", {})


def load_packages():
    sys.path.insert(0, str(CORE))
    core = import_module("08_run_repeated_cv")
    effects = import_module("11_fold_effects_freeze9")
    analysis = import_module("18_lesion_nt_fixed9")
    atlas = import_module("c3_fixed9_atlas_inputs")
    return core, effects, analysis, atlas


def verify_panel(path, upstream, pd, np):
    table = pd.read_csv(path)
    candidates = {name.lower() for name in upstream["04"].feature_cols}
    keys = set(zip(table.timepoint, table.feature))
    if len(table) != 39 or keys != {(tag, name) for tag in TAGS for name in candidates}:
        raise ValueError("The discovery selection table must contain one result for each of the 39 tests.")
    raw = table.p_wald.to_numpy(float)
    corrected = np.minimum(1, 39 * raw)
    if (not table.status.eq("ok").all() or not (np.isfinite(raw) & (raw >= 0) & (raw <= 1)).all()
            or not np.allclose(corrected, table.p_bonferroni_39, rtol=1e-7, atol=1e-14)
            or set(table.loc[corrected <= 0.05, "feature"]) != set(FEATURES)):
        raise ValueError("The eight-map panel must match the union of all globally corrected significant maps.")


def load_reference(core, upstream, paths):
    parser = argparse.ArgumentParser(add_help=False)
    core.add_input_args(parser)
    options = parser.parse_args([])
    vars(options).update(paths, sas_id_col="code_n")
    frames = core.load_inputs(options, upstream)
    if any(frame.attrs["audit"]["n_clinical_roster"] != 7582 for frame in frames.values()):
        raise ValueError("The prepared clinical CSVs do not reproduce the expanded 7,582-person roster.")
    return frames


def pooled_abs(frames, effects):
    return effects._freeze_matrices(frames, FEATURES, "ABS", TAGS)[1]


def fisher_z(path, atlas):
    return atlas._features(atlas._patients(path, allow_unnamed_id=True), path, ALIASES)


def lesion_features(args, analysis, atlas, model, pd):
    path = args.lesion_fisher_z.expanduser().resolve(strict=True)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [text.strip().lower() for text in next(analysis.csv.reader(stream), [])]
    if headers and not headers[0]:
        headers[0] = analysis.INDEX_HEADER
    if not headers or not all(headers) or len(set(headers)) != len(headers):
        raise ValueError(f"{path}: missing or duplicated CSV headers.")
    if args.lesion_id_col:
        candidates = [name for name in headers if name == args.lesion_id_col.strip().lower()]
    else:
        candidates = [name for name in headers if analysis.compact(name) in analysis.ID_HEADERS]
        if not candidates and headers[0] == analysis.INDEX_HEADER:
            candidates = [headers[0]]
    if len(candidates) != 1:
        raise ValueError(f"{path}: specify the lesion patient ID column with --lesion-id-col.")
    id_column = candidates[0]
    raw = pd.read_csv(path, header=0, names=headers, dtype=str, encoding="utf-8-sig")
    ids, _ = analysis.normalize_lesion_ids(raw.pop(id_column), path, id_column, args.lesion_id_regex, model)
    raw.index = pd.Index(ids, name="id")
    return atlas._features(raw, path, ALIASES)


def comparisons(args, abs_matrix, atlas, analysis, model, pd):
    mean_sdc = atlas.read_mean_sdc(args.sdc_mean_csv, ATLAS)
    sources = {"mean_sdc_4S156": args.sdc_mean_csv}
    if args.stage == "full_pca":
        return {"ABS": abs_matrix}, {"ABS": {"mean_sdc": mean_sdc}}, sources
    if args.stage == "directions":
        paths = {mode: getattr(args, f"{mode.lower()}_fisher_z") or args.fdc_root / ATLAS /
                 f"FDC_{mode}_NT_FisherZ_{ATLAS}.csv" for mode in ("ABS", "POS", "NEG")}
        if len({path.resolve() for path in paths.values()}) != 3:
            raise ValueError("ABS, POS and NEG must use distinct source files.")
        matrices = {mode: fisher_z(path, atlas) for mode, path in paths.items()}
        return matrices, {mode: {"mean_sdc": mean_sdc} for mode in matrices}, {**sources, **paths}
    if args.stage == "modalities":
        if args.sdc_nt_csv.resolve() == args.lesion_fisher_z.resolve():
            raise ValueError("SDC and lesion inputs must be different files.")
        matrices = {"FDC_ABS": abs_matrix, "SDC": fisher_z(args.sdc_nt_csv, atlas),
                    "LESION": lesion_features(args, analysis, atlas, model, pd)}
        return matrices, {mode: {"mean_sdc": mean_sdc} for mode in matrices}, {
            **sources, "SDC": args.sdc_nt_csv, "LESION": args.lesion_fisher_z}

    matrices = {ATLAS: abs_matrix}
    means = {ATLAS: {"mean_sdc": mean_sdc}}
    for name in ATLASES[1:]:
        folder = args.fdc_root / name
        z_path = folder / f"FDC_ABS_NT_FisherZ_{name}.csv"
        fdc_path = folder / f"FDC_ABS_ROI_mean_{name}.csv"
        sdc_path = args.sdc_root / name / f"SDC_mean_matrix_{name}.csv"
        _, n_roi = atlas._atlas(name)
        means[name] = {"mean_fdc": atlas._parcel_means(atlas._patients(fdc_path), fdc_path, n_roi)
                       .mean(axis=1, skipna=True), "mean_sdc": atlas.read_mean_sdc(sdc_path, name)}
        matrices[name] = fisher_z(z_path, atlas)
        sources.update({name: z_path, f"mean_fdc_{name}": fdc_path, f"mean_sdc_{name}": sdc_path})
    return matrices, means, sources


def matched_samples(frames, matrices, means, covariates, pd):
    roster = pd.Index(sorted(set().union(*(frame.index for frame in frames.values()))), name="id")
    coverage = pd.DataFrame({mode: matrix.reindex(roster)[FEATURES].notna().all(axis=1)
                             for mode, matrix in matrices.items()})
    common = coverage.index[coverage.all(axis=1)]
    if len(common) < 2 or any(matrix.loc[common, FEATURES].nunique().lt(2).any() for matrix in matrices.values()):
        raise ValueError("The common PCA roster is insufficient or includes a constant feature.")
    rows, samples = [], {}
    for tag, frame in frames.items():
        outcome = f"{tag}_mrs"
        base = frame.loc[frame.index.isin(common)].copy()
        designs = {mode: base.assign(**means[mode])[[outcome, *covariates]] for mode in matrices}
        valid = pd.DataFrame({mode: design.notna().all(axis=1) for mode, design in designs.items()}).all(axis=1)
        for mode, design in designs.items():
            samples[mode, tag] = design.loc[valid].copy()
        n_levels = base.loc[valid, outcome].nunique()
        rows.append(dict(timepoint=tag, n_visit_roster=len(frame), n_valid_mrs=int(frame[outcome].notna().sum()),
                         n_common_pca=len(common), n_visit_in_common_pca=len(base),
                         n_model=int(valid.sum()), n_mrs_levels=n_levels,
                         **{f"n_complete_8_{mode}": int(coverage.loc[frame.index, mode].sum()) for mode in matrices}))
        if valid.sum() < 20 or n_levels < 2:
            raise ValueError(f"{tag}: insufficient complete cases on the common comparison roster.")
    return common, samples, pd.DataFrame(rows)


def freeze(matrix, ids, mode, pca, pd, np):
    features = matrix.loc[ids, FEATURES]
    fit = pca.run_pca(features)
    mean, scale = np.asarray(fit["scaler_mean"]), np.asarray(fit["scaler_scale"])
    center = np.asarray(fit["x_scaled"]).mean(axis=0)
    weight = np.asarray(fit["components"])[0]
    anchor = float(weight.sum() / np.sqrt(len(weight)))
    if abs(anchor) <= 1e-8 or not np.isfinite(anchor):
        raise ValueError(f"{mode}: cannot orient PC1 with the original equal-positive anchor.")
    sign = 1 if anchor > 0 else -1
    weight = weight * sign
    raw = np.asarray(fit["scores"])[:, 0] * sign
    raw_mean, raw_sd = float(raw.mean()), float(raw.std(ddof=1))
    coefficient = weight / scale
    intercept = float(-(weight * (mean / scale + center)).sum())
    if raw_sd <= 0 or not np.isfinite(np.r_[coefficient, intercept, raw_sd]).all():
        raise ValueError(f"{mode}: invalid PCA scaling or intercept.")
    unit = (raw - raw_mean) / raw_sd
    unit_coefficient, unit_intercept = coefficient / raw_sd, (intercept - raw_mean) / raw_sd
    if not np.allclose(features.to_numpy() @ unit_coefficient + unit_intercept, unit, rtol=1e-8, atol=1e-9):
        raise ValueError(f"{mode}: freezing PC1 failed exact score reconstruction.")
    formula_id = f"{mode}_pooled_fixed8"
    formula = pd.DataFrame(dict(formula_id=formula_id, mode=mode, formula_scope="pooled",
                                feature_order=range(1, len(FEATURES) + 1), feature=FEATURES,
                                fisher_z_mean=mean, fisher_z_scale_ddof0=scale, pca_center_z=center,
                                oriented_pc1_weight=weight, raw_fisher_z_weight=coefficient,
                                raw_pc1_intercept=intercept, raw_pc1_mean=raw_mean, raw_pc1_sd_ddof1=raw_sd,
                                unit_pc1_fisher_z_weight=unit_coefficient, unit_pc1_intercept=unit_intercept))
    scores = pd.Series(unit, index=ids, name="pc1_in_frozen_sd")
    summary = (dict(formula_id=formula_id, mode=mode, n_pca=len(ids), orientation_multiplier=sign,
                    oriented_cosine_equal_positive8=abs(anchor), explained_ratio=float(fit["explained_ratio"][0]),
                    raw_pc1_mean=raw_mean, raw_pc1_sd_ddof1=raw_sd))
    return formula, scores, raw, summary


def fit_stage(args, out, matrices, ids, samples, covariates, upstream, analysis, core):
    pd, np = core.pd, core.np
    model = upstream["06"]
    rows, formulas, scores, summary, spatial = [], [], [], [], []
    for mode, matrix in matrices.items():
        formula, score, raw, status = freeze(matrix, ids, mode, upstream["05"], pd, np)
        formulas.append(formula)
        scores.append(pd.DataFrame(dict(id=ids, mode=mode, pc1=raw, pc1_in_frozen_sd=score.to_numpy())))
        summary.append(status)
        for tag in TAGS:
            frame = samples[mode, tag]
            result = analysis.ordinal_row(frame, tag, score.reindex(frame.index), covariates, model)
            if result["status"] == "ok" and (result["n_model"] != len(frame) or result["base_dropped"]):
                raise ValueError(f"{mode}/{tag}: baseline covariates or the prespecified fit sample changed.")
            rows.append(dict(modality=mode, lrt_chi2=result.get("lr_chi2"), **result))
            if args.stage == "full_pca":
                spatial.append(frame.rename(columns={f"{tag}_mrs": "mrs"})
                               .join(matrix[FEATURES]).assign(timepoint=tag, pc1_in_frozen_sd=score)
                               .reset_index())
    table = pd.DataFrame(rows)
    from statsmodels.stats.multitest import multipletests

    for key in ("p_wald", "p_lrt"):
        values = table.reindex(columns=[key])[key]
        table[f"{key}_holm_{len(table)}_tests"] = pd.Series(
            multipletests(values.fillna(1), method="holm")[1], index=table.index,
        ).where(values.notna())
    if args.stage in ("directions", "modalities"):
        for tag, group in table.loc[table.status.eq("ok")].groupby("timepoint"):
            if not np.allclose(group.aic_base, group.aic_base.iloc[0], atol=1e-6, rtol=0):
                raise ValueError(f"{tag}: paired comparisons did not reproduce the shared baseline likelihood.")
    core.write_csv(out / "frozen8_formula.csv", pd.concat(formulas, ignore_index=True))
    core.write_csv(out / "frozen8_scores.csv", pd.concat(scores, ignore_index=True))
    core.write_csv(out / "pca_summary.csv", pd.DataFrame(summary))
    core.write_csv(out / "pc1_mrs_ordinal.csv", table)
    if not table.status.eq("ok").all():
        raise ValueError(f"See failed proportional-odds fits in {out / 'pc1_mrs_ordinal.csv'}.")
    if spatial:
        spatial_inputs = pd.concat(spatial, ignore_index=True)
        columns = ["id", "timepoint", "mrs", *covariates, *FEATURES, "pc1_in_frozen_sd"]
        core.write_csv(out / "spatial_inputs.csv", spatial_inputs[columns])
    else:
        from three_nt_plot import plot_ordinal_forest

        inks = (("#2166a5", "o"), ("#af5118", "s"), ("#00816d", "D"))
        labels = [(mode, label, color, shape) for (mode, label), (color, shape)
                  in zip(COMPARISONS[args.stage], inks)]
        plot_ordinal_forest(table, out, baseline="both-means", modalities=labels,
                            title=f"Fixed-eight PC1 and mRS by {args.stage}")


def run(args):
    source, paths, expected_hashes = bind_inputs(args)
    core, effects, analysis, atlas = load_packages()
    prepared = {path.name: core.sha256(path) for path in paths.values() if path.name in expected_hashes}
    mismatched = [name for name, digest in prepared.items() if digest != expected_hashes[name]]
    if mismatched:
        raise ValueError(f"Prepared C3 files do not match the original source manifest: {mismatched}")
    upstream = core.get_upstream()
    verify_panel(args.selection_results, upstream, core.pd, core.np)
    frames = load_reference(core, upstream, paths)
    model = upstream["06"]
    model.known_continuous_covariates.add("mean_sdc")
    covariates = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc", "mean_sdc"]
    matrices, means, sources = comparisons(args, pooled_abs(frames, effects), atlas, analysis, model, core.pd)
    ids, samples, counts = matched_samples(frames, matrices, means, covariates, core.pd)
    print(counts.to_string(index=False), flush=True)
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    core.write_csv(out / "analysis_counts.csv", counts)
    manifest = dict(stage=args.stage, status="checked", source_run=source, selection=args.selection_results,
                    features=FEATURES, covariates=covariates, n_pca=len(ids), paths={**paths, **sources},
                    prepared_sha256=prepared, selection_sha256=core.sha256(args.selection_results),
                    pca_sample="unique patients pooled across the three visit rosters, complete for all compared modes",
                    pc1_unit="one pooled discovery sample SD", orientation="equal-positive loading cosine",
                    multiple_testing="Holm across the PC1 tests in this stage, separately for Wald and LRT")
    if not args.check_only:
        manifest["status"] = "fitting"
        core.write_json(out / "analysis_manifest.json", manifest)
        fit_stage(args, out, matrices, ids, samples, covariates, upstream, analysis, core)
        manifest["status"] = "complete"
    core.write_json(out / "analysis_manifest.json", manifest)


if __name__ == "__main__":
    import os

    os.umask(0o077)
    try:
        run(parse_args())
    except (OSError, ValueError, KeyError, ImportError, RuntimeError) as exc:
        print(f"C3 fixed-eight analysis: {exc}", file=sys.stderr)
        sys.exit(2)
