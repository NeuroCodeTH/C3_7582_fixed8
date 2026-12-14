#!/usr/bin/env python3
"""Offline repeated patient-level five-fold CV for the S156 ordinal mRS analysis."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

# One BLAS thread per fit; --jobs controls the number of simultaneous CPU fits.
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

from cv_inputs import add_input_args, load_inputs, make_folds
from cv_models import run_fold


HERE = Path(__file__).resolve().parent
UPSTREAM_REV = "f9b83d0229ff37fad4a2b9a96172f89d0500c3c6"
SOURCE_FILES = {
    "04": ("04_run_univariate_ordinal_regression.py", "c8b4c96a220bab25ac131d6ff1b8c327b5a56c011ae871d0a3e97e8c34b739ed"),
    "05": ("05_run_pca_on_significant_fdnt_features.py", "4e98d1f6568c80828fcd26fb53142a83fa2a32b956deb559ec238f1e986bcc8d"),
    "06": ("06_compare_pca_ordinal_models.py", "19bf96c869da35ab342b99f8deceded786d37ea774ff4355ee546116870586a4"),
}
TAGS = ("m3", "m6", "m12")
PROB_COLS = {model: [f"{model}_p{k}" for k in range(7)] for model in ("m3", "m4")}
JOB_STATE = {}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get_upstream():
    modules = {}
    for stage, (filename, expected) in SOURCE_FILES.items():
        path = HERE / "upstream" / filename
        if sha256(path) != expected:
            raise ValueError(f"Upstream script has changed: {path}. Use the distributed copy.")
        spec = importlib.util.spec_from_file_location(f"fdnt_source_{stage}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        modules[stage] = module
    for stage in ("04", "06"):
        modules[stage].known_continuous_covariates.add("mean_sdc")
    return modules


@contextmanager
def output_lock(directory):
    # The OS releases the lock automatically if the run is interrupted.
    with (directory / ".cv.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Output directory is in use: {directory}") from exc
        yield


@contextmanager
def atomic_writer(path):
    handle = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with handle:
            yield handle
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


def json_value(value):
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if value is pd.NA:
        return None
    return value


def write_json(path, data):
    with atomic_writer(path) as handle:
        json.dump(json_value(data), handle, ensure_ascii=False, allow_nan=False)


def write_csv(path, frame):
    with atomic_writer(path) as handle:
        frame.to_csv(handle, index=False)


def fingerprint(frame):
    h = hashlib.sha256()
    h.update(repr(list(zip(frame.columns, frame.dtypes.astype(str)))).encode("utf-8"))
    h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()


def initialize_jobs(frames, assignments, features, covariates):
    split = assignments.pivot(index="id", columns="repeat", values="fold")
    JOB_STATE.update(frames=frames, split=split, features=features, covariates=covariates,
                     upstream=get_upstream())


def fit_job(key):
    tag, repeat, fold = key
    state = JOB_STATE
    frame = state["frames"][tag]
    outcome = f"{tag}_mrs"
    members = state["split"][repeat].loc[frame.index]
    test_mask = members.eq(fold)
    result = run_fold(frame.loc[~test_mask], frame.loc[test_mask], outcome, state["features"],
                      state["covariates"], state["upstream"])
    d = result["diagnostics"]
    if "mean_sdc" in (d["m3_dropped"] + ";" + d["m4_dropped"]).split(";"):
        d.update(status="failed", reason="Mean SDC was constant in the paired model sample", n_predicted=0)
        for row in result["predictions"]:
            row.update(status="excluded", reason=d["reason"])
            for cols in PROB_COLS.values():
                row.update(dict.fromkeys(cols))
    # Define the coverage denominator without reference to which NTs passed screening.
    test = frame.loc[test_mask]
    eligible = test[outcome].isin(range(7)) & test[state["covariates"]].notna().all(axis=1)
    expected = set(test.index)
    pred = result["predictions"]
    if len(pred) != len(expected) or {x["id"] for x in pred} != expected:
        raise RuntimeError(f"Fold did not account for every test patient: {key}")
    for row in pred:
        row["eligible"] = bool(eligible.at[row["id"]])
    return key, result


def checkpoint_path(output, key):
    tag, repeat, fold = key
    return output / "checkpoints" / f"{tag}_r{repeat:03d}_f{fold}.json"


def collect_results(output, keys):
    tables = {name: [] for name in ("predictions", "screening", "pca", "diagnostics")}
    for key in keys:
        tag, repeat, fold = key
        result = json.loads(checkpoint_path(output, key).read_text(encoding="utf-8"))
        for name in tables:
            rows = [result[name]] if name == "diagnostics" else result[name]
            tables[name].extend(dict(timepoint=tag, repeat=repeat, fold=fold, **row) for row in rows)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    if frames["pca"].empty:
        frames["pca"] = pd.DataFrame(columns=["timepoint", "repeat", "fold", "feature", "mean",
                                               "scale", "pca_center", "weight",
                                               "pc1_explained_variance", "n_pca"])
    return frames


def add_losses(predictions):
    for cols in PROB_COLS.values():
        for col in cols:
            if col not in predictions:
                predictions[col] = np.nan
    ok = predictions.status.eq("ok")
    if (ok & ~predictions.eligible).any():
        raise ValueError("A scored patient failed baseline eligibility checks.")
    y = predictions.loc[ok, "y"].astype(int).to_numpy()
    for model, cols in PROB_COLS.items():
        probs = predictions.loc[ok, cols].to_numpy(dtype=float)
        if not (np.isfinite(probs).all() and (probs >= 0).all() and (probs <= 1).all()
                and np.allclose(probs.sum(axis=1), 1, atol=1e-8, rtol=0)):
            raise ValueError(f"Invalid {model} ordinal probabilities")
        observed = probs[np.arange(len(y)), y]
        # Finite, explicit loss convention shared by M3 and M4, including numerical underflow.
        losses = -np.log(np.maximum(observed, np.finfo(np.float64).eps))
        predictions[f"{model}_logloss"] = np.nan
        predictions.loc[ok, f"{model}_logloss"] = losses
    return predictions


def summarize(pred, diagnostics):
    rows = []
    for (tag, repeat), group in pred.groupby(["timepoint", "repeat"], sort=False):
        n_eligible = int(group.eligible.sum())
        paired = group.loc[group.status.eq("ok")]
        n = len(paired)
        d = diagnostics.loc[diagnostics.timepoint.eq(tag) & diagnostics.repeat.eq(repeat)]
        base, extended = paired[["m3_logloss", "m4_logloss"]].mean()
        full = n_eligible > 0 and n == n_eligible and not d.status.eq("failed").any()
        rows.append(dict(timepoint=tag, repeat=repeat, n_present=len(group), n_eligible=n_eligible,
                         n_scored=n, coverage=n / n_eligible if n_eligible else np.nan,
                         complete_coverage=full,
                         n_fallback_folds=int(d.status.eq("fallback").sum()),
                         n_failed_folds=int(d.status.eq("failed").sum()),
                         m3_logloss=base if full else np.nan, m4_logloss=extended if full else np.nan,
                         delta_logloss=base - extended if full else np.nan,
                         available_m3_logloss=base, available_m4_logloss=extended,
                         available_delta_logloss=base - extended))
    by_repeat = pd.DataFrame(rows)
    rows = []
    for tag, group in by_repeat.groupby("timepoint", sort=False):
        comparable = group.available_delta_logloss.notna()
        full = bool(group.complete_coverage.all())
        # Average per-repeat pooled patient losses, never average the predicted probabilities first.
        rows.append(dict(timepoint=tag, n_repeats=len(group), n_evaluable_repeats=int(comparable.sum()),
                         n_full_coverage_repeats=int(group.complete_coverage.sum()),
                         n_patient_repeats_eligible=int(group.n_eligible.sum()),
                         n_patient_repeats_scored=int(group.n_scored.sum()),
                         min_repeat_coverage=group.coverage.min(),
                         n_fallback_folds=int(group.n_fallback_folds.sum()),
                         n_failed_folds=int(group.n_failed_folds.sum()),
                         m3_logloss=group.m3_logloss.mean() if full else np.nan,
                         m4_logloss=group.m4_logloss.mean() if full else np.nan,
                         delta_logloss=group.delta_logloss.mean() if full else np.nan,
                         available_m3_logloss=group.available_m3_logloss.mean(),
                         available_m4_logloss=group.available_m4_logloss.mean(),
                         available_delta_logloss=group.available_delta_logloss.mean(),
                         complete_coverage=full))
    return by_repeat, pd.DataFrame(rows)


def execute(args):
    upstream = get_upstream()
    frames = load_inputs(args, upstream)
    import re
    import csv
    covariates = [*upstream["06"].clinical_candidate_covariates, "cst_load(%)", "mean_fdc", "mean_sdc"]
    features = [x.lower() for x in upstream["04"].feature_cols]

    # 先复用原分折，再处理缺失 SDC，避免患者因补充分析而换折。
    roster = set().union(*(f.index for f in frames.values()))
    assignments = pd.read_csv(args.folds_file, dtype={"id": str})[["id", "repeat", "fold"]]
    assignments = assignments.loc[assignments["repeat"].between(1, args.repeats)].reset_index(drop=True)
    if (set(assignments["repeat"]) != set(range(1, args.repeats + 1))
            or assignments.duplicated(["id", "repeat"]).any()
            or any(set(g.id) != roster or set(g.fold) != {1, 2, 3, 4, 5}
                   for _, g in assignments.groupby("repeat"))):
        raise ValueError("原分折与当前患者名单或轮数不符，请检查 --folds-file。")
    print("复用原分折：", args.folds_file, flush=True)

    with args.sdc_csv.open(encoding="utf-8-sig", newline="") as f:
        cols = [x.strip().lower() or f"unnamed: {i}" for i, x in enumerate(next(csv.reader(f)))]
    if len(set(cols)) != len(cols):
        raise ValueError("SDC 表存在重复列名。")
    mat = pd.read_csv(args.sdc_csv, names=cols, header=0, dtype=str, encoding="utf-8-sig")
    ids = [args.sdc_id_col.lower()] if args.sdc_id_col else [c for c in cols if c in
           {"id", "subject_id", "patient_id", "selected_id", "participant_id", "sub_id",
            "subject", "subjectid", "patientid"}]
    if not ids and cols[0] == "unnamed: 0":
        ids = [cols[0]]
    if len(ids) != 1 or ids[0] not in mat:
        raise ValueError(f"无法确定 SDC 患者 ID。表头：{cols[:20]}；可用 --sdc-id-col 指定。")
    index = pd.Index(upstream["06"].normalize_id(mat.pop(ids[0])), name="id")
    if index.has_duplicates or index.hasnans:
        raise ValueError("SDC 患者 ID 有重复或缺失。")
    if ids[0] == "unnamed: 0" and not args.sdc_id_col and list(index) == list(map(str, range(len(index)))):
        raise ValueError("SDC 首列像行号，请用 --sdc-id-col 指定真实患者 ID。")
    mat.index = index

    # 优先使用已有患者均值；否则对 156 个分区等权求均值。
    means = [args.sdc_mean_col.lower()] if args.sdc_mean_col else [c for c in ("mean_sdc", "sdc_mean") if c in mat]
    if means:
        if len(means) != 1 or means[0] not in mat:
            raise ValueError("请用 --sdc-mean-col 指定唯一的患者均值列。")
        values = pd.to_numeric(mat[means[0]], errors="raise")
        method = "已有均值列 " + means[0]
    else:
        roi = {}
        for c in mat:
            m = re.fullmatch(r"(?:(?:sdc[_ -]*)?(?:roi|parcel|region|label)[_ -]*)?(\d+)(?:\.0+)?", c)
            if m:
                k = int(m[1])
                if k in roi:
                    raise ValueError(f"分区 {k} 有重复列。")
                roi[k] = c
        if set(roi) != set(range(1, 157)):
            raise ValueError(f"需要编号 1–156 的分区列。实际表头：{cols[:20]}")
        parcels = mat[[roi[k] for k in range(1, 157)]].apply(pd.to_numeric, errors="raise")
        if np.isinf(parcels.to_numpy(dtype=float)).any():
            raise ValueError("分区 SDC 含无穷值。")
        values = parcels.mean(axis=1, skipna=False)
        method = "156 个分区等权平均，保留零值，要求分区完整"
    if np.isinf(values.to_numpy(dtype=float)).any():
        raise ValueError("平均 SDC 含无穷值。")
    print("SDC 输入：", args.sdc_csv, "|", method)

    audit_rows = []
    for tag, f in frames.items():
        base = f[[f"{tag}_mrs", *covariates[:-1]]].notna().all(axis=1)
        v = values.reindex(f.index)
        if v[base].nunique() < 2:
            raise ValueError(f"{tag} 可分析患者中的平均 SDC 缺失或无变异。")
        n11, n12 = int(base.sum()), int((base & v.notna()).sum())
        audit_rows.append(dict(timepoint=tag, n_matched_id=int(f.index.isin(index).sum()),
                               n_eligible_11=n11, n_eligible_12=n12, n_lost_to_sdc=n11-n12))
        frames[tag] = f.assign(mean_sdc=v).loc[v.notna()].copy()
        print(f"{tag}: 原 11 项完整 {n11} 人；加入 SDC 后完整 {n12} 人；减少 {n11-n12} 人")
    if args.check_only:
        return 0
    settings = dict(upstream_commit=UPSTREAM_REV, repeats=args.repeats, seed=args.seed, folds=5,
                    features=features, covariates=covariates, outcomes=list(TAGS),
                    python=sys.version.split()[0],
                    packages={p: importlib.metadata.version(p) for p in
                              ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib"]},
                    input_fingerprints={tag: fingerprint(frame) for tag, frame in frames.items()},
                    assignment_fingerprint=fingerprint(assignments),
                    code={n: sha256(HERE / n) for n in
                          [Path(__file__).name, "cv_inputs.py", "cv_models.py"]})
    if args.baseline_sas:
        settings["baseline_sas"] = {
            "path": str(Path(args.baseline_sas).expanduser().resolve()),
            "id_column": args.sas_id_col,
            "column_mapping": args.sas_column,
            "encoding": args.sas_encoding,
            "audit": {t: frames[t].attrs["audit"]["baseline_sas"] for t in TAGS},
        }
    settings["sdc"] = dict(path=str(args.sdc_csv.resolve()), method=method, sha256=sha256(args.sdc_csv),
                           eligibility=audit_rows, fold_file=str(args.folds_file.resolve()))
    output = args.out_dir.resolve()
    if not output.is_relative_to((HERE.parent / "results_sdc").resolve()):
        raise ValueError("补充结果只写入 C3_CV/results_sdc 下。")
    output.mkdir(parents=True, exist_ok=True)
    with output_lock(output):
        manifest = output / "run_manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if not args.resume or previous["settings"] != settings:
                raise ValueError("Existing run: use a fresh --out-dir, or --resume with identical inputs, settings and code.")
        else:
            if any(p.name != ".cv.lock" for p in output.iterdir()):
                raise ValueError(f"Choose an empty output directory: {output}")
            write_json(manifest, dict(settings=settings, inputs={tag: f.attrs.get("audit", {})
                                                                 for tag, f in frames.items()}))
        write_csv(output / "sdc_eligibility.csv", pd.DataFrame(audit_rows))
        write_csv(output / "fold_assignments.csv", assignments)
        (output / "checkpoints").mkdir(exist_ok=True)
        keys = [(tag, r, k) for r in range(1, args.repeats + 1) for k in range(1, 6) for tag in TAGS]
        pending = [key for key in keys if not checkpoint_path(output, key).is_file()]
        completed = len(keys) - len(pending)
        print(f"Patient IDs: {assignments.id.nunique()}; pending fits: {len(pending)}/{len(keys)}", flush=True)
        pool = None
        if pending:
            init = (frames, assignments, features, covariates)
            if args.jobs == 1:
                initialize_jobs(*init)
                results = map(fit_job, pending)
            else:
                pool = ProcessPoolExecutor(max_workers=args.jobs, initializer=initialize_jobs, initargs=init)
                results = pool.map(fit_job, pending, chunksize=1)
            try:
                for key, result in results:
                    write_json(checkpoint_path(output, key), result)
                    completed += 1
                    print(f"{completed}/{len(keys)} {key} {result['diagnostics']['status']}", flush=True)
            finally:
                if pool is not None:
                    pool.shutdown(wait=True, cancel_futures=True)
        tables = collect_results(output, keys)
        pred = add_losses(tables["predictions"])
        by_repeat, by_tag = summarize(pred, tables["diagnostics"])
        for name, table in (("oof_predictions", pred), ("fold_screening", tables["screening"]),
                            ("fold_pca", tables["pca"]), ("fold_diagnostics", tables["diagnostics"]),
                            ("gain_by_repeat", by_repeat), ("gain_by_timepoint", by_tag)):
            write_csv(output / f"{name}.csv", table)
        print(by_tag[["timepoint", "delta_logloss", "min_repeat_coverage", "n_failed_folds"]].to_string(index=False))
        print(f"Results: {output}", flush=True)
        return 0 if by_tag.complete_coverage.all() and not by_tag.n_failed_folds.any() else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_input_args(parser)
    parser.add_argument("--out-dir", type=Path, help="New or empty results directory; required unless --check-only")
    parser.add_argument("--check-only", action="store_true",
                        help="Read and match inputs, report eligibility, then exit before fitting or writing results")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="Reuse completed folds in an identical run")
    from datetime import datetime
    proj = HERE.parent.parent
    clin = proj / "FDC_NT_without_3death"
    roi = proj / "tableone_outputs/s156"
    parser.add_argument("--sdc-csv", type=Path, default=proj/"C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv")
    parser.add_argument("--sdc-id-col")
    parser.add_argument("--sdc-mean-col")
    parser.add_argument("--folds-file", type=Path, default=HERE.parent/"results/sas_cv_r20_20261204_021259_2614141/fold_assignments.csv")
    parser.set_defaults(jobs=30, repeats=20, sas_id_col="code_n",
        baseline_sas=str(HERE.parent/"c3_bl_v1y_210714.sas7bdat"),
        clinical_csv1=str(clin/"merged_clinical_lesion.csv"), clinical_csv2=str(clin/"phenotype.csv"),
        cst_load_csv=str(clin/"cst_load.csv"),
        out_dir=HERE.parent/"results_sdc"/f"sdc_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}",
        **{f"{t}_fdnt":str(roi/f"FDNT_absFDC_FisherZ_4S156_s156_{t}.csv") for t in TAGS})
    args = parser.parse_args()
    if not args.check_only and args.out_dir is None:
        parser.error("--out-dir is required unless --check-only is set")
    if args.repeats < 1 or args.jobs < 1 or not 0 <= args.seed < 2**32:
        parser.error("repeats and jobs must be positive; seed must be in [0, 2**32)")
    return execute(args)


if __name__ == "__main__":
    sys.exit(main())
