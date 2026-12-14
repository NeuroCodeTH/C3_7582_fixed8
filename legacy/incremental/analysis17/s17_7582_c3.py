"""Bind Analysis17 C3 to the prepared inputs and exact folds of a successful script 34 run."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
import re

import numpy as np
import pandas as pd

from s17_inputs import CST, TAGS, _folds


DEFAULT_RUN = Path("/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153")
OUTCOMES = [f"{tag}_mrs" for tag in TAGS]
CONTINUOUS = {"age", "a_nihss", "log_volume", CST, "mean_fdc", "mean_sdc"}


def _completed_stages(s, run, explicit):
    paths = [Path(explicit).expanduser().resolve(strict=True)] if explicit else sorted(
        run.glob("logs_*/pipeline_status.json"), reverse=True)
    stages = {}
    for path in paths:
        manifest = s.readj(path)
        if manifest.get("check_only") or Path(manifest["run_dir"]).resolve() != run:
            continue
        for name in ("cv", "full_pca"):
            result = manifest.get("stages", {}).get(name, {})
            if result.get("returncode") == 0:
                stages.setdefault(name, (result, path))
        if len(stages) == 2:
            return stages
    raise ValueError(f"未在 {explicit or run} 找到本次扩展队列成功运行的 cv 和 full_pca 阶段记录。")


def _argument_sources(s, reader, cv_stage, pca_stage):
    parser = argparse.ArgumentParser(add_help=False)
    reader.add_input_args(parser)
    cv, _ = parser.parse_known_args(cv_stage["arguments"])
    pca_core, _ = parser.parse_known_args(pca_stage["arguments"])
    shared = ("clinical_csv1", "clinical_csv2", "cst_load_csv", "clinical_id_col", "cst_id_col", "cst_load_col",
              "fdnt_id_col", "mean_fdc_col", "baseline_sas", "sas_id_col", "sas_encoding", "sas_column",
              *(f"{tag}_fdnt" for tag in TAGS))
    s.require(all(getattr(cv, field) == getattr(pca_core, field) for field in shared),
              "成功的 CV 和 full_pca 阶段记录未使用相同的扩展 C3 输入")
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--sdc-mean-csv", required=True, type=Path)
    parser.add_argument("--sdc-mean-id-col")
    parser.add_argument("--sdc-mean-col")
    pca, _ = parser.parse_known_args(pca_stage["arguments"])
    return cv, pca


def _verify_prepared(s, run, cv, expected_count):
    folder = run / "inputs"
    manifest_path = folder / "input_manifest.json"
    meta = s.readj(manifest_path)
    s.require(meta["settings"]["expected_count"] == expected_count,
              "准备输入的临床目标人数与本次扩展队列设置不一致")
    sources = {
        "clinical_csv1": "clinical_model.csv", "clinical_csv2": "clinical_supplement.csv",
        "cst_load_csv": "cst.csv", **{f"{tag}_fdnt": meta["visits"][tag] for tag in TAGS},
    }
    for field, name in sources.items():
        s.require(Path(name).name == name, f"准备输入文件名无效：{name}")
        path = (folder / name).resolve(strict=True)
        s.require(Path(getattr(cv, field)).resolve() == path,
                  f"CV 运行记录未指向扩展队列准备文件：{field}")
        setattr(cv, field, str(path))
    names = {*sources.values(), "new_ids.txt"}
    hashes = {folder / name: meta["prepared_sha256"][name] for name in sorted(names)}
    hashes[manifest_path] = s.sha(manifest_path)
    _verify_hashes(s, hashes)

    identities = (folder / "new_ids.txt").read_text(encoding="utf-8").splitlines()
    added = set(identities)
    s.require(len(identities) == len(added) == meta["n_new_ids"] and len(added) > 0
              and all(re.fullmatch(r"[1-9][0-9]*", value) for value in identities),
              "扩展输入的新增 ID 缺失、重复或数量与归档不符")
    return meta, added, hashes


def _verify_hashes(s, hashes):
    for path, expected in hashes.items():
        s.require(s.sha(path) == expected, f"扩展分析输入的 SHA-256 与锁定值不符：{path}")


def _exact_folds(s, archive, path, patients, manifest, fingerprint):
    settings = manifest["settings"]
    s.require(settings["repeats"] == 20 and settings["folds"] == 5,
              "扩展 CV 归档须为 20 轮 5 折")
    # Use the archived file checksum if the input is staged elsewhere, then apply existing fold validation.
    expected_sha = s.sha(archive)
    s.require(s.sha(path) == expected_sha, "扩展 C3 折号文件与成功归档不一致")
    raw = pd.read_csv(path, dtype={"id": str}, encoding="utf-8-sig")[["id", "repeat", "fold"]]
    s.require(set(raw.id) == set(patients) and len(raw) == len(patients) * 20,
              "扩展 CV 折号 ID 与三个随访特征名册的并集不一致")
    # CSV does not encode object vs pandas string extension types.
    variants = [raw, *[raw.astype({"id": dtype, "repeat": "int64", "fold": "int64"})
                      for dtype in (object, pd.StringDtype(storage="python"))]]
    s.require(any(fingerprint(frame) == settings["assignment_fingerprint"] for frame in variants),
              "扩展 C3 折号与已完成 CV 运行的分折指纹不一致")
    return _folds(s, path, patients, is_c3=True, sha=expected_sha), expected_sha


def _pooled(s, frames, covariates):
    ids = pd.Index(sorted(set().union(*(frame.index for frame in frames.values()))), name="id")
    pooled = pd.DataFrame(index=ids)
    for name in covariates:
        series = []
        for tag in TAGS:
            current = frames[tag][name].copy()
            current.attrs = {}
            series.append(current.rename(tag))
        values = pd.concat(series, axis=1).reindex(ids)
        if name in CONTINUOUS:
            low, high = (f(axis=1).to_numpy(dtype=float, na_value=np.nan) for f in (values.min, values.max))
            agree = np.isclose(low, high, rtol=1e-7, atol=1e-9, equal_nan=True)
        else:
            agree = values.nunique(axis=1).le(1).to_numpy()
        s.require(agree.all(), f"同一 C3 患者的跨随访基础字段 {name} 不一致，人数 {int((~agree).sum())}")
        pooled[name] = values.bfill(axis=1).iloc[:, 0]
    for tag, name in zip(TAGS, OUTCOMES):
        pooled[name] = frames[tag][name].reindex(ids)
    return pooled


def _bind(s, out, binding):
    config = binding if isinstance(binding, Mapping) else vars(binding) if binding is not None else {}
    run = Path(config.get("run_dir") or DEFAULT_RUN).expanduser().resolve(strict=True)
    expected_count = config.get("expected_count") or 7582
    stages = _completed_stages(s, run, config.get("status_path"))
    cv_stage, cv_status = stages["cv"]
    pca_stage, pca_status = stages["full_pca"]
    reader = import_module("cv_inputs")
    cv_engine = import_module("08_run_repeated_cv")
    upstream = import_module("09_cv_mean_sdc").get_upstream()
    cv, pca = _argument_sources(s, reader, cv_stage, pca_stage)
    prepared, new, hashes = _verify_prepared(s, run, cv, expected_count)

    cv_out = Path(cv_stage["output"]).resolve(strict=True)
    cv_manifest_path = cv_out / "run_manifest.json"
    archived = s.readj(cv_manifest_path)
    settings = archived["settings"]
    model = upstream["06"]
    cov = [*model.clinical_candidate_covariates, CST, "mean_fdc", "mean_sdc"]
    features = [str(name).lower() for name in upstream["04"].feature_cols]
    s.require(cov == list(s.m.C3_COV) and settings["covariates"] == cov[:-1]
              and settings["features"] == features and settings["outcomes"] == list(TAGS)
              and settings["upstream_commit"] == cv_engine.UPSTREAM_REV,
              "Analysis17 的 12 项协变量、13 张候选或既往 CV 模型版本不一致")
    sas_path = config.get("baseline_sas") or cv.baseline_sas
    baseline = Path(sas_path).expanduser().resolve(strict=True) if sas_path else None
    sas_meta = settings.get("baseline_sas")
    s.require(bool(baseline) == bool(sas_meta), "病史 SAS 设置与扩展 CV 归档不符")
    if baseline:
        s.require(cv.sas_id_col == sas_meta["id_column"] and cv.sas_encoding == sas_meta["encoding"]
                  and cv.sas_column == sas_meta["column_mapping"], "病史 SAS 字段映射与扩展 CV 归档不符")
        cv.baseline_sas = str(baseline)
        hashes[baseline] = s.sha(baseline)

    roster = reader._read_patients(Path(cv.clinical_csv1), "C3 扩展临床名册", cv.clinical_id_col, model)
    ids = set(roster[cv.clinical_id_col])
    cst = reader._read_patients(Path(cv.cst_load_csv), "C3 扩展 CST", cv.cst_id_col, model)
    cst_load = pd.to_numeric(cst[cv.cst_load_col], errors="raise")
    s.require(len(ids) == expected_count and new <= ids and set(cst[cv.cst_id_col]) == ids,
              "扩展临床、重算 CST 或新增名单未按患者 ID 一一对应")
    s.require(cst_load.dropna().between(0, 100).all() and cst_load.notna().any(), "扩展 CST 百分比无效")
    frames = reader.load_inputs(cv, upstream)
    for tag in TAGS:
        s.require(frames[tag].attrs["audit"]["n_fdnt_without_clinical"] == 0,
                  f"{tag} 扩展随访特征表含临床名单之外的 ID")

    pca_manifest_path = Path(pca_stage["output"]).resolve(strict=True) / "analysis_manifest.json"
    locked_sdc = s.readj(pca_manifest_path)["mean_sdc"]
    if config.get("sdc_path"):
        pca.sdc_mean_csv = Path(config["sdc_path"])
    pca.sdc_mean_csv = pca.sdc_mean_csv.expanduser().resolve(strict=True)
    mean_sdc, sdc_info = import_module("16_cv_fdc_sdc_incremental").load_mean_sdc(pca, model.normalize_id)
    s.require(all(locked_sdc[key] == sdc_info[key] for key in ("sha256", "id_column", "method")),
              "4S156 mean SDC 数据或处理口径与成功的全队列 PCA 归档不符")
    hashes[pca.sdc_mean_csv] = sdc_info["sha256"]

    same_pandas = settings["packages"]["pandas"] == pd.__version__
    counts = []
    for tag in TAGS:
        frame = frames[tag]
        outcome = f"{tag}_mrs"
        audit = frame.attrs["audit"]
        ref = archived["inputs"][tag]
        size_keys = ("n_fdnt", "n_joined", "n_observed_outcome", "n_complete_outcome_and_covariates")
        s.require(all(audit[key] == ref[key] for key in size_keys), f"{tag} 名册人数或原 11 项完整人数与扩展 CV 归档不符")
        if baseline:
            s.require(audit["baseline_sas"]["fields"] == ref["baseline_sas"]["fields"],
                      f"{tag} SAS 病史回填统计与扩展 CV 归档不符")
        match = cv_engine.fingerprint(frame) == settings["input_fingerprints"][tag]
        s.require(match or not same_pandas, f"{tag} 患者级输入指纹与扩展 CV 归档不符")
        frame = frame.join(mean_sdc, validate="one_to_one")
        complete11 = frame[[outcome, *cov[:-1]]].notna().all(axis=1)
        complete12 = complete11 & frame.mean_sdc.notna()
        complete_candidate_panel = complete12 & frame[features].notna().all(axis=1)
        current = frame.index.isin(new)
        s.require(frame.loc[complete12, "mean_sdc"].nunique() > 1, f"{tag} 模型样本的 mean SDC 无变异")
        p = Path(getattr(cv, f"{tag}_fdnt"))
        n11, n12 = int(complete11.sum()), int(complete12.sum())
        counts.append(dict(month=tag, n_fdnt=audit["n_fdnt"], n_joined=len(frame),
                           n_complete11=n11, n_complete12=n12, n_lost_sdc=n11-n12,
                           n_complete12_and_13nt=int(complete_candidate_panel.sum()),
                           n_ref11=ref["n_complete_outcome_and_covariates"],
                           n_new_clinical=len(new), n_new_fdnt=int(current.sum()),
                           n_new_valid_mrs=int((current & frame[outcome].notna()).sum()),
                           n_new_complete11=int((current & complete11).sum()),
                           n_new_complete12=int((current & complete12).sum()),
                           n_new_complete12_and_13nt=int((current & complete_candidate_panel).sum()),
                           fdnt_path=str(p), fdnt_sha256=hashes[p], archived_frame_fingerprint_matches=match))
        frames[tag] = frame
        frames[tag].attrs = {}

    pooled = _pooled(s, frames, cov)
    archive_folds = cv_out / "fold_assignments.csv"
    folds_path = Path(config.get("folds_path") or archive_folds).expanduser().resolve(strict=True)
    folds, fold_sha = _exact_folds(s, archive_folds, folds_path, pooled.index, archived, cv_engine.fingerprint)
    hashes[folds_path] = fold_sha
    _verify_hashes(s, hashes)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    s.save(pd.DataFrame(counts), out / "c3_cv_input_counts.csv")
    s.dumpj(out / "c3_7582_input_binding.json", {
        "source_run": str(run), "cv_pipeline_status": str(cv_status), "full_pca_pipeline_status": str(pca_status),
        "cv_manifest": str(cv_manifest_path), "full_pca_manifest": str(pca_manifest_path),
        "cst": {"path": str(cv.cst_load_csv), "n_nonmissing": int(cst_load.notna().sum())},
        "n_clinical": len(ids), "n_new_clinical": len(new), "n_visit_union": len(pooled),
        "n_new_visit_union": len(new & set(pooled.index)),
        "n_new_cst_nonmissing": int((cst[cv.cst_id_col].isin(new) & cst_load.notna()).sum()),
        "original_prepared_visit_audit": prepared["visit_audit"],
        "folds": {"path": str(folds_path), "sha256": fold_sha, "n_rows": len(folds),
                  "n_folds": settings["folds"], "n_repeats": settings["repeats"], "seed": settings["seed"]},
        "baseline_sas": str(baseline) if baseline else None, "mean_sdc": sdc_info,
        "archived_pandas": settings["packages"]["pandas"], "current_pandas": pd.__version__,
        "file_sha256": {str(path): value for path, value in hashes.items()},
    })
    for record in counts:
        print(f"{record['month']} 扩展 C3：11 项完整 {record['n_complete11']}，12 项完整 {record['n_complete12']}，"
              f"其中新增被试 {record['n_new_complete12']} 人。", flush=True)
    return dict(d=pooled, cov=cov, folds=folds, frames=frames, features=features, new_ids=new)


def load_shared_c3(s, out, binding=None):
    """Return the common C3 visit union and archived patient folds for fixed9 or union13."""
    return _bind(s, out, binding)


def load_c3_cv(s, out, binding=None):
    """Keep the old cv12 rule that missing SDC never enters train-only PCA."""
    data = _bind(s, out, binding)
    data["frames"] = {tag: frame.loc[frame.mean_sdc.notna()].copy() for tag, frame in data["frames"].items()}
    return data
