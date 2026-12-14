#!/usr/bin/env python3
"""Paired C3 ordinal-mRS CV with training-fold FDC-selected maps for both modalities."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd

import cv_models as cv


HERE = Path(__file__).resolve().parent
CORE = importlib.import_module("08_run_repeated_cv")
SDC_READER = importlib.import_module("12_sdc_vs_fdc_fixed9")._read_sdc12_features
EFFECTS = importlib.import_module("11_fold_effects_freeze9")
TAGS = CORE.TAGS
FOLD_KEYS = ["timepoint", "repeat", "fold"]
LEVELS = (1, 2, 3, 4, 5)
SCORES = {"FDC": "pc1_fdc", "SDC": "pc1_sdc"}
MODEL_SCORES = {"BASE": (), "FDC": ("FDC",), "SDC": ("SDC",), "JOINT": ("FDC", "SDC")}
LOSS_COLUMNS = ["loss_" + model for model in MODEL_SCORES]
CONTRASTS = {
    "gain_FDC_vs_BASE": ("BASE", "FDC"),
    "gain_SDC_vs_BASE": ("BASE", "SDC"),
    "gain_JOINT_vs_BASE": ("BASE", "JOINT"),
    "FDC_minus_SDC": ("FDC", "SDC"),
    "gain_add_SDC_to_FDC": ("FDC", "JOINT"),
    "gain_add_FDC_to_SDC": ("SDC", "JOINT"),
}
# Short names in the archived 4S156 SDC Fisher-Z table for the nine mapped templates.
SDC_ALIASES = {
    "5ht1a_way_hc36_savli": "5HT1A", "5ht1b_p943_hc65_gallezot": "5HT1B",
    "5ht2a_cimbi_hc29_beliveau": "5HT2A", "5ht4_sb20_hc59_beliveau": "5HT4",
    "5ht6_gsk_hc30_radhakrishnan": "5HT6", "5htt_dasb_hc100_beliveau": "5HTT",
    "a4b2_flubatine_hc30_hillmer": "A4B2", "gabaa-bz_flumazenil_hc16_norgaard": "GABAA_BZ",
    "mglur5_abp_hc22_rosaneto": "mGluR5",
}
WORKER = {}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    CORE.add_input_args(parser)
    parser.set_defaults(clinical_csv1=None, clinical_csv2=None, cst_load_csv=None, sas_id_col=None)
    parser.add_argument("--cv-dir", type=Path, default=HERE.parent, help="C3_CV directory")
    parser.add_argument("--archive-dir", type=Path, help="Completed original ABS-FDC 20 x 5 CV run")
    parser.add_argument("--sdc-nt-csv", type=Path, help="4S156 SDC-NT wide Fisher-Z CSV")
    parser.add_argument("--sdc-id-col", help="ID column in the SDC-NT table")
    parser.add_argument("--sdc-map", action="append", default=[], metavar="TARGET=SOURCE")
    parser.add_argument("--baseline", choices=("original", "both-means"), default="original")
    parser.add_argument("--sdc-mean-csv", type=Path, help="4S156 SDC mean matrix for both-means")
    parser.add_argument("--sdc-mean-id-col", help="ID column in the SDC mean matrix")
    parser.add_argument("--sdc-mean-col", help="Patient mean column, if precomputed")
    parser.add_argument("--repeats", type=int, help="Use this many archived repeats, starting at 1 (default: all)")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000, help="Paired patient bootstrap draws (0 disables)")
    parser.add_argument("--bootstrap-seed", type=int, default=20261208)
    parser.add_argument("--check-only", action="store_true", help="Check inputs and coverage without fitting")
    parser.add_argument("--out-dir", type=Path, help="New results directory")
    parser.add_argument("--resume", action="store_true", help="Reuse complete checkpoints of an identical run")
    args = parser.parse_args()
    if args.jobs < 1 or args.bootstrap < 0 or args.bootstrap_seed < 0 or (args.repeats is not None and args.repeats < 1):
        parser.error("Jobs and repeats must be positive. Bootstrap count and seed must be nonnegative.")
    if args.resume and args.out_dir is None:
        parser.error("--resume requires the original --out-dir")
    return args


def recover_original(args, upstream):
    archive = args.archive_dir.resolve()
    manifest = json.loads((archive / "run_manifest.json").read_text(encoding="utf-8-sig"))
    settings = manifest["settings"]
    features = [name.lower() for name in upstream["04"].feature_cols]
    covariates = [*upstream["06"].clinical_candidate_covariates, "cst_load(%)", "mean_fdc"]
    if settings["features"] != features or settings["covariates"] != covariates or settings["folds"] != 5:
        raise ValueError("--archive-dir must be the original ABS-FDC five-fold run with 11 covariates")
    for name in ("cv_inputs.py", "cv_models.py"):
        digest = settings.get("code", {}).get(name)
        if digest and CORE.sha256(HERE / name) != digest:
            raise ValueError(f"{name} does not match the original ABS-FDC archive. Use the original package.")

    original_repeats = int(settings["repeats"])
    repeats = args.repeats if args.repeats is not None else original_repeats
    if not 1 <= repeats <= original_repeats:
        raise ValueError(f"--repeats must be between 1 and {original_repeats} for this archive")
    for tag in TAGS:
        name = tag + "_fdnt"
        if getattr(args, name) is None:
            setattr(args, name, manifest["inputs"][tag]["fdnt_path"])
    sas = settings.get("baseline_sas") or {}
    args.baseline_sas = args.baseline_sas or sas.get("path")
    args.sas_id_col = args.sas_id_col or sas.get("id_column") or "id"
    args.sas_encoding = args.sas_encoding or sas.get("encoding")
    args.sas_column = args.sas_column or list(sas.get("column_mapping") or [])
    frames = CORE.load_inputs(args, upstream)
    for tag, frame in frames.items():
        if CORE.fingerprint(frame) != settings["input_fingerprints"][tag]:
            raise ValueError(f"{tag} clinical/FDC data differ from the archived inputs. Check paths and use the original Python environment.")

    assignments = pd.read_csv(archive / "fold_assignments.csv", dtype={"id": str})[["id", "repeat", "fold"]]
    if CORE.fingerprint(assignments) != settings["assignment_fingerprint"]:
        raise ValueError("The fold assignment table differs from the archived fingerprint")
    assignments = assignments.loc[assignments["repeat"].between(1, repeats)].copy()
    split = assignments.pivot(index="id", columns="repeat", values="fold")
    roster = set().union(*(frame.index for frame in frames.values()))
    if (set(split) != set(range(1, repeats + 1)) or set(split.index) != roster or split.isna().any().any()
            or any(set(split[r]) != set(LEVELS) for r in split)):
        raise ValueError("The saved folds do not cover the expected patient roster, repeats and folds")

    screen = pd.read_csv(archive / "fold_screening.csv")
    screen = screen.loc[screen["repeat"].between(1, repeats)].copy()
    diag = pd.read_csv(archive / "fold_diagnostics.csv").set_index(FOLD_KEYS, verify_integrity=True)
    diag = diag.loc[diag.index.get_level_values("repeat").isin(split.columns)]
    expected = {(t, r, k) for t in TAGS for r in split for k in LEVELS}
    groups = screen.groupby(FOLD_KEYS, sort=False)
    if set(groups.groups) != expected or set(diag.index) != expected:
        raise ValueError("The archive does not contain screening and diagnostics for every requested fold")
    selected = {}
    for key, table in groups:
        ordered, _ = upstream["05"].select_bonferroni_features(table, 0.05)
        flag = table.selected.astype(str).str.lower()
        row = diag.loc[key]
        valid = int(table.p.notna().sum())
        if (len(table) != len(features) or set(table.feature) != set(features) or valid < 1
                or not flag.isin(["true", "false"]).all()
                or not np.allclose(table.p_bonferroni, (table.p * valid).clip(upper=1), equal_nan=True)
                or set(ordered) != set(table.loc[flag.eq("true"), "feature"])
                or len(ordered) != row.n_selected or valid != row.n_valid_tests
                or row.status != ("ok" if len(ordered) >= 2 else "fallback")):
            raise ValueError(f"Inconsistent FDC Bonferroni screening or failed archived fold: {key}")
        selected[key] = ordered
    return frames, covariates, split, screen, selected


def load_sdc(args, needed, normalize_id):
    path = args.sdc_nt_csv.resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = {value.strip().casefold() for value in next(csv.reader(stream), [])}
    maps = list(args.sdc_map)
    explicit = {value.split("=", 1)[0].strip().casefold() for value in maps}
    for feature in needed:
        alias = SDC_ALIASES.get(feature, "").casefold()
        if alias in header and feature not in explicit and feature not in header:
            maps.append(f"{feature}={alias}")
    options = SimpleNamespace(sdc_id_col=args.sdc_id_col, sdc_map=maps)
    data, mapping, id_col = SDC_READER(path, needed, options, normalize_id)
    return data, {"path": str(path), "sha256": CORE.sha256(path), "n_rows": len(data),
                  "id_column": id_col, "columns": mapping}


def load_mean_sdc(args, normalize_id):
    path = args.sdc_mean_csv.resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = [value.strip().lower() or f"unnamed: {i}"
                  for i, value in enumerate(next(csv.reader(stream), []))]
    if not header or len(header) != len(set(header)):
        raise ValueError("Missing or duplicate headers in the SDC mean matrix")
    table = pd.read_csv(path, header=0, names=header, dtype=str, encoding="utf-8-sig")
    candidates = [c for c in header if c in {"id", "subject_id", "patient_id", "selected_id",
                "participant_id", "sub_id", "subject", "subjectid", "patientid", "code_n"}]
    if args.sdc_mean_id_col:
        candidates = [args.sdc_mean_id_col.strip().lower()]
    elif not candidates and header[0] == "unnamed: 0":
        candidates = [header[0]]
    if len(candidates) != 1 or candidates[0] not in table:
        raise ValueError("Specify the ID column in the SDC mean matrix with --sdc-mean-id-col")
    id_col = candidates[0]
    ids = normalize_id(table.pop(id_col))
    if ids.empty or ids.isna().any() or ids.duplicated().any() or (
            id_col == "unnamed: 0" and not args.sdc_mean_id_col and list(ids) == list(map(str, range(len(ids))))):
        raise ValueError("The SDC mean matrix needs unique, nonmissing patient IDs")
    table.index = pd.Index(ids, name="id")
    means = ([args.sdc_mean_col.strip().lower()] if args.sdc_mean_col
             else [c for c in ("mean_sdc", "sdc_mean") if c in table])
    if means:
        if len(means) != 1 or means[0] not in table:
            raise ValueError("Specify a unique existing SDC mean column with --sdc-mean-col")
        numeric = table[means].apply(pd.to_numeric, errors="raise")
        method = means[0]
    else:
        roi = {}
        for column in table:
            match = re.fullmatch(r"(?:(?:sdc[_ -]*)?(?:roi|parcel|region|label)[_ -]*)?(\d+)(?:\.0+)?", column)
            if match:
                index = int(match[1])
                if index in roi:
                    raise ValueError(f"Duplicate ROI {index} in the SDC mean matrix")
                roi[index] = column
        if set(roi) != set(range(1, 157)):
            raise ValueError("SDC mean matrix needs ROI columns 1–156 or an explicit --sdc-mean-col")
        numeric = table[[roi[i] for i in range(1, 157)]].apply(pd.to_numeric, errors="raise")
        method = "equal mean of 156 complete ROIs, including zero values"
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Infinite SDC means or ROI values")
    return numeric.mean(axis=1, skipna=False).rename("mean_sdc"), {
        "path": str(path), "sha256": CORE.sha256(path), "id_column": id_col, "method": method,
    }


def paired_features(features):
    return [f"{mode}__{name}" for mode in SCORES for name in features] if len(features) >= 2 else []


def prepare_frames(frames, covariates, sdc, mean_sdc, split, selected):
    data, rows = {}, []
    for tag, frame in frames.items():
        outcome = tag + "_mrs"
        complete = frame[[outcome, *covariates]].notna().all(axis=1)
        current = frame.loc[complete, [outcome, *covariates]].copy()
        if current.empty:
            raise ValueError(f"{tag}: no patients with mRS and the original 11 covariates")
        data[tag] = current.join(frame[sdc.columns].add_prefix("FDC__"), validate="1:1").join(
            sdc.add_prefix("SDC__"), validate="1:1")
        extra = []
        if mean_sdc is not None:
            data[tag] = data[tag].join(mean_sdc, validate="1:1")
            extra.append("mean_sdc")
        planned_missing = 0
        for (visit, repeat, fold), chosen in selected.items():
            if visit == tag:
                test = data[tag].loc[split.loc[current.index, repeat].eq(fold)]
                planned_missing += int(test[extra + paired_features(chosen)].isna().any(axis=1).sum())
        rows.append(dict(timepoint=tag, n_roster=len(frame), n_eligible=len(current),
                         n_matched_sdc_id=int(current.index.isin(sdc.index).sum()),
                         n_planned_oof=len(current) * len(split.columns),
                         n_planned_oof_missing_pair_inputs=planned_missing))
    return data, pd.DataFrame(rows)


def init_worker(frames, split, covariates, selected):
    upstream = CORE.get_upstream()
    upstream["06"].known_continuous_covariates.update(["mean_sdc", *SCORES.values()])
    WORKER.update(frames=frames, split=split, covariates=covariates, selected=selected, upstream=upstream)


def fit_one_model(train, held, outcome, covariates, mode, orientation, module):
    score_terms = [SCORES[name] for name in MODEL_SCORES[mode]]
    terms = [*covariates, *score_terms]
    y, design, dropped = module.build_design(train, outcome, terms)
    if not y.index.equals(train.index) or not set(score_terms).issubset(design):
        raise ValueError("Unexpected loss of paired training rows or missing PC1 in ordinal design")
    fit, warnings = EFFECTS._effect_ordinal(y, design)
    test_x, invalid = cv._test_design(train, held, terms, design.columns, module)
    available = held.index[invalid.eq("") & held[outcome].isin(y.unique())]
    invalid.loc[invalid.eq("") & ~held[outcome].isin(y.unique())] = "Observed mRS level absent in training"
    prob = pd.Series(np.nan, index=held.index)
    if len(available):
        levels = np.sort(y.unique())
        pred = np.asarray(fit.model.predict(fit.params, exog=test_x.loc[available]))
        if pred.shape != (len(available), len(levels)):
            raise ValueError("Unexpected held-out ordinal probability dimensions")
        good = (np.isfinite(pred).all(axis=1) & (pred >= 0).all(axis=1) & (pred <= 1).all(axis=1)
                & np.isclose(pred.sum(axis=1), 1, atol=1e-8, rtol=0))
        obs = np.searchsorted(levels, held.loc[available, outcome].astype(int).to_numpy())
        prob.loc[available[good]] = pred[np.arange(len(available))[good], obs[good]]
        invalid.loc[available[~good]] = "Invalid held-out probabilities"
    effects = []
    for name, term in zip(MODEL_SCORES[mode], score_terms):
        beta = float(fit.params[term]) if orientation[name] else np.nan
        with np.errstate(over="ignore", under="ignore"):
            odds_ratio = float(np.exp(beta))
        valid_or = np.isfinite(odds_ratio) and odds_ratio > 0
        effects.append(dict(component=name, beta_per_train_sd=beta,
                            or_per_train_sd=odds_ratio if valid_or else np.nan,
                            orientation_defined=orientation[name]))
    return prob, invalid, effects, {"aic": float(2 * len(fit.params) - 2 * fit.llf),
                                    "dropped": ";".join(dropped), "warnings": warnings}


def fit_fold(key):
    tag, repeat, fold = key
    data = WORKER["frames"][tag]
    labels = WORKER["split"].loc[data.index, repeat]
    covariates, upstream = WORKER["covariates"], WORKER["upstream"]
    features = WORKER["selected"][key]
    outcome = tag + "_mrs"
    train, test = data.loc[labels.ne(fold)].copy(), data.loc[labels.eq(fold)].copy()
    required = [*covariates, *paired_features(features)]
    train = train.dropna(subset=required)
    held = test.dropna(subset=required).copy()
    meta = dict(zip(FOLD_KEYS, key))
    common = dict(**meta, n_selected=len(features), n_train=len(train), n_test=len(test),
                  n_test_complete_pair_inputs=len(held))
    out = pd.DataFrame({"y": test[outcome].astype(int), "reason": "Missing model covariate or paired Fisher Z"})
    out.loc[held.index, "reason"] = ""
    diagnostics, weights, associations, orientation = [], [], [], {}
    fallback = len(features) < 2
    pca_error = ""
    for mode, score in SCORES.items():
        out[score] = np.nan
        if fallback or pca_error:
            continue
        try:
            cols = [f"{mode}__{name}" for name in features]
            x, xt = train[cols].set_axis(features, axis=1), held[cols].set_axis(features, axis=1)
            if len(train) < 20 or x.nunique().lt(2).any():
                raise ValueError("Too few paired training cases or a selected map is constant")
            p, pt, rows = cv._project_pc(x, xt, features, upstream["05"])
            sign, cosine = EFFECTS.pc_anchor_direction(pd.Series({r["feature"]: r["weight"] for r in rows}), features)
            orientation[mode] = bool(sign)
            multiplier = sign or 1
            train[score], held[score] = p * multiplier, pt * multiplier
            out.loc[held.index, score] = held[score]
            for row in rows:
                weights.append(dict(**meta, modality=mode, anchor_cosine=cosine,
                                    orientation_multiplier=multiplier, orientation_defined=bool(sign),
                                    **dict(row, weight=row["weight"] * multiplier)))
        except cv.FIT_ERRORS as exc:
            pca_error = f"{mode} PCA: {exc}"

    base = None
    for mode in MODEL_SCORES:
        result = dict(**common, model=mode, status="failed", n_scored=0, reason="")
        out[f"p_observed_{mode}"] = np.nan
        try:
            if pca_error:
                raise ValueError(pca_error)
            if fallback and mode != "BASE":
                if base is None:
                    raise ValueError("Fallback baseline failed")
                prob, invalid, details = base
                effects = []
            else:
                prob, invalid, effects, details = fit_one_model(train, held, outcome, covariates, mode,
                                                               orientation, upstream["06"])
                if mode == "BASE":
                    base = (prob, invalid, details)
            out.loc[held.index, f"p_observed_{mode}"] = prob
            issues = invalid[invalid.ne("")]
            blank = out.loc[issues.index, "reason"].eq("")
            out.loc[issues.index[blank], "reason"] = mode + ": " + issues.loc[blank]
            result.update(**details, n_scored=int(prob.notna().sum()),
                          status="fallback" if fallback else "ok",
                          reason="Fewer than two FDC-selected maps" if fallback else "")
            associations.extend(dict(**common, model=mode, **effect) for effect in effects)
        except cv.FIT_ERRORS as exc:
            result["reason"] = str(exc)
            blank = out.loc[held.index, "reason"].eq("")
            out.loc[held.index[blank], "reason"] = f"{mode}: {exc}"
        diagnostics.append(result)

    for mode in MODEL_SCORES:
        out[f"loss_{mode}"] = -np.log(out[f"p_observed_{mode}"].clip(lower=np.finfo(float).eps))
    out["paired_ok"] = out[LOSS_COLUMNS].notna().all(axis=1)
    out.insert(0, "id", out.index)
    return dict(oof=out.assign(**meta).to_dict("records"), diagnostics=diagnostics,
                pca=weights, associations=associations)


def summarize(oof, diagnostics, n_boot, seed):
    by_repeat, by_visit = [], []
    rng = np.random.default_rng(seed)
    for tag in TAGS:
        current = oof.loc[oof.timepoint.eq(tag)]
        reps = sorted(current["repeat"].unique())
        n_patients = current.id.nunique()
        if (current.duplicated(["id", "repeat"]).any() or not current.groupby("id").size().eq(len(reps)).all()):
            raise ValueError(f"{tag}: unexpected paired OOF keys")
        visit = dict(timepoint=tag, n_patients=n_patients, n_repeats=len(reps))
        for repeat, group in current.groupby("repeat"):
            d = diagnostics.loc[diagnostics.timepoint.eq(tag) & diagnostics["repeat"].eq(repeat)]
            good = group.loc[group.paired_ok]
            failed = d.loc[d.status.eq("failed"), "fold"].nunique()
            row = dict(timepoint=tag, repeat=repeat, n_eligible=len(group), n_paired=len(good),
                       coverage=len(good) / len(group), n_failed_folds=failed,
                       n_fallback_folds=d.loc[d.status.eq("fallback"), "fold"].nunique(),
                       complete=not failed and len(group) == len(good))
            if row["complete"]:
                row.update(good[LOSS_COLUMNS].mean().to_dict())
                row.update({name: row[f"loss_{before}"] - row[f"loss_{after}"]
                            for name, (before, after) in CONTRASTS.items()})
            by_repeat.append(row)
        counts = pd.DataFrame(by_repeat).loc[lambda df: df.timepoint.eq(tag)]
        visit.update(n_planned_oof=len(current), n_paired_oof=int(current.paired_ok.sum()),
                     n_complete_repeats=int(counts.complete.sum()), min_repeat_coverage=float(counts.coverage.min()),
                     n_failed_folds=int(counts.n_failed_folds.sum()), n_fallback_folds=int(counts.n_fallback_folds.sum()),
                     complete=bool(counts.complete.all()), n_active_folds=len(reps) * 5 - int(
                         counts.n_failed_folds.sum() + counts.n_fallback_folds.sum()))
        visit.update(dict.fromkeys(LOSS_COLUMNS, np.nan))
        for name in CONTRASTS:
            visit.update({name: np.nan, name + "_ci_low": np.nan, name + "_ci_high": np.nan})
        if visit["complete"] and visit["n_active_folds"]:
            patients = current.groupby("id", sort=True)[LOSS_COLUMNS].mean()
            visit.update(patients.mean().to_dict())
            differences = np.column_stack([patients[f"loss_{a}"] - patients[f"loss_{b}"]
                                           for a, b in CONTRASTS.values()])
            center = differences.mean(axis=0)
            bounds = np.full((2, len(CONTRASTS)), np.nan)
            if n_boot and n_patients > 1:
                draws = np.empty((n_boot, len(CONTRASTS)))
                for start in range(0, n_boot, 32):
                    size = min(32, n_boot - start)
                    index = rng.integers(0, n_patients, size=(size, n_patients))
                    draws[start:start + size] = differences[index].mean(axis=1)
                bounds = np.quantile(draws, [0.025, 0.975], axis=0)
            for i, name in enumerate(CONTRASTS):
                visit.update({name: center[i], name + "_ci_low": bounds[0, i], name + "_ci_high": bounds[1, i]})
        by_visit.append(visit)
    repeat_columns = ["timepoint", "repeat", "n_eligible", "n_paired", "coverage", "n_failed_folds",
                      "n_fallback_folds", "complete", *LOSS_COLUMNS, *CONTRASTS]
    return pd.DataFrame(by_repeat, columns=repeat_columns), pd.DataFrame(by_visit)


def summarize_associations(associations):
    rows = []
    for tag in TAGS:
        for model, components in MODEL_SCORES.items():
            for component in components:
                group = associations.loc[associations.timepoint.eq(tag) & associations.model.eq(model)
                                         & associations.component.eq(component)]
                values = group.or_per_train_sd.dropna()
                qs = values.quantile([0.025, 0.5, 0.975]).to_numpy()
                rows.append(dict(timepoint=tag, model=model, component=component, n_fitted=len(group),
                                 n_estimable=len(values), or_p025=qs[0], or_median=qs[1], or_p975=qs[2]))
    return pd.DataFrame(rows)


def execute(args):
    args.cv_dir = args.cv_dir.resolve()
    project = args.cv_dir.parent
    clinical = project / "FDC_NT_without_3death"
    args.clinical_csv1 = args.clinical_csv1 or clinical / "merged_clinical_lesion.csv"
    args.clinical_csv2 = args.clinical_csv2 or clinical / "phenotype.csv"
    args.cst_load_csv = args.cst_load_csv or clinical / "cst_load.csv"
    args.archive_dir = args.archive_dir or args.cv_dir / "results" / "sas_cv_r20_20261204_021259_2614141"
    sdc_dir = project / "C3" / "C3_SDC_NT" / "4S156"
    args.sdc_nt_csv = args.sdc_nt_csv or sdc_dir / "SDC_NT_FisherZ_4S156.csv"
    args.sdc_mean_csv = args.sdc_mean_csv or sdc_dir / "SDC_mean_matrix_4S156.csv"
    upstream = CORE.get_upstream()
    frames, covariates, split, screen, selected = recover_original(args, upstream)
    needed = sorted(set().union(*(set(group) for group in selected.values() if len(group) >= 2)))
    if not needed:
        raise ValueError("The requested archive subset has no fold with at least two selected maps")
    normalize_id = upstream["06"].normalize_id
    sdc, sdc_metadata = load_sdc(args, needed, normalize_id)
    if not split.index.isin(sdc.index).any():
        raise ValueError("No SDC patient IDs match the archived C3 roster")
    mean_sdc, mean_metadata = (load_mean_sdc(args, normalize_id) if args.baseline == "both-means"
                               else (None, None))
    data, counts = prepare_frames(frames, covariates, sdc, mean_sdc, split, selected)
    if mean_sdc is not None:
        covariates.append("mean_sdc")
    tasks = [(tag, repeat, fold) for repeat in sorted(split) for fold in LEVELS for tag in TAGS]
    print(f"FDC archive: {args.archive_dir.resolve()}\nSDC mapping: {sdc_metadata['columns']}", flush=True)
    print(counts.to_string(index=False), flush=True)
    if args.check_only:
        return 0

    output = (args.out_dir or args.cv_dir / "results_fdc_sdc_incremental" /
              f"{args.baseline}_{datetime.now():%Y%m%d_%H%M%S_%f}").resolve()
    archive_files = ("run_manifest.json", "fold_assignments.csv", "fold_screening.csv", "fold_diagnostics.csv")
    settings = dict(archive=str(args.archive_dir.resolve()), baseline=args.baseline, covariates=covariates,
                    repeats=len(split.columns), folds=5, bootstrap=args.bootstrap, bootstrap_seed=args.bootstrap_seed,
                    sdc_nt=sdc_metadata, sdc_mean=mean_metadata,
                    archive_reads={name: CORE.sha256(args.archive_dir / name) for name in archive_files},
                    code={name: CORE.sha256(HERE / name) for name in (Path(__file__).name, "08_run_repeated_cv.py",
                         "11_fold_effects_freeze9.py", "12_sdc_vs_fdc_fixed9.py", "cv_inputs.py", "cv_models.py")},
                    python=sys.version.split()[0], packages={package: importlib.metadata.version(package) for package in
                         ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn")},
                    interval="Pointwise patient bootstrap of repeat-averaged paired OOF losses; conditional on existing fits")
    output.mkdir(parents=True, exist_ok=True)
    with CORE.output_lock(output):
        manifest = output / "run_manifest.json"
        if manifest.exists():
            previous = json.loads(manifest.read_text(encoding="utf-8"))
            if not args.resume or previous["settings"] != settings:
                raise ValueError("Existing directory: use --resume with identical inputs and settings or a new --out-dir")
        elif any(path.name != ".cv.lock" for path in output.iterdir()):
            raise ValueError("Choose an empty --out-dir")
        elif args.resume:
            raise ValueError("Cannot resume a run without its manifest")
        CORE.write_json(manifest, dict(settings=settings, status="running"))
        (output / "checkpoints").mkdir(exist_ok=True)
        pending = [key for key in tasks if not CORE.checkpoint_path(output, key).is_file()]
        print(f"Results: {output}\nPending folds: {len(pending)}/{len(tasks)}", flush=True)

        def save_results(results):
            for i, (key, records) in enumerate(zip(pending, results), start=1):
                CORE.write_json(CORE.checkpoint_path(output, key), records)
                if i % 15 == 0 or i == len(pending):
                    print(f"Completed pending folds: {i}/{len(pending)}", flush=True)

        worker_args = (data, split, covariates, selected)
        if pending and args.jobs == 1:
            init_worker(*worker_args)
            save_results(map(fit_fold, pending))
        elif pending:
            with ProcessPoolExecutor(max_workers=min(len(pending), args.jobs), initializer=init_worker,
                                     initargs=worker_args) as pool:
                save_results(pool.map(fit_fold, pending, chunksize=1))

        tables = {name: [] for name in ("oof", "diagnostics", "pca", "associations")}
        for key in tasks:
            record = json.loads(CORE.checkpoint_path(output, key).read_text(encoding="utf-8"))
            for name, rows in tables.items():
                rows.extend(record[name])
        oof = pd.DataFrame(tables["oof"])
        diagnostics = pd.DataFrame(tables["diagnostics"])
        associations = pd.DataFrame(tables["associations"], columns=[*FOLD_KEYS, "n_selected", "n_train", "n_test",
            "n_test_complete_pair_inputs", "model", "component", "beta_per_train_sd", "or_per_train_sd",
            "orientation_defined"])
        by_repeat, by_visit = summarize(oof, diagnostics, args.bootstrap, args.bootstrap_seed)
        for name, table in (("sample_counts", counts), ("fold_map_selection", screen),
                            ("fold_pca", pd.DataFrame(tables["pca"])), ("fold_diagnostics", diagnostics),
                            ("fold_mrs_associations", associations), ("oof_predictions", oof),
                            ("mrs_associations_by_timepoint", summarize_associations(associations)),
                            ("metrics_by_repeat", by_repeat), ("metrics_by_timepoint", by_visit)):
            CORE.write_csv(output / f"{name}.csv", table)
        complete = bool(by_visit.complete.all() and by_visit.n_active_folds.gt(0).all())
        CORE.write_json(manifest, dict(settings=settings, status="completed" if complete else "incomplete"))
        print(by_visit[["timepoint", "n_patients", "min_repeat_coverage", "n_failed_folds", *CONTRASTS]].to_string(index=False), flush=True)
        return 0 if complete else 2


if __name__ == "__main__":
    try:
        sys.exit(execute(parse_args()))
    except (ValueError, RuntimeError, OSError, KeyError, ImportError) as error:
        sys.exit(f"C3 FDC/SDC: {error}")
