#!/usr/bin/env python3
"""Test the nine retained 4S156 FDC–NT maps and their pooled PC1 in the C3 cohort."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib import import_module
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
from statsmodels.stats.multitest import multipletests


HERE = Path(__file__).resolve().parent
TAGS = ("m3", "m6", "m12")
MEAN_TERMS = {"mean_fdc", "mean_sdc"}
FIT_ERRORS = (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError)
WALD_FIELDS = ("beta", "se", "or_higher_mrs", "or_ci95_low", "or_ci95_high", "p_wald")


def parse_args(core):
    cv_dir = core.HERE.parent
    project = cv_dir.parent
    clinical = project / "FDC_NT_without_3death"
    parser = argparse.ArgumentParser(description=__doc__)
    core.add_input_args(parser)
    parser.set_defaults(
        clinical_csv1=clinical / "merged_clinical_lesion.csv", clinical_csv2=clinical / "phenotype.csv",
        tableone_root=project / "tableone_outputs", cst_load_csv=None, cst_id_col=None,
        baseline_sas=cv_dir / "c3_bl_v1y_210714.sas7bdat", sas_id_col="code_n",
    )
    parser.add_argument("--no-baseline-sas", dest="baseline_sas", action="store_const", const=None,
                        help="Use the three medical history fields already present in the clinical CSVs.")
    parser.add_argument("--sdc-mean-csv", type=Path,
                        default=project / "C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv")
    parser.add_argument("--sdc-mean-id-col", help="Patient ID column in the mean SDC CSV.")
    parser.add_argument("--sdc-mean-col", help="Patient mean column, if supplied instead of 156 ROI values.")
    parser.add_argument("--check-only", action="store_true", help="Check input matching and count complete cases.")
    parser.add_argument("--out-dir", type=Path, help="New output directory for the full-cohort analysis.")
    return parser.parse_args()


def load_cohort(args, core, effects, upstream):
    launcher = import_module("30_run_c3_cv_recomputed_cst")
    project = core.HERE.parent.parent
    updated = project / "C3" / launcher.CST_FILENAMES[1]
    cst_path = Path(args.cst_load_csv) if args.cst_load_csv else (updated if updated.is_file() else None)
    args.cst_load_csv, args.cst_id_col = launcher.cst_input(project, cst_path, args.cst_id_col)
    for tag in TAGS:
        flag = f"{tag}_fdnt"
        default = Path(args.tableone_root) / "s156" / f"FDNT_absFDC_FisherZ_4S156_s156_{tag}.csv"
        if getattr(args, flag) is None and default.is_file():
            setattr(args, flag, default)

    model = upstream["06"]
    features = list(effects.FREEZE_NINE_FEATURES)
    candidates = [name.lower() for name in upstream["04"].feature_cols]
    if len(features) != 9 or len(candidates) != 13 or not set(features) <= set(candidates):
        raise ValueError("The fixed nine maps do not match the original 13-candidate panel.")
    excluded = [name for name in candidates if name not in features]
    covariates = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc", "mean_sdc"]
    model.known_continuous_covariates.update([*features, "mean_sdc"])
    frames = core.load_inputs(args, upstream)
    mean_sdc, sdc_audit = import_module("16_cv_fdc_sdc_incremental").load_mean_sdc(args, model.normalize_id)
    for tag, frame in frames.items():
        joined = frame.join(mean_sdc, validate="one_to_one")
        joined.attrs = frame.attrs.copy()
        frames[tag] = joined
    return frames, features, excluded, covariates, sdc_audit


def audit_cohorts(frames, features, covariates, effects):
    _, pooled = effects._freeze_matrices(frames, features, "ABS", TAGS)
    pca_ids = pooled.index[pooled.notna().all(axis=1)]
    rows = []
    for tag, frame in frames.items():
        observed = frame[f"{tag}_mrs"].notna()
        complete11 = observed & frame[[name for name in covariates if name != "mean_sdc"]].notna().all(axis=1)
        complete12 = complete11 & frame["mean_sdc"].notna()
        pc_ready = frame.index.isin(pca_ids)
        rows.append(dict(timepoint=tag, n_visit_roster=len(frame), n_valid_mrs=int(observed.sum()),
                         n_valid_mrs_cst=int((observed & frame["cst_load(%)"].notna()).sum()),
                         n_valid_mrs_complete_11=int(complete11.sum()),
                         n_lost_to_mean_sdc=int((complete11 & ~complete12).sum()),
                         n_valid_mrs_complete_12=int(complete12.sum()),
                         n_with_complete_nine_this_visit=int(frame[features].notna().all(axis=1).sum()),
                         n_pc1_model=int((complete12 & pc_ready).sum())))
    return pd.DataFrame(rows), len(pooled), len(pca_ids)


def wald_effect(beta, se):
    if not np.isfinite([beta, se]).all() or se <= 0:
        raise ValueError("The coefficient has no positive finite standard error.")
    limit = norm.ppf(0.975) * se
    with np.errstate(over="ignore", under="ignore"):
        odds, lower, upper = np.exp([beta, beta - limit, beta + limit])
    if not np.isfinite([odds, lower, upper]).all() or lower <= 0:
        raise ValueError("Nonfinite odds ratio or confidence limits.")
    return dict(beta=float(beta), se=float(se), or_higher_mrs=float(odds), or_ci95_low=float(lower),
                or_ci95_high=float(upper), p_wald=float(2 * norm.sf(abs(beta / se))))


def fit_individual(frames, features, covariates, model, effects):
    rows = []
    for tag, frame in frames.items():
        outcome = f"{tag}_mrs"
        base = frame[[outcome, *covariates]].dropna()
        for feature in features:
            sample = base.join(frame[feature], validate="one_to_one").dropna()
            row = dict(timepoint=tag, feature=feature, n_model=len(sample), n_mrs_levels=sample[outcome].nunique(),
                       status="failed", reason="", warnings="", dropped_covariates="",
                       **dict.fromkeys(WALD_FIELDS, np.nan))
            try:
                y, x, dropped = model.build_design(sample, outcome, [*covariates, feature])
                row["dropped_covariates"] = ";".join(name for name in dropped if name != feature)
                if not {feature, *MEAN_TERMS} <= set(x.columns):
                    raise ValueError("The FDC–NT feature, mean FDC or mean SDC was not estimable.")
                if not y.index.equals(sample.index):
                    raise ValueError("The fitted sample does not match the complete-case input.")
                fit, warnings = effects._effect_ordinal(y, x)
                row["warnings"] = warnings
                row.update(wald_effect(fit.params[feature], fit.bse[feature]), status="ok")
            except FIT_ERRORS as exc:
                row["reason"] = str(exc)
            rows.append(row)
        print(f"{tag}: fitted {len(features)} individual FDC–NT models (attempted)", flush=True)
    table = pd.DataFrame(rows)
    table["p_bonferroni_9"] = (table["p_wald"] * len(features)).clip(upper=1.0)
    p = table["p_bonferroni_9"]
    table["bonferroni_significant"] = p.le(0.05).astype("boolean").where(p.notna())
    return table


def fit_pc1(frames, scores, covariates, model, effects, audit):
    rows = []
    for tag, frame in frames.items():
        outcome = f"{tag}_mrs"
        count = int(audit.loc[audit["timepoint"].eq(tag), "n_pc1_model"].iat[0])
        row = dict(timepoint=tag, n_model=count, unit="one pooled discovery-cohort PC1 SD",
                   status="failed", reason="", p_lrt=np.nan, lrt_chi2=np.nan, delta_aic=np.nan,
                   **dict.fromkeys(WALD_FIELDS, np.nan))
        try:
            effect = effects.fit_score_effect(frame, outcome, covariates, scores["ABS", tag], model)
            if effect["n_model"] != count:
                raise ValueError("The paired model sample does not match the input audit.")
            dropped = set(effect["base_dropped"].split(";"))
            if dropped & MEAN_TERMS:
                raise ValueError("Mean FDC or mean SDC was not estimable in the paired model.")
            row.update(effect)
            row.update(wald_effect(effect["beta_per_input_unit"], effect["se_per_input_unit"]))
            lr = max(0.0, 2 * (effect["llf_extended"] - effect["llf_base"]))
            row.update(status="ok", lrt_chi2=lr, p_lrt=float(chi2.sf(lr, 1)))
        except FIT_ERRORS as exc:
            row["reason"] = str(exc)
        rows.append(row)
        print(f"{tag} pooled PC1: {row['status']} (n={count})", flush=True)
    table = pd.DataFrame(rows)
    for field in ("p_wald", "p_lrt"):
        p = table[field]
        table[f"{field}_holm_3"] = pd.Series(multipletests(p.fillna(1), method="holm")[1]).where(p.notna())
    return table


def execute(args, core):
    effects = import_module("11_fold_effects_freeze9")
    upstream = core.get_upstream()
    frames, features, excluded, covariates, sdc_audit = load_cohort(args, core, effects, upstream)
    counts, n_union, n_pca = audit_cohorts(frames, features, covariates, effects)
    print(f"Mean SDC: {sdc_audit['path']} ({sdc_audit['method']})")
    print(f"Discovery roster: {n_union} unique patients; complete nine-map PCA inputs: {n_pca}")
    print(counts.to_string(index=False), flush=True)
    if args.check_only:
        return 0 if n_pca >= 2 and counts["n_pc1_model"].ge(20).all() else 2

    out = args.out_dir or core.HERE.parent / "results_full_cohort_fixed9" / f"full9_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out = out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    core.write_csv(out / "analysis_counts.csv", counts)
    core.write_json(out / "analysis_manifest.json", dict(
        features=features, excluded=excluded, covariates=covariates, timepoints=TAGS,
        fdc_representation="4S156 ABS Fisher Z", pca_fit="pooled unique discovery roster, complete nine maps",
        cst_path=str(args.cst_load_csv), cst_id_col=args.cst_id_col, mean_sdc=sdc_audit,
        clinical_csv1=str(args.clinical_csv1), clinical_csv2=str(args.clinical_csv2),
        baseline_sas=str(args.baseline_sas) if args.baseline_sas else None, sas_id_col=args.sas_id_col,
        fdnt_inputs={tag: frame.attrs["audit"]["fdnt_path"] for tag, frame in frames.items()},
        individual_correction="Bonferroni across nine maps per follow-up",
        pc1_correction="Holm across the three follow-ups", n_unique_discovery=n_union, n_pca=n_pca,
    ))
    print(f"Output directory: {out}", flush=True)
    individual = fit_individual(frames, features, covariates, upstream["06"], effects)
    core.write_csv(out / "single_nt_ordinal.csv", individual)
    scores, _ = effects.freeze_nine({"ABS": frames}, features, upstream, out, allow_single_mode=True)
    pc1 = fit_pc1(frames, scores, covariates, upstream["06"], effects, counts)
    core.write_csv(out / "pc1_mrs_ordinal.csv", pc1)
    return 0 if individual["status"].eq("ok").all() and pc1["status"].eq("ok").all() else 2


def main():
    for folder in (HERE, HERE / "fdc_nt_cv_sas", HERE.parent / "fdc_nt_cv_sas"):
        if (folder / "08_run_repeated_cv.py").is_file():
            sys.path.insert(0, str(folder))
            break
    try:
        core = import_module("08_run_repeated_cv")
        return execute(parse_args(core), core)
    except (OSError, ImportError, ValueError, KeyError, np.linalg.LinAlgError) as exc:
        print(f"C3 fixed-nine full-cohort analysis: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
