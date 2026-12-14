#!/usr/bin/env python3
"""Apply the frozen C3 eight-map 4S156 ABS score and validate ordinal mRS in GB2."""

from __future__ import annotations

import argparse
from hashlib import sha256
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

from gb2_inputs import C3_COVARIATES, TAGS, load_gb_clinical, load_gb_features

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
EIGHT_FEATURES = {
    "5ht1a_way_hc36_savli", "5ht1b_p943_hc65_gallezot", "5ht2a_cimbi_hc29_beliveau",
    "5ht6_gsk_hc30_radhakrishnan", "5htt_dasb_hc100_beliveau", "a4b2_flubatine_hc30_hillmer",
    "gabaa-bz_flumazenil_hc16_norgaard", "mglur5_abp_hc22_rosaneto",
}
ADJUSTMENT = (*C3_COVARIATES, "group", "hospital")
WEIGHT = "unit_pc1_fisher_z_weight"
INTERCEPT = "unit_pc1_intercept"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula", type=Path, required=True, help="C3 pooled 4S156 ABS eight-map formula CSV.")
    parser.add_argument("--out-dir", "--out", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--gb-root", type=Path, help="Default: PROJECT/GB2.")
    parser.add_argument("--model-code", "--cv-code-dir", type=Path, help="Original C3 code with upstream/ and 08/11 scripts.")
    parser.add_argument("--fisher-z", type=Path)
    parser.add_argument("--roi-counts", type=Path)
    parser.add_argument("--c3-pet", type=Path)
    parser.add_argument("--gb-pet", type=Path)
    parser.add_argument("--clinical", type=Path)
    parser.add_argument("--clinical-sheet", default="Sheet1")
    parser.add_argument("--clinical-id-col", default="ID")
    parser.add_argument("--hospital-col", help="Explicit Cxxx center column when multiple aliases occur.")
    parser.add_argument("--mean-fdc", type=Path, help="Default: original 4S156 prepared 01_merged.csv.")
    parser.add_argument("--mean-sdc", type=Path)
    parser.add_argument("--roster", type=Path, help="Explicit eligible patient index; defaults to mean-FDC table IDs.")
    parser.add_argument("--min-roi", type=int, default=125,
                        help="Minimum paired 4S156 ROIs. The previous GB2 ABS validation used 125.")
    parser.add_argument("--check-only", action="store_true", help="Audit inputs and eligible samples without fitting.")
    return parser.parse_args()


def input_paths(args):
    gb = (args.gb_root or args.project_root / "GB2").expanduser().resolve()
    spatial = gb / "GB_FDC_NT_ABS_POS_NEG" / "4S156"
    counts = spatial / "FDC_ABS_NT_NvalidROI_4S156.csv"
    if not counts.is_file() and (spatial / "FDC_ABS_NT_ValidROI_4S156.csv").is_file():
        counts = spatial / "FDC_ABS_NT_ValidROI_4S156.csv"
    paths = {
        "formula": args.formula,
        "fisher_z": args.fisher_z or spatial / "FDC_ABS_NT_FisherZ_4S156.csv",
        "roi_counts": args.roi_counts or counts,
        "c3_pet": args.c3_pet or args.project_root / "C3" / "FDC_NT_ABS_POS_NEG" / "4S156" / "NT_receptor_matrix.csv",
        "gb_pet": args.gb_pet or spatial / "NT_receptor_matrix.csv",
        "clinical": args.clinical or gb / "GB2_selected_afterthrombolysis_CST.xlsx",
        "mean_fdc": args.mean_fdc or gb / "ABS_EXTERNAL_NONZERO_V1" / "prepared" / "4S156" / "01_merged.csv",
        "mean_sdc": args.mean_sdc or gb / "GB2_SDC_4S156" / "mean_SDC.csv",
        "roster": args.roster,
    }
    paths = {label: path.expanduser().resolve() for label, path in paths.items() if path is not None}
    missing = [f"{label}: {path}" for label, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing GB2 validation input files:\n  " + "\n  ".join(missing))
    return paths


def load_formula(path):
    formula = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    if "mode" in formula:
        formula = formula.loc[formula["mode"].astype(str).str.upper().eq("ABS")]
    if "formula_scope" in formula:
        formula = formula.loc[formula["formula_scope"].astype(str).str.lower().eq("pooled")]
    required = {"feature", "feature_order", WEIGHT, INTERCEPT}
    if not required.issubset(formula):
        raise ValueError(f"C3 frozen formula lacks {sorted(required - set(formula))}")
    if "formula_id" in formula and formula["formula_id"].nunique(dropna=False) != 1:
        raise ValueError("Expected one pooled C3 ABS fixed-eight formula")
    if len(formula) != 8 or set(formula["feature"]) != EIGHT_FEATURES:
        raise ValueError("The frozen C3 formula and selected eight original ABS features differ")
    formula = formula.sort_values("feature_order").set_index("feature")
    if list(formula["feature_order"]) != list(range(1, 9)):
        raise ValueError("C3 frozen feature order must be 1–8")
    if not np.isfinite(formula[[WEIGHT, INTERCEPT]].to_numpy(float)).all() or formula[INTERCEPT].nunique() != 1:
        raise ValueError("Nonfinite or inconsistent coefficients in the locked C3 scoring formula")
    return formula


def frozen_score(z, formula):
    values = z.loc[:, formula.index]
    score = values.dot(formula[WEIGHT]) + float(formula[INTERCEPT].iloc[0])
    return score.rename("pc1_c3_sd")


def original_model(code_dir):
    candidates = ((code_dir,) if code_dir else (HERE / "legacy" / "core", HERE / "legacy", HERE / "c3_original", HERE,
                  HERE.parent.parent / "C3_7582_analysis", HERE.parent.parent))
    for path in candidates:
        if (path / "08_run_repeated_cv.py").is_file() and (path / "11_fold_effects_freeze9.py").is_file():
            sys.path.insert(0, str(path.resolve()))
            core = import_module("08_run_repeated_cv")
            model = core.get_upstream()["06"]
            model.known_categorical_covariates.update(("group", "hospital"))
            model.known_continuous_covariates.add("mean_sdc")
            return core, model, import_module("11_fold_effects_freeze9")
    raise FileNotFoundError("Original C3 modeling files are missing; set --model-code.")


def visit_model_inputs(frame, score, tag, model):
    outcome = f"{tag}_mrs"
    eligible = frame.assign(**{outcome: model.valid_mrs(frame[outcome])})
    inputs_complete = eligible.loc[:, list(ADJUSTMENT)].notna().all(axis=1) & score.notna()
    complete_cases = eligible.loc[inputs_complete & eligible[outcome].notna()]
    sample = complete_cases
    separated_sites = []
    # An unpenalized center intercept is separated if every outcome in that center
    # lies in the lowest or highest available category. Its profile likelihood
    # contribution approaches zero on the log scale and supplies no finite estimate.
    while sample[outcome].nunique() >= 2:
        limits = sample.groupby("hospital")[outcome].agg(["min", "max"])
        equal = limits["min"].eq(limits["max"])
        extreme = limits["min"].isin((sample[outcome].min(), sample[outcome].max()))
        omit = limits.index[equal & extreme]
        if omit.empty:
            break
        separated_sites.extend(omit)
        sample = sample.loc[~sample["hospital"].isin(omit)]
    # GB2 was allocated by center. A group indicator that is constant within every
    # included hospital is a linear combination of the hospital indicator design.
    groups_per_site = sample.groupby("hospital")["group"].nunique()
    absorbed = not sample.empty and groups_per_site.le(1).all()
    covariates = [name for name in ADJUSTMENT if not (absorbed and name == "group")]
    details = {
        "timepoint": tag, "n_original_analysis_roster": len(frame), "n_valid_mrs": int(eligible[outcome].notna().sum()),
        "n_complete_case": len(complete_cases), "n_eligible_estimable": len(sample),
        "n_excluded_exactly_separated_hospital": len(complete_cases) - len(sample),
        "separated_hospital_codes": ";".join(sorted(separated_sites)),
        "n_mrs_levels": int(sample[outcome].nunique()),
        "n_hospitals": int(sample["hospital"].nunique()), "n_treatment_groups": int(sample["group"].nunique()),
        "group_status": "absorbed_by_hospital_fixed_effects" if absorbed else "modeled_as_categorical",
        "effective_covariates": ";".join(covariates),
    }
    return sample, outcome, covariates, details


def validate_visits(frame, score, model, effects, *, check_only):
    rows = []
    for tag in TAGS:
        sample, outcome, covariates, row = visit_model_inputs(frame, score, tag, model)
        row.update(status="ready" if check_only else "pending", reason="")
        try:
            if row["n_hospitals"] < 2 or row["n_mrs_levels"] < 2 or len(sample) < 20:
                raise ValueError("At least 20 complete observations, two mRS levels and two Cxxx hospitals are required")
            stagnant = [key for key in covariates if sample[key].nunique() < 2]
            if stagnant:
                raise ValueError("Nonvarying model covariates: " + ", ".join(stagnant))
            if not check_only:
                fitted = effects.fit_score_effect(sample, outcome, covariates, score, model)
                if fitted["base_dropped"] or fitted["extended_dropped"] or fitted["n_model"] != len(sample):
                    raise ValueError("Unexpected covariate or eligible-case removal from the nested fit")
                beta, se = fitted["beta_per_input_unit"], fitted["se_per_input_unit"]
                limits = [fitted[f"or_per_input_unit_wald_{bound}"] for bound in ("low", "high")]
                if not np.isfinite([beta, se, *limits]).all() or se <= 0 or min(limits) <= 0:
                    raise ValueError("Frozen C3 SD coefficient or Wald interval was not finite and estimable")
                lrt = max(0.0, 2 * (fitted["llf_extended"] - fitted["llf_base"]))
                row.update(fitted, status="ok", beta=beta, se=se, or_higher_mrs=fitted["or_per_input_unit"],
                           or_ci95_low=limits[0], or_ci95_high=limits[1], p_wald=float(2 * norm.sf(abs(beta / se))),
                           lrt_chi2=lrt, p_lrt=float(chi2.sf(lrt, 1)))
        except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
            row.update(status="unavailable", reason=str(exc))
        rows.append(row)
        print(f"GB2 {tag}: {row['status']} (n={len(sample)}, hospitals={row['n_hospitals']}, {row['group_status']})",
              flush=True)
    result = pd.DataFrame(rows)
    if not check_only:
        for field in ("p_wald", "p_lrt"):
            p = result[field] if field in result else pd.Series(np.nan, index=result.index)
            result[f"{field}_holm_3"] = pd.Series(multipletests(p.fillna(1), method="holm")[1]).where(p.notna())
    return result


def execute(args):
    if not 3 <= args.min_roi <= 156:
        raise ValueError("GB2 minimum valid ROI count must lie between 3 and 156")
    paths = input_paths(args)
    formula = load_formula(paths["formula"])
    z, features_qc = load_gb_features(paths, list(formula.index), args.min_roi)
    frame, z, clinical_qc = load_gb_clinical(paths, z, clinical_sheet=args.clinical_sheet,
                                            clinical_id=args.clinical_id_col, hospital_column=args.hospital_col)
    score = frozen_score(z, formula)
    core, model, effects = original_model(args.model_code)
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    results = validate_visits(frame, score, model, effects, check_only=args.check_only)
    audit_cols = ["timepoint", "n_original_analysis_roster", "n_valid_mrs", "n_complete_case", "n_eligible_estimable",
                  "n_excluded_exactly_separated_hospital", "separated_hospital_codes", "n_mrs_levels", "n_hospitals",
                  "n_treatment_groups", "group_status", "effective_covariates", "status", "reason"]
    core.write_csv(out / "gb2_sample_audit.csv", results[audit_cols])
    complete = results.status.eq("ready" if args.check_only else "ok").all()
    if not args.check_only:
        core.write_csv(out / "gb2_pc1_scores.csv", score.rename_axis("id").reset_index())
        core.write_csv(out / "gb2_pc1_mrs_ordinal.csv", results)
    core.write_json(out / "gb2_validation_manifest.json", {
        "status": ("ready" if args.check_only else "complete") if complete else "incomplete",
        "inputs": {label: str(path) for label, path in paths.items()},
        "c3_formula_sha256": sha256(paths["formula"].read_bytes()).hexdigest(),
        "score_unit": "one C3 discovery PC1 SD", "c3_map_order": list(formula.index),
        "pca_fit_cohort": "C3", "nominal_covariates": ADJUSTMENT,
        "hospital_handling": "Cxxx fixed effects; center-constant treatment group absorbed by fixed effects",
        "separation_handling": "A site with all outcomes at either extreme has no finite intercept estimate; its rows are excluded from both nested fits and audited by visit",
        "p_multiplicity": "Holm across three follow-ups separately for Wald and paired nested LRT",
        "features": features_qc, "clinical": clinical_qc,
    })
    return 0 if complete else 2


def main():
    try:
        return execute(parse_args())
    except (ValueError, OSError, KeyError, ImportError, ArithmeticError) as exc:
        print(f"GB2 4S156 fixed-eight validation: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
