#!/usr/bin/env python3
"""Summarize C3 neurotransmitter selection and effect direction from completed CV outputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["timepoint", "feature"]
REPORT_METRICS = ["n_folds", "n_valid_folds", "n_selected", "selection_pct", "median_beta",
                  "n_beta_positive", "n_beta_negative", "n_beta_zero"]


def load_profile(folder):
    settings = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))["settings"]
    screening = pd.read_csv(folder / "fold_screening.csv", dtype={"selected": "boolean"})
    fold_keys = ["timepoint", "repeat", "fold", "feature"]
    expected = pd.MultiIndex.from_product([
        settings["outcomes"], range(1, settings["repeats"] + 1), range(1, settings["folds"] + 1),
        settings["features"],
    ], names=fold_keys)
    actual = pd.MultiIndex.from_frame(screening[fold_keys])
    if not actual.is_unique or set(actual) != set(expected) or screening["selected"].isna().any():
        raise ValueError(f"{folder}: screening rows do not match the CV manifest.")

    valid = screening["p"].between(0, 1) & np.isfinite(screening["beta"])
    if (screening["selected"] & ~valid).any():
        raise ValueError(f"{folder}: selected feature with an invalid P value or coefficient.")
    beta = screening["beta"].where(valid)
    profile = screening.assign(
        valid=valid, valid_beta=beta, positive=beta.gt(0), negative=beta.lt(0), zero=beta.eq(0),
        selected_positive=screening["selected"] & beta.gt(0),
        selected_negative=screening["selected"] & beta.lt(0),
    ).groupby(KEYS, sort=False).agg(
        n_folds=("selected", "size"), n_valid_folds=("valid", "sum"), n_selected=("selected", "sum"),
        median_beta=("valid_beta", "median"), n_beta_positive=("positive", "sum"),
        n_beta_negative=("negative", "sum"), n_beta_zero=("zero", "sum"),
        n_selected_positive=("selected_positive", "sum"), n_selected_negative=("selected_negative", "sum"),
    ).reset_index()
    profile["selection_pct"] = 100 * profile["n_selected"] / profile["n_folds"]
    dominant = profile[["n_beta_positive", "n_beta_negative"]].max(axis=1)
    profile["direction_agreement_pct"] = 100 * dominant / profile["n_valid_folds"].replace(0, np.nan)
    profile["timepoint"] = pd.Categorical(profile["timepoint"], categories=settings["outcomes"], ordered=True)
    return profile.sort_values(["timepoint", "selection_pct", "feature"], ascending=[True, False, True]), settings


def compare_profiles(new, new_settings, old, old_settings):
    comparable_fields = ("outcomes", "covariates", "features")
    if any(new_settings[name] != old_settings[name] for name in comparable_fields):
        raise ValueError("The reference run has a different outcome, covariate or candidate-feature specification.")
    change = old[[*KEYS, *REPORT_METRICS]].merge(new[[*KEYS, *REPORT_METRICS]], on=KEYS, validate="one_to_one",
                                                suffixes=("_old", "_new"))
    change["change_selection_pp"] = change["selection_pct_new"] - change["selection_pct_old"]
    change["change_median_beta"] = change["median_beta_new"] - change["median_beta_old"]
    old_folds = old_settings.get("assignment_fingerprint")
    new_folds = new_settings.get("assignment_fingerprint")
    matching_folds = old_folds == new_folds if old_folds and new_folds else None
    print(f"Identical patient fold assignments: {matching_folds}")
    return change.assign(abs_change=change["change_selection_pp"].abs()).sort_values(
        ["timepoint", "abs_change", "feature"], ascending=[True, False, True],
    ).drop(columns="abs_change")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Completed CV output directory.")
    parser.add_argument("--reference-dir", type=Path, help="Optional old CST CV output directory.")
    parser.add_argument("--out-dir", type=Path, help="Report directory. Default: nt_review/ within the current run.")
    args = parser.parse_args()
    try:
        current, settings = load_profile(args.run_dir)
        out = args.out_dir or args.run_dir / "nt_review"
        out.mkdir(parents=True, exist_ok=True)
        current.to_csv(out / "nt_cv_profile.csv", index=False, encoding="utf-8-sig")
        overview = current.pivot(index="feature", columns="timepoint", values=["selection_pct", "median_beta"])
        overview.columns = [f"{measure}_{tag}" for measure, tag in overview.columns]
        overview.to_csv(out / "nt_timepoint_overview.csv", encoding="utf-8-sig")
        print(overview.round(4).to_string())

        gain = pd.read_csv(args.run_dir / "gain_by_timepoint.csv")
        print(gain[["timepoint", "n_fallback_folds", "n_failed_folds", "min_repeat_coverage",
                    "delta_logloss"]].to_string(index=False))
        if args.reference_dir:
            old, old_settings = load_profile(args.reference_dir)
            comparison = compare_profiles(current, settings, old, old_settings)
            comparison.to_csv(out / "nt_cv_old_vs_new.csv", index=False, encoding="utf-8-sig")
        print(f"Reports: {out.resolve()}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Review C3 neurotransmitter selection: {exc}\n")


if __name__ == "__main__":
    main()
