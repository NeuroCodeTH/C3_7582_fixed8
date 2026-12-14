"""Reports for fixed-panel FDC–NT and SDC–NT paired ordinal prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TAGS = ("m3", "m6", "m12")
KEYS = ["timepoint", "repeat", "fold"]
CONTRASTS = {
    "gain_add_FDC_to_SDC": ("SDC", "JOINT"),
    "gain_add_SDC_to_FDC": ("FDC", "JOINT"),
}
PRIMARY = next(iter(CONTRASTS))
AGGREGATE_REPORTS = ("incremental_prediction.csv", "incremental_by_repeat.csv", "joint_fold_associations.csv",
                     "oof_score_correlations.csv", "sample_counts.csv")


def _bootstrap_gain(gains, n_boot, rng):
    if n_boot == 0 or len(gains) < 2:
        return np.nan, np.nan
    simulated = np.empty(n_boot)
    for start in range(0, n_boot, 32):
        size = min(32, n_boot - start)
        samples = rng.integers(0, len(gains), size=(size, len(gains)))
        simulated[start:start + size] = gains[samples].mean(axis=1)
    return np.quantile(simulated, [0.025, 0.975])


def _interpret(complete, low, high):
    if not complete:
        return "incomplete_pair"
    if not np.isfinite([low, high]).all():
        return "point_estimate_only"
    if low > 0:
        return "gain_interval_above_zero"
    if high < 0:
        return "gain_interval_below_zero"
    return "gain_interval_includes_zero"


def _check_design(oof, diagnostics, counts):
    """Require the complete set of planned patient and fold records, including failed predictions."""
    if (oof.id.isna().any() or oof.duplicated(["timepoint", "id", "repeat"]).any()
            or set(oof.timepoint) != set(TAGS)):
        raise ValueError("Expected one OOF record per patient, visit, and repeat across three visits.")
    if diagnostics.duplicated([*KEYS, "model"]).any():
        raise ValueError("Duplicate model records in the fold diagnostics.")
    repeats = sorted(oof["repeat"].unique())
    if repeats != list(range(1, len(repeats) + 1)):
        raise ValueError("The OOF repeats are missing or out of sequence.")
    for timepoint, visit in oof.groupby("timepoint", sort=False):
        if not visit.groupby("id").size().eq(len(repeats)).all():
            raise ValueError(f"{timepoint}: some planned patients lack one or more OOF records.")
        if "n_paired_model" in counts and visit.id.nunique() != int(counts.at[timepoint, "n_paired_model"]):
            raise ValueError(f"{timepoint}: OOF patient count disagrees with the prespecified paired cohort.")
    model_names = {model for pair in CONTRASTS.values() for model in pair}
    expected = pd.MultiIndex.from_product([TAGS, repeats, range(1, 6), sorted(model_names)], names=[*KEYS, "model"])
    actual = pd.MultiIndex.from_frame(diagnostics.loc[diagnostics.model.isin(model_names), [*KEYS, "model"]])
    if len(expected.difference(actual)) or len(actual.difference(expected)):
        raise ValueError("The stage diagnostics must cover all five folds in every visit and repeat for each model.")


def _paired_predictions(oof, diagnostics, engine_summary, n_boot, seed):
    by_repeat, by_visit = [], []
    rng = np.random.default_rng(seed)
    for tag in TAGS:
        visit = oof.loc[oof.timepoint.eq(tag)]
        n_patients, n_repeats = visit.id.nunique(), visit["repeat"].nunique()
        for contrast, (reference, augmented) in CONTRASTS.items():
            before, after = f"loss_{reference}", f"loss_{augmented}"
            finite = np.isfinite(visit[[before, after]].to_numpy(float)).all(axis=1)
            issue = diagnostics.loc[diagnostics.timepoint.eq(tag) & diagnostics.model.isin([reference, augmented])]
            bad_folds = issue.loc[issue.status.ne("ok"), ["repeat", "fold"]].drop_duplicates()
            paired = visit.loc[finite]
            pair_count = paired.groupby("id").size()
            repeat_rows = []
            for repeat, group in visit.groupby("repeat", sort=True):
                paired_repeat = paired.loc[paired["repeat"].eq(repeat)]
                missing_folds = int(bad_folds["repeat"].eq(repeat).sum())
                complete = len(group) == len(paired_repeat) and missing_folds == 0
                means = paired_repeat[[before, after]].mean() if complete else pd.Series(dtype=float)
                repeat_rows.append(dict(timepoint=tag, contrast=contrast, reference_model=reference,
                                        augmented_model=augmented, primary=contrast == PRIMARY, repeat=repeat,
                                        n_planned=len(group), n_paired=len(paired_repeat),
                                        coverage=len(paired_repeat) / len(group), n_non_ok_folds=missing_folds,
                                        complete=complete, reference_logloss=means.get(before, np.nan),
                                        augmented_logloss=means.get(after, np.nan),
                                        gain_logloss=means.get(before, np.nan) - means.get(after, np.nan)))
            by_repeat.extend(repeat_rows)
            complete = all(row["complete"] for row in repeat_rows)
            visit_row = dict(timepoint=tag, contrast=contrast, reference_model=reference, augmented_model=augmented,
                             primary=contrast == PRIMARY, complete=complete, n_model_patients=n_patients,
                             n_paired_patients_all_repeats=int(pair_count.eq(n_repeats).sum()),
                             n_repeats=n_repeats, n_complete_repeats=sum(row["complete"] for row in repeat_rows),
                             n_planned_oof=len(visit), n_paired_oof=len(paired),
                             paired_oof_coverage=len(paired) / len(visit),
                             min_repeat_coverage=min(row["coverage"] for row in repeat_rows),
                             n_non_ok_folds=len(bad_folds), n_bootstrap=n_boot,
                             reference_logloss=np.nan, augmented_logloss=np.nan, gain_logloss=np.nan,
                             gain_ci95_low=np.nan, gain_ci95_high=np.nan)
            if complete:
                patient_losses = paired.groupby("id", sort=True)[[before, after]].mean()
                gains = (patient_losses[before] - patient_losses[after]).to_numpy()
                visit_row.update(reference_logloss=patient_losses[before].mean(),
                                 augmented_logloss=patient_losses[after].mean(), gain_logloss=float(gains.mean()))
                archived = engine_summary.loc[tag]
                if np.isclose(archived[contrast], gains.mean(), atol=1e-14, rtol=1e-10):
                    bounds = (archived[contrast + "_ci_low"], archived[contrast + "_ci_high"])
                else:
                    bounds = _bootstrap_gain(gains, n_boot, rng)
                visit_row.update(gain_ci95_low=bounds[0], gain_ci95_high=bounds[1])
            visit_row["interpretation"] = _interpret(complete, visit_row["gain_ci95_low"], visit_row["gain_ci95_high"])
            by_visit.append(visit_row)
    return pd.DataFrame(by_repeat), pd.DataFrame(by_visit)


def _score_correlations(oof, associations):
    """Report held-out correlations within oriented folds to avoid pooling incompatible score scales."""
    joint = associations.loc[associations.model.eq("JOINT")]
    orientations = joint.groupby(KEYS)["orientation_defined"].agg(["sum", "size"])
    oriented_groups = orientations.index[(orientations["sum"] == 2) & (orientations["size"] == 2)]
    rows = []
    for key, held in oof.groupby(KEYS, sort=True):
        usable = held.loc[np.isfinite(held[["loss_SDC", "loss_JOINT"]]).all(axis=1), ["pc1_fdc", "pc1_sdc"]]
        usable = usable.loc[np.isfinite(usable).all(axis=1)]
        orientation_defined = key in oriented_groups
        pearson, spearman = np.nan, np.nan
        if orientation_defined and len(usable) >= 3 and usable.nunique().gt(1).all():
            pearson = usable.pc1_fdc.corr(usable.pc1_sdc, method="pearson")
            spearman = usable.pc1_fdc.corr(usable.pc1_sdc, method="spearman")
        rows.append(dict(zip(KEYS, key), n_scored=len(usable), orientation_defined=orientation_defined,
                         pearson_r=pearson, spearman_rho=spearman))
    folds = pd.DataFrame(rows)
    summaries = []
    for tag in TAGS:
        group = folds.loc[folds.timepoint.eq(tag)]
        for correlation in ("pearson_r", "spearman_rho"):
            values = group[correlation].dropna()
            lo, median, hi = values.quantile([0.025, 0.5, 0.975]).to_numpy()
            summaries.append(dict(timepoint=tag, method=correlation, n_folds=len(group), n_estimable=len(values),
                                  fold_p025=lo, fold_median=median, fold_p975=hi))
    return folds, pd.DataFrame(summaries)


def _write_panel_table(engine, out, name, panel, table):
    path = out / name
    engine.CORE.write_csv(path, table.assign(panel=panel).set_index("panel").reset_index())
    return path


def write_panel_report(engine, panel, oof, diagnostics, associations, counts, out, *, n_boot=2000, seed=20261209):
    """Save pair-specific OOF prediction and descriptive score summaries for one fixed panel."""
    if n_boot < 0 or seed < 0:
        raise ValueError("The bootstrap count and seed must be nonnegative.")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    counts_by_visit = counts.set_index("timepoint", verify_integrity=True)
    if set(counts_by_visit.index) != set(TAGS):
        raise ValueError("Sample counts must contain exactly the three modeled visits.")
    _check_design(oof, diagnostics, counts_by_visit)
    base_repeat, base_visit = engine.summarize(oof, diagnostics, n_boot, seed)
    by_repeat, by_visit = _paired_predictions(oof, diagnostics, base_visit.set_index("timepoint"), n_boot, seed)
    count_columns = ["timepoint", *(name for name in counts.columns if name not in by_visit.columns)]
    by_visit = by_visit.merge(counts[count_columns], on="timepoint", how="left", validate="many_to_one")
    association_summary = engine.summarize_associations(associations)
    correlation_folds, correlations = _score_correlations(oof, associations)
    tables = {
        "incremental_prediction.csv": by_visit, "incremental_by_repeat.csv": by_repeat,
        "joint_fold_associations.csv": association_summary.loc[association_summary.model.eq("JOINT")],
        "oof_score_correlations.csv": correlations, "oof_score_correlations_by_fold.csv": correlation_folds,
        "metrics_by_timepoint.csv": base_visit, "metrics_by_repeat.csv": base_repeat,
        "mrs_associations_by_timepoint.csv": association_summary, "sample_counts.csv": counts,
    }
    paths = {name: str(_write_panel_table(engine, out, name, panel, table)) for name, table in tables.items()}
    primary = by_visit.loc[by_visit.primary]
    reciprocal = by_visit.loc[~by_visit.primary]
    return {"primary_complete": bool(primary.complete.all()), "reciprocal_complete": bool(reciprocal.complete.all()),
            "paths": paths}


def combine_panel_reports(panel_dirs, out):
    """Stack completed fixed-panel reports while retaining their separate sample counts."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    for name in AGGREGATE_REPORTS:
        tables = [pd.read_csv(Path(folder) / name) for folder in panel_dirs.values()]
        if not tables:
            continue
        path = out / name
        pd.concat(tables, ignore_index=True, sort=False).to_csv(path, index=False)
        outputs[name] = str(path)
    return outputs
