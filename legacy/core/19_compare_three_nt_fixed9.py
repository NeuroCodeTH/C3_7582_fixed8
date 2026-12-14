#!/usr/bin/env python3
"""Compare FDC-ABS–NT, SDC–NT and lesion–NT PC1 in C3 4S156 follow-up mRS models."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from importlib import import_module
from pathlib import Path

sys.dont_write_bytecode = True
lesion_analysis = import_module("18_lesion_nt_fixed9")
core = lesion_analysis.core
effects = lesion_analysis.effects

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

import c3_fixed9_atlas_inputs as atlas_inputs
from c3_covariate_reports import shared_covariate_report
from three_nt_plot import plot_ordinal_forest

PROJECT = lesion_analysis.PROJECT
TAGS = lesion_analysis.TAGS
FEATURES = list(lesion_analysis.FEATURES)
MODES = ("FDC_ABS", "SDC", "LESION")
SDC_DIR = PROJECT / "C3/C3_SDC_NT/4S156"


def add_baseline_args(parser):
    parser.add_argument("--sdc-mean-csv", type=Path, default=SDC_DIR / "SDC_mean_matrix_4S156.csv")
    parser.add_argument("--baseline", choices=("original", "both-means"), default="original",
                        help="Original: clinical + CST + mean FDC. Both-means also adjusts for mean SDC.")


def add_three_nt_args(parser):
    lesion_analysis.add_c3_input_args(parser)
    parser.add_argument("--sdc-nt-csv", type=Path, default=SDC_DIR / "SDC_NT_FisherZ_4S156.csv")
    add_baseline_args(parser)


def set_three_nt_paths(args):
    args = lesion_analysis.set_c3_visit_paths(args)
    lesion_matrix = args.lesion_dir.expanduser() / lesion_analysis.LESION_Z_MATRIX
    if args.lesion_fisher_z is None and lesion_matrix.is_file():
        args.lesion_fisher_z = lesion_matrix
    return args


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_three_nt_args(parser)
    parser.add_argument("--out-root", type=Path, default=PROJECT / "C3_CV/results_three_nt_fixed9")
    parser.add_argument("--check-only", action="store_true", help="Check the common PCA and regression inputs.")
    parser.add_argument("--covariate-report", action="store_true", help="Write cohort and per-covariate statistics.")
    return set_three_nt_paths(parser.parse_args())


def read_sdc(path):
    path = path.expanduser().resolve()
    table = atlas_inputs._patients(path, allow_unnamed_id=True)
    aliases = dict(zip(FEATURES, lesion_analysis.SHORT_NAMES))
    features = atlas_inputs._features(table, path, aliases)
    audit = dict(path=path, sha256=core.sha256(path), n_rows=len(features),
                 n_complete_nine=int(features.notna().all(axis=1).sum()))
    return features, audit


def add_mean_covariates(reference, args, model, audit):
    covariates = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc"]
    if args.baseline == "both-means":
        mean_path = args.sdc_mean_csv.expanduser().resolve()
        mean_sdc = atlas_inputs.read_mean_sdc(mean_path, "4S156")
        audit["mean_sdc_input"] = dict(path=mean_path, sha256=core.sha256(mean_path),
                                       n_valid=int(mean_sdc.notna().sum()))
        model.known_continuous_covariates.add("mean_sdc")
        covariates.append("mean_sdc")
        reference = {tag: frame.join(mean_sdc, validate="one_to_one") for tag, frame in reference.items()}
    audit["covariates"] = covariates
    return reference, covariates


def load_three_nt_inputs(args, upstream, audit):
    model = upstream["06"]
    reference = core.load_inputs(args, upstream)
    audit["fdc_inputs"] = {tag: frame.attrs["audit"] for tag, frame in reference.items()}
    audit["clinical_inputs"] = {key: getattr(args, key) for key in
                                ("clinical_csv1", "clinical_csv2", "cst_load_csv", "cst_id_col",
                                 "baseline_sas", "sas_id_col")}
    _, fdc = effects._freeze_matrices(reference, FEATURES, "FDC_ABS", TAGS)
    sdc, audit["sdc_nt_input"] = read_sdc(args.sdc_nt_csv)
    lesion, audit["lesion_nt_input"] = lesion_analysis.read_lesion(args, model)
    if audit["sdc_nt_input"]["path"].samefile(audit["lesion_nt_input"]["path"]):
        raise ValueError("SDC–NT and lesion–NT point to the same file. Specify the two patient-level tables.")
    matrices = dict(FDC_ABS=fdc, SDC=sdc, LESION=lesion)
    reference, covariates = add_mean_covariates(reference, args, model, audit)
    return reference, matrices, covariates


def validate_pca_sample(matrices, pca_ids):
    if len(pca_ids) < 2:
        raise ValueError("Fewer than two patients have nine complete features for all three modalities.")
    for mode, matrix in matrices.items():
        variation = matrix.loc[pca_ids].nunique()
        if (variation < 2).any():
            raise ValueError(f"{mode}: constant maps on the common PCA roster: {variation.index[variation < 2].tolist()}.")


def common_sample(reference, matrices, covariates, *, modes=MODES):
    roster = pd.Index(sorted(set().union(*(frame.index for frame in reference.values()))), name="id")
    complete = pd.DataFrame({mode: matrices[mode].reindex(roster).notna().all(axis=1) for mode in modes})
    pca_ids = complete.index[complete.all(axis=1)]
    rows, models = [], {}
    for tag in TAGS:
        frame = reference[tag]
        outcome = f"{tag}_mrs"
        base = frame[[outcome, *covariates]]
        has_base = base.notna().all(axis=1)
        has_three = frame.index.isin(pca_ids)
        models[tag] = base.loc[has_base & has_three].copy()
        counts = {f"n_complete_nine_{mode.lower()}": int(complete.loc[frame.index, mode].sum()) for mode in modes}
        rows.append(dict(timepoint=tag, n_reference=len(frame), **counts,
                         n_complete_three_pca_inputs=int(has_three.sum()),
                         n_complete_mrs_and_covariates=int(has_base.sum()), n_model=len(models[tag]),
                         n_model_mrs_levels=models[tag][outcome].nunique()))
    return pca_ids, models, pd.DataFrame(rows), complete


def fit_three_pcas(matrices, reference, pca_ids, upstream, out, *, modes=MODES):
    scores, summaries = {}, []
    for mode in modes:
        visits = {tag: matrices[mode].reindex(reference[tag].index.intersection(pca_ids, sort=False)) for tag in TAGS}
        selection, summary = effects.freeze_nine({mode: visits}, FEATURES, upstream, out / mode,
                                                 allow_single_mode=True)
        scores.update(selection)
        summaries.append(summary)
    pca_summary = pd.concat(summaries, ignore_index=True)
    if not pca_summary.n_pca.eq(len(pca_ids)).all():
        raise ValueError("The three PCAs did not use the same complete discovery sample.")
    return scores, pca_summary


def fit_models(models, scores, covariates, model, *, modes=MODES):
    rows = []
    for tag in TAGS:
        frame = models[tag]
        for mode in modes:
            score = scores[mode, tag].reindex(frame.index)
            if score.isna().any():
                raise ValueError(f"{tag}/{mode}: PC1 is missing from the common regression sample.")
            result = lesion_analysis.ordinal_row(frame, tag, score, covariates, model)
            rows.append(dict(modality=mode, **result))
        print(f"Completed {tag}: three ordinal regressions, common N={len(frame)}.", flush=True)

    results = pd.DataFrame(rows)
    fitted = results.loc[results.status.eq("ok")]
    for tag, visit in fitted.groupby("timepoint", sort=False):
        same_baseline = np.allclose(visit.aic_base, visit.aic_base.iloc[0], rtol=0, atol=1e-6)
        if not visit.n_model.eq(len(models[tag])).all() or not same_baseline:
            raise ValueError(f"{tag}: model counts or common baseline AIC differ between modalities.")
    for column in ("p_wald", "p_lrt"):
        raw = results.reindex(columns=[column])[column]
        adjusted = multipletests(raw.fillna(1.0).to_numpy(), method="holm")[1]
        results[f"{column}_holm_9_tests"] = pd.Series(adjusted, index=raw.index).where(raw.notna())
    return results


def main():
    args = parse_args()
    out = args.out_root.expanduser().resolve() / f"three_nt_fixed9_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    audit = dict(status="started", baseline=args.baseline, run_mode="check_only" if args.check_only else "fit",
                 modalities=MODES, timepoints=TAGS, retained=FEATURES, excluded=lesion_analysis.EXCLUDED,
                 pca="Three separate fixed-nine PCAs fit to the same pooled complete discovery roster. "
                     "PC1 sign is aligned with an equal-positive nine-map vector. OR unit is one pooled PC1 SD.",
                 regression="Each modality adds its PC1 to the same baseline at a given timepoint. "
                            "All three estimates at each timepoint use the same complete patients.",
                 upstream_commit=core.UPSTREAM_REV)
    try:
        upstream = core.get_upstream()
        model = upstream["06"]
        reference, matrices, covariates = load_three_nt_inputs(args, upstream, audit)
        pca_ids, models, counts, complete = common_sample(reference, matrices, covariates)
        audit["coverage"] = dict(n_unique_reference=len(complete), n_pca_common=len(pca_ids),
                                 n_complete_nine_by_modality=complete.sum().to_dict())
        core.write_csv(out / "sample_counts.csv", counts)
        if args.covariate_report:
            shared_covariate_report(out, "modalities", reference, pca_ids, models, covariates, model)
        print(counts.to_string(index=False), flush=True)
        print(f"Shared PCA input: {len(pca_ids)}/{len(complete)} unique discovery patients.", flush=True)
        validate_pca_sample(matrices, pca_ids)
        if args.check_only:
            poor = counts.loc[(counts.n_model < 20) | (counts.n_model_mrs_levels < 2), "timepoint"]
            if not poor.empty:
                raise ValueError(f"Insufficient paired model input at {', '.join(poor)}.")
            audit["status"] = "checked"
            return 0

        scores, pca_summary = fit_three_pcas(matrices, reference, pca_ids, upstream, out)
        core.write_csv(out / "pca_summary.csv", pca_summary)
        results = fit_models(models, scores, covariates, model)
        core.write_csv(out / "pc1_mrs_ordinal.csv", results)
        columns = ["timepoint", "modality", "n_model", "or_per_input_unit", "or_per_input_unit_wald_low",
                   "or_per_input_unit_wald_high", "p_wald_holm_9_tests", "status", "reason"]
        print(results.reindex(columns=columns).to_string(index=False), flush=True)
        plot_ordinal_forest(results, out, baseline=args.baseline)
        audit["status"] = "complete" if results.status.eq("ok").all() else "model_failure"
        return 0 if audit["status"] == "complete" else 2
    except lesion_analysis.DATA_ERRORS as exc:
        audit.update(status="failed", error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        core.write_json(out / "run_manifest.json", audit)


if __name__ == "__main__":
    raise SystemExit(main())
