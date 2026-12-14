#!/usr/bin/env python3
"""Compare 4S156 FDC-ABS, FDC-POS and FDC-NEG NT PC1 in C3 follow-up mRS models."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from importlib import import_module
from itertools import combinations
from pathlib import Path

sys.dont_write_bytecode = True
shared = import_module("19_compare_three_nt_fixed9")
core, effects = shared.core, shared.effects
c3 = shared.lesion_analysis

import c3_fixed9_atlas_inputs as atlas_inputs
from c3_covariate_reports import shared_covariate_report
from three_nt_plot import plot_ordinal_forest


MODES = ("ABS", "POS", "NEG")
FEATURES = shared.FEATURES
ALIASES = dict(zip(FEATURES, c3.SHORT_NAMES))
ATLAS = "4S156"
INPUT_DIR = c3.PROJECT / "C3/FDC_NT_ABS_POS_NEG" / ATLAS
PLOT_MODES = (
    ("ABS", "FDC-ABS–NT", "#2166a5", "o"),
    ("POS", "FDC-POS–NT", "#af5118", "s"),
    ("NEG", "FDC-NEG–NT", "#00816d", "D"),
)


def add_direction_input_args(parser):
    c3.add_c3_input_args(parser, include_lesion=False)
    parser.add_argument("--fdc-dir", type=Path, default=INPUT_DIR,
                        help="4S156 directory containing patient-level Fisher Z tables.")
    abs_source = parser.add_mutually_exclusive_group()
    abs_source.add_argument("--abs-fisher-z", type=Path, metavar="CSV",
                            help="Explicit wide ABS Fisher Z table, overriding --fdc-dir.")
    abs_source.add_argument("--abs-from-visits", action="store_true",
                            help="Take ABS Fisher Z from the original C3 visit tables instead.")
    for mode in ("pos", "neg"):
        parser.add_argument(f"--{mode}-fisher-z", type=Path, metavar="CSV",
                            help=f"Explicit wide {mode.upper()} Fisher Z table, overriding --fdc-dir.")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    add_direction_input_args(parser)
    shared.add_baseline_args(parser)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs and shared sample sizes.")
    parser.add_argument("--covariate-report", action="store_true", help="Write cohort and per-covariate statistics.")
    parser.add_argument("--out-root", type=Path,
                        default=Path(__file__).resolve().parent / "results_fdc_directions_fixed9")
    return c3.set_c3_visit_paths(parser.parse_args())


def read_directions(args, reference, audit):
    folder = args.fdc_dir.expanduser().resolve()
    matrices, sources, errors = {}, {}, []
    for mode in MODES:
        record = audit[mode] = {}
        try:
            if mode == "ABS" and args.abs_from_visits:
                _, matrix = effects._freeze_matrices(reference, FEATURES, mode, core.TAGS)
                record["source"] = "C3 ABS visit tables"
            else:
                override = getattr(args, f"{mode.lower()}_fisher_z")
                source = (override.expanduser().resolve() if override else
                          atlas_inputs._source(folder, (f"FDC_{mode}_NT_FisherZ_{ATLAS}.csv",)))
                record["path"] = source
                table = atlas_inputs._patients(source, allow_unnamed_id=True)
                matrix = atlas_inputs._features(table, source, ALIASES)
                record["sha256"] = core.sha256(source)
                sources[mode] = source
            matrices[mode] = matrix
            record.update(status="present", n_rows=len(matrix),
                          n_complete_nine=int(matrix.notna().all(axis=1).sum()),
                          n_missing_by_map=matrix.isna().sum().to_dict())
        except c3.DATA_ERRORS as exc:
            record.update(status="input_error", reason=str(exc))
            errors.append(f"{mode}: {exc}")
    for left, right in combinations(sources, 2):
        if sources[left].samefile(sources[right]):
            errors.append(f"{left} and {right} point to the same Fisher Z file: {sources[left]}")
    if errors:
        raise ValueError(" | ".join(errors))
    return matrices


def main():
    args = parse_args()
    out = args.out_root.expanduser().resolve() / f"fdc_directions_fixed9_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)
    print(f"Results: {out}", flush=True)
    audit = dict(status="started", atlas=ATLAS, modalities=MODES, timepoints=core.TAGS, baseline=args.baseline,
                 retained=FEATURES, excluded=c3.EXCLUDED, run_mode="check_only" if args.check_only else "fit",
                 fdc_dir=args.fdc_dir.expanduser().resolve(), direction_inputs={}, upstream_commit=core.UPSTREAM_REV,
                 pca="Separate fixed-nine PCAs on the same pooled complete C3 patients. "
                     "PC1 orientation follows the equal-positive anchor. OR unit is one pooled PC1 SD.",
                 regression="Each mode adds its PC1 to the same visit-specific proportional-odds model and "
                            "uses the same complete patients. Mean FDC comes from the C3 ABS visit tables.")
    try:
        upstream = core.get_upstream()
        reference = core.load_inputs(args, upstream)
        audit["visit_inputs"] = {tag: frame.attrs["audit"] for tag, frame in reference.items()}
        audit["clinical_inputs"] = {key: getattr(args, key) for key in
                                    ("clinical_csv1", "clinical_csv2", "cst_load_csv", "cst_id_col",
                                     "baseline_sas", "sas_id_col")}
        matrices = read_directions(args, reference, audit["direction_inputs"])
        model = upstream["06"]
        reference, covariates = shared.add_mean_covariates(reference, args, model, audit)
        pca_ids, models, counts, complete = shared.common_sample(reference, matrices, covariates, modes=MODES)
        audit.update(n_unique_reference=len(complete), n_pca_common=len(pca_ids),
                     n_complete_nine_by_mode=complete.sum().to_dict())
        core.write_csv(out / "sample_counts.csv", counts)
        if args.covariate_report:
            shared_covariate_report(out, "directions", reference, pca_ids, models, covariates, model)
        print(counts.to_string(index=False), flush=True)
        if len(pca_ids) < 2:
            raise ValueError("Fewer than two C3 patients have all nine maps in all three FDC modes.")
        for mode, matrix in matrices.items():
            variation = matrix.loc[pca_ids].nunique()
            constant = variation.index[variation.lt(2)].tolist()
            if constant:
                raise ValueError(f"{mode}: constant maps on the common PCA roster: {constant}.")
        if args.check_only:
            poor = counts.loc[counts.n_model.lt(20) | counts.n_model_mrs_levels.lt(2), "timepoint"]
            if not poor.empty:
                raise ValueError(f"Insufficient paired model input at {', '.join(poor)}.")
            audit["status"] = "checked"
            return 0

        scores, pca = shared.fit_three_pcas(matrices, reference, pca_ids, upstream, out, modes=MODES)
        core.write_csv(out / "pca_summary.csv", pca)
        results = shared.fit_models(models, scores, covariates, model, modes=MODES)
        core.write_csv(out / "pc1_mrs_ordinal.csv", results)
        columns = ["timepoint", "modality", "n_model", "or_per_input_unit", "or_per_input_unit_wald_low",
                   "or_per_input_unit_wald_high", "p_lrt_holm_9_tests", "delta_aic", "status", "reason"]
        print(results.reindex(columns=columns).to_string(index=False), flush=True)
        plot_ordinal_forest(results, out, baseline=args.baseline, modalities=PLOT_MODES,
                            title="4S156 FDC–NT PC1 by direction and follow-up mRS")
        audit["status"] = "complete" if results.status.eq("ok").all() else "model_failure"
        return 0 if audit["status"] == "complete" else 2
    except c3.DATA_ERRORS as exc:
        audit.update(status="failed", error=str(exc))
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        core.write_json(out / "run_manifest.json", audit)


if __name__ == "__main__":
    raise SystemExit(main())
