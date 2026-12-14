#!/usr/bin/env python3
"""Project the frozen C3 eight-map ABS PC1 to 4S156 or validate it with spatial nulls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from spatial_backproject_base import read_formula, run


HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
PET_DIR = Path("C3/FDC_NT_ABS_POS_NEG/4S156")
FEATURES = frozenset({
    "5ht1a_way_hc36_savli", "5ht1b_p943_hc65_gallezot", "5ht2a_cimbi_hc29_beliveau",
    "5ht6_gsk_hc30_radhakrishnan", "5htt_dasb_hc100_beliveau", "a4b2_flubatine_hc30_hillmer",
    "gabaa-bz_flumazenil_hc16_norgaard", "mglur5_abp_hc22_rosaneto",
})


def source_formula(path):
    formula, features, weights = read_formula(path)
    if set(features) != FEATURES or len(features) != len(FEATURES):
        raise ValueError(f"{path}: expected the eight locked C3 receptor maps.")
    for column, expected in (("mode", "abs"), ("formula_scope", "pooled")):
        if column not in formula or not formula[column].astype(str).str.lower().eq(expected).all():
            raise ValueError(f"{path}: expected the pooled ABS formula, {column}={expected}.")
    return formula, features, weights


def resolve(path, default):
    candidate = (path or default).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(candidate)
    return candidate


def run_projection(args):
    if args.audit or not args.output_dir.exists():
        run(args)
        return
    manifest = args.output_dir / "projection_manifest.json"
    outputs = [args.output_dir / f"frozen_risk_map_4S156.{extension}" for extension in ("csv", "nii.gz")]
    if not manifest.is_file() or not all(path.is_file() for path in outputs):
        raise ValueError(f"Incomplete projection output already exists: {args.output_dir}.")
    recorded = json.loads(manifest.read_text(encoding="utf-8"))["inputs"]
    required = ("formula", "templates", "column_map", "atlas", "labels")
    for name in required:
        path = getattr(args, name)
        if recorded[name]["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Projection {name} input changed; select a new output directory.")
    args.audit = True
    requested_reference = args.reference_map
    if requested_reference is not None:
        run(args)
    args.reference_map = outputs[0]
    run(args)
    print(f"Verified existing projection: {args.output_dir}", flush=True)


def shared_arguments(parser):
    parser.add_argument("--formula", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--templates", type=Path, help="Original C3 4S156 PET parcel CSV.")
    parser.add_argument("--atlas", type=Path, help="Original 4S156 MNI152NLin6Asym 1 mm NIfTI.")
    parser.add_argument("--labels", type=Path, help="Original 4S156 atlas label TSV.")
    parser.add_argument("--column-map", type=Path, help="JSON containing the PET template column aliases.")
    parser.add_argument("--out-dir", "--output-dir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--audit", action="store_true", help="Check inputs without creating results.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    projection = stages.add_parser("project", help="Write the frozen 4S156 parcel CSV and NIfTI.")
    shared_arguments(projection)
    projection.add_argument("--reference-map", type=Path, help="Optional same-formula reference CSV to verify.")
    null = stages.add_parser("null", help="Repeat the 16a joint spatial perturbation conditional on the C3 formula.")
    shared_arguments(null)
    null.add_argument("--model-inputs", type=Path, required=True, help="Long model input CSV exported by the C3 PCA stage.")
    null.add_argument("--observed-effects", type=Path, help="Optional C3 PC1 outcome-effects CSV to verify N and LRT.")
    null.add_argument("--projection-map", type=Path, help="Optional frozen_risk_map_4S156.csv from the project stage.")
    null.add_argument("--fdc-roi", type=Path, help="Original C3 4S156 signed ROI mean matrix.")
    null.add_argument("--legacy-root", type=Path, help="Server C3_CV with 15e and 16a.")
    null.add_argument("--legacy-15e", type=Path, help="Explicit original 15e_gb2_14cov.py.")
    null.add_argument("--script16", type=Path, help="Released 16a_fdc_spatial_null_4S156.py used in Analysis17.")
    null.add_argument("--cv-code-dir", type=Path, help="C3 model code directory, with 08 and upstream/.")
    null.add_argument("--seed", type=int, default=20261212)
    null.add_argument("--permutations", type=int, default=9999)
    null.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    try:
        args.project_root = args.project_root.expanduser().resolve()
        args.formula = resolve(args.formula, args.formula)
        args.templates = resolve(args.templates, args.project_root / PET_DIR / "NT_receptor_matrix.csv")
        args.atlas = resolve(args.atlas, HERE / "spatial_atlas_4S156.nii.gz")
        args.labels = resolve(args.labels, HERE / "spatial_atlas_labels_4S156.tsv")
        args.column_map = resolve(args.column_map, HERE / "spatial_template_columns_4S156.json")
        args.output_dir = args.output_dir.expanduser().resolve()
        formula, features, weights = source_formula(args.formula)
        if args.stage == "project":
            args.source_run_metadata = {"mode": "ABS", "scope": "pooled", "panel_size": len(features)}
            run_projection(args)
        else:
            from spatial_null import run_null

            args.fdc_roi = resolve(args.fdc_roi, args.project_root / PET_DIR / "FDC_SIGNED_ROI_mean_4S156.csv")
            run_null(args, formula, features, weights)
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(2, f"Spatial fixed-eight analysis: {exc}\n")


if __name__ == "__main__":
    main()
