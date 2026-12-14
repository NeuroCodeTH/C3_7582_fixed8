#!/usr/bin/env python3
"""Optional GB2 spatial null using the verified GB2 hospital-fixed-effect models."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

from spatial_fixed8 import HERE, resolve, shared_arguments, source_formula

import numpy as np
import pandas as pd

import gb2_inputs as gb_inputs
import gb2_validate as gb
from spatial_null import (bind_statistics, check_observed_scores, input_digest, load_legacy,
                          read_basis, resolve_legacy, save_trials, verify_geometry)


ROI_COLUMN = re.compile(r"(?:(?:roi|parcel|region|label)[ _-]*)?(\d+)(?:\.0+)?")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    shared_arguments(parser)
    parser.add_argument("--validation-dir", type=Path, required=True, help="Completed gb2_validate.py output.")
    parser.add_argument("--clinical-sheet", default="Sheet1", help="Same sheet used by GB2 validation.")
    parser.add_argument("--clinical-id-col", default="ID", help="Same ID column used by GB2 validation.")
    parser.add_argument("--hospital-col", help="Same explicit Cxxx column used by GB2 validation, if any.")
    parser.add_argument("--projection-map", type=Path, help="Frozen C3 map CSV from the project stage.")
    parser.add_argument("--fdc-roi", type=Path, help="Original GB2 4S156 signed ROI mean matrix.")
    parser.add_argument("--legacy-root", type=Path)
    parser.add_argument("--legacy-15e", type=Path)
    parser.add_argument("--script16", type=Path)
    parser.add_argument("--cv-code-dir", type=Path)
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--jobs", type=int, default=8)
    return parser.parse_args()


def bind_validation(args):
    output = args.validation_dir.expanduser().resolve(strict=True)
    manifest_path = output / "gb2_validation_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if (manifest["status"] != "complete" or manifest["pca_fit_cohort"] != "C3"
            or tuple(manifest["nominal_covariates"]) != gb.ADJUSTMENT):
        raise ValueError("GB2 validation must be complete with the frozen C3 PC1 and hospital adjustment.")
    if sha256(args.formula.read_bytes()).hexdigest() != manifest["c3_formula_sha256"]:
        raise ValueError("The GB2 fit and the optional spatial null do not use the same C3 formula.")
    minimum = manifest["features"]["minimum_valid_rois"]
    if minimum != 125:
        raise ValueError(f"The archived GB2 spatial-null definition requires a minimum of 125 matched ROIs, got {minimum}.")
    inputs = {name: Path(path).expanduser().resolve(strict=True) for name, path in manifest["inputs"].items()
              if name != "formula"}
    source = manifest["clinical"]["hospital_source"]
    hospital = args.hospital_col
    if hospital is None and " cross-checked against " in source:
        hospital = source.split(" cross-checked against ", 1)[0]
    return inputs, minimum, hospital, manifest_path, output / "gb2_pc1_mrs_ordinal.csv", output / "gb2_pc1_scores.csv"


def hospital_design(frame, score, z, model, reference, features):
    prepared = []
    reference = reference.set_index("timepoint", verify_integrity=True)
    if set(reference.index) != set(gb.TAGS) or not reference["status"].eq("ok").all():
        raise ValueError("The GB2 reference has incomplete or unsuccessful visit-specific fits.")
    for tag in gb.TAGS:
        sample, outcome, covariates, info = gb.visit_model_inputs(frame, score, tag, model)
        row = reference.loc[tag]
        for field in ("n_hospitals", "n_excluded_exactly_separated_hospital", "group_status", "effective_covariates"):
            if row[field] != info[field]:
                raise ValueError(f"{tag}: the paired GB2 hospital model does not reproduce reference field {field}.")
        if row["n_model"] != len(sample) or len(sample) < 20:
            raise ValueError(f"{tag}: the hospital-adjusted GB2 sample size does not reproduce the reference.")
        y, x, dropped = model.build_design(sample, outcome, covariates)
        if (dropped or not y.index.equals(sample.index) or x.shape[1] != int(row["n_base_design_columns"])
                or not np.isfinite(x.to_numpy(float)).all()):
            raise ValueError(f"{tag}: the spatial design does not reproduce the fitted GB2 hospital design.")
        prepared.append((tag, y, x, info))
    ids = pd.Index(pd.concat([y for _, y, _, _ in prepared]).index.unique(), name="id")
    design = [(tag, ids.get_indexer(y.index), y.to_numpy(int), x.to_numpy(float)) for tag, y, x, _ in prepared]
    expected = {tag: z.reindex(y.index)[features].to_numpy(float) for tag, y, _, _ in prepared}
    counts = {tag: info for tag, _, _, info in prepared}
    return ids, design, expected, counts


def verified_roi(path, ids, basis, archive, count_path, features, minimum):
    roi = gb_inputs.indexed_patients(path)
    columns = sorted((int(match[1]), col) for col in roi if (match := ROI_COLUMN.fullmatch(col)))
    if [number for number, _ in columns] != list(range(1, 157)):
        raise ValueError(f"{path}: expected exactly one numeric GB2 FDC column per ROI label 1–156.")
    if not ids.isin(roi.index).all():
        raise ValueError(f"GB2 FDC ROI data miss {int((~ids.isin(roi.index)).sum())} fitted validation patients.")
    measures = roi.reindex(ids)[[name for _, name in columns]]
    patient_roi = np.abs(np.column_stack([gb_inputs.numeric(measures[col], col) for col in measures]))
    archive_counts = gb_inputs.indexed_patients(count_path).reindex(ids)
    registered, _ = gb_inputs.extract_features(archive_counts, features, "GB2 ROI-pair archive")
    recomputed = np.isfinite(patient_roi).astype(np.int16) @ np.isfinite(basis).astype(np.int16)
    if not np.array_equal(registered.to_numpy(float), recomputed[:, :-1]):
        raise ValueError(f"{archive}: the signed ROI data and PET templates did not reproduce archived GB2 valid pair counts.")
    if np.min(recomputed[:, :-1]) < minimum:
        raise ValueError(f"Fitted GB2 patients have a map below the archived {minimum}-paired-ROI threshold.")
    return patient_roi, int(recomputed[:, :-1].min()), int(recomputed[:, -1].min())


def verify_scores(path, score):
    recorded = gb_inputs.indexed_patients(path)
    expected = gb_inputs.numeric(recorded["pc1_c3_sd"], "GB2 reference PC1").reindex(score.index)
    if not recorded.index.symmetric_difference(score.index).empty or not np.allclose(
        expected.to_numpy(float), score.to_numpy(float), atol=1e-8, rtol=1e-8, equal_nan=True,
    ):
        raise ValueError("GB2 patient-level scores do not reproduce the completed hospital-fixed-effect validation.")


def run(args):
    if args.permutations < 2 or args.jobs < 1 or args.seed < 0:
        raise ValueError("Require at least two permutations, one worker and a nonnegative seed.")
    args.project_root = args.project_root.expanduser().resolve()
    args.formula = resolve(args.formula, args.formula)
    inputs, minimum, hospital, manifest, effects, scores = bind_validation(args)
    args.templates = resolve(args.templates, inputs["c3_pet"])
    args.atlas = resolve(args.atlas, HERE / "spatial_atlas_4S156.nii.gz")
    args.labels = resolve(args.labels, HERE / "spatial_atlas_labels_4S156.tsv")
    args.column_map = resolve(args.column_map, HERE / "spatial_template_columns_4S156.json")
    args.fdc_roi = resolve(args.fdc_roi, inputs["fisher_z"].parent / "FDC_SIGNED_ROI_mean_4S156.csv")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.model_inputs = manifest
    args.observed_effects = effects

    _, features, weights = source_formula(args.formula)
    score_formula = gb.load_formula(args.formula)
    coef = score_formula[gb.WEIGHT].to_numpy(float)
    intercept = float(score_formula[gb.INTERCEPT].iat[0])
    if list(score_formula.index) != features:
        raise ValueError("GB2 score order differs from the projected C3 basis.")
    paths = resolve_legacy(args)
    engine, geometry = load_legacy(paths)
    core, model, _ = gb.original_model(paths[1].parent)
    verify_geometry(args, geometry)
    basis, columns = read_basis(args, features, weights, engine)
    z, _ = gb_inputs.load_gb_features(inputs, features, minimum)
    clinical, z, _ = gb_inputs.load_gb_clinical(inputs, z, clinical_sheet=args.clinical_sheet,
                                              clinical_id=args.clinical_id_col, hospital_column=hospital)
    score = gb.frozen_score(z, score_formula)
    verify_scores(scores, score)
    reference = pd.read_csv(effects, encoding="utf-8-sig", float_precision="round_trip")
    ids, design, expected, counts = hospital_design(clinical, score, z, model, reference, features)
    roi, min_pet, min_map = verified_roi(args.fdc_roi, ids, basis, inputs["fisher_z"], inputs["roi_counts"], features, minimum)
    null, projection, contexts = bind_statistics(engine, geometry, roi, basis, weights, design)
    raw = projection.score(basis, coef, intercept)
    diagnostic = check_observed_scores(raw, design, expected, coef, intercept)
    observed = np.asarray(engine.tests_for(raw, contexts, 2))[:, :, 0]
    observed_ref = reference.set_index("timepoint").loc[list(gb.TAGS), "lrt_chi2"].to_numpy(float)
    if observed.shape != (len(gb.TAGS), 2) or not np.isfinite(observed).all() or not np.allclose(
        observed[:, 0], observed_ref, atol=5e-4, rtol=2e-5,
    ):
        raise ValueError("16a did not reproduce the observed hospital-adjusted GB2 fixed-PC1 LRTs.")
    diagnostic["pc1_lrt_reference"] = observed_ref
    diagnostic["pc1_lrt_absolute_error"] = np.abs(observed[:, 0] - observed_ref)
    diagnostic["minimum_valid_template_pairs"] = min_pet
    diagnostic["minimum_valid_risk_map_pairs"] = min_map
    print(diagnostic.to_string(index=False), flush=True)
    if args.audit:
        return

    state = input_digest(args, paths, core)
    state.update(cohort="GB2", minimum_archive_valid_pairs=minimum,
                 hospital_fixed_effects=True, clinical_sheet=args.clinical_sheet,
                 clinical_id_col=args.clinical_id_col, hospital_col=hospital)
    extra = [*inputs.values(), effects, scores, Path(__file__), HERE / "gb2_inputs.py", HERE / "gb2_validate.py"]
    state["sha256"].update({str(path.resolve()): core.sha256(path) for path in extra})
    del state["digest"]
    state["digest"] = sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
    save_trials(args, engine, core, paths, state, roi, basis, features, weights, design, coef,
                intercept, null, observed, diagnostic, columns, counts)


def main():
    try:
        run(parse_args())
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"GB2 hospital-adjusted spatial null: {exc}") from exc


if __name__ == "__main__":
    main()
