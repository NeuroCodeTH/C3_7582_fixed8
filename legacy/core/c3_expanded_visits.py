"""Prepare C3 follow-up FD–NT tables for the expanded clinical roster."""
from __future__ import annotations

import csv
from importlib import import_module
from math import isclose, isfinite, nan
from pathlib import Path
import re
from statistics import mean


_tables = import_module("33_extend_c3_clinical_cst")
_screening = import_module("upstream.04_run_univariate_ordinal_regression")
FEATURES = tuple(name.lower() for name in _screening.feature_cols)
MEAN_FDC = "mean_fdc"
VISIT_OUTPUT_FIELDS = (*FEATURES, MEAN_FDC)
STROKE_FIELDS = {"m3": "m3_stroke", "m6": "m6_stroke", "m12": "y1_stroke"}
ARCHIVE_VISIT_DIR = Path(
    "/data01/home/tanghui/hansen_receptors/code/4S156_3death/"
    "FDNT_absFDC_Hansen_correlation_results/fdnt_pipeline_runs/20260729_130231/tableone_outputs/s156"
)


def visit_filename(tag):
    return f"FDNT_absFDC_FisherZ_4S156_s156_{tag}.csv"


ARCHIVE_VISITS = {tag: ARCHIVE_VISIT_DIR / visit_filename(tag) for tag in STROKE_FIELDS}


def field_indices(table, fields, *, required=True):
    indices = []
    for field in fields:
        matches = [i for i, column in enumerate(table.columns) if column == field]
        if len(matches) > 1 or (required and not matches):
            raise ValueError(f"{table.path}: expected one {field!r} column.")
        indices.append(matches[0] if matches else None)
    return indices


def number(text):
    try:
        value = float(text)
    except ValueError:
        return nan
    return value if isfinite(value) else nan


def fields_for(table, fields):
    indices = field_indices(table, fields)
    return {patient: tuple(row[i].strip() for i in indices) for patient, row in table.rows.items()}


def read_mean_fdc(path):
    table = _tables.read_table(Path(path), None)
    if MEAN_FDC in table.columns:
        direct = fields_for(table, (MEAN_FDC,))
        return {patient: values[0] for patient, values in direct.items()}, "patient_mean_fdc"

    parcels = {}
    for i, name in enumerate(table.columns):
        match = re.fullmatch(r"(?:roi[_ -]*)?(\d+)", name)
        if match:
            roi = int(match[1])
            if roi in parcels:
                raise ValueError(f"{path}: duplicate ROI {roi} in the ABS FDC matrix.")
            parcels[roi] = i
    if set(parcels) != set(range(1, 157)):
        raise ValueError(f"{path}: expected mean_fdc or the 156 labelled 4S156 ABS ROI columns.")

    means = {}
    for patient, row in table.rows.items():
        finite = [value for index in parcels.values() if isfinite(value := number(row[index]))]
        if any(value < 0 for value in finite):
            raise ValueError(f"{path}: negative values in the ABS FDC matrix.")
        means[patient] = str(mean(finite)) if finite else ""
    return means, "equal_weight_finite_abs_roi_means"


def compare_source(archive, supplemental, archive_indices):
    """Check shared finite values before using a separate archive to append rows."""
    n_compared, n_different = 0, 0
    for patient in archive.keys() & supplemental.keys():
        old = (number(archive[patient][i]) for i in archive_indices)
        new = map(number, supplemental[patient])
        shared = [(a, b) for a, b in zip(old, new) if isfinite(a) and isfinite(b)]
        n_compared += bool(shared)
        n_different += any(not isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in shared)
    return {"n_shared_with_finite_values": n_compared, "n_shared_with_disagreement": n_different}


def prepare_visits(clinical_path, new_ids, visit_paths, out_dir, *, full_z=None, mean_fdc=None):
    """Preserve historical follow-up eligibility and append supported new rows by ID."""
    clinical = _tables.read_table(Path(clinical_path), "id")
    new_ids = set(new_ids)
    if new_ids - clinical.rows.keys():
        raise ValueError("The new-patient set includes IDs absent from the expanded clinical table.")
    if set(visit_paths) != set(STROKE_FIELDS):
        raise ValueError("Supply one FD–NT visit file each for m3, m6, and m12.")
    if bool(full_z) != bool(mean_fdc):
        raise ValueError("Supply both a full ABS Fisher Z file and a full mean FDC file to append visits.")

    full_features, full_means, mean_method = {}, {}, None
    if full_z:
        full_features = fields_for(_tables.read_table(Path(full_z), None), FEATURES)
        means, mean_method = read_mean_fdc(mean_fdc)
        full_means = {patient: (value,) for patient, value in means.items()}

    audit = {
        "full_abs_z_path": str(Path(full_z).resolve()) if full_z else None,
        "full_mean_fdc_path": str(Path(mean_fdc).resolve()) if mean_fdc else None,
        "full_mean_fdc_method": mean_method,
        "n_full_abs_z": len(full_features),
        "n_full_abs_z_new": len(full_features.keys() & new_ids),
        "n_full_mean_fdc": len(full_means),
        "n_full_mean_fdc_new": len(full_means.keys() & new_ids),
        "visits": {},
    }
    visit_rows = {}
    for tag, stroke_name in STROKE_FIELDS.items():
        path = Path(visit_paths[tag])
        archive = fields_for(_tables.read_table(path, None), VISIT_OUTPUT_FIELDS)
        mrs_index = field_indices(clinical, (f"{tag}_mrs",))[0]
        stroke_index = field_indices(clinical, (stroke_name,), required=False)[0]
        valid_new = {patient for patient in new_ids if number(clinical.rows[patient][mrs_index]) in range(7)}
        missing_valid = valid_new - archive.keys()
        recurrence = {
            patient: number(clinical.rows[patient][stroke_index]) if stroke_index is not None else nan
            for patient in missing_valid
        }
        eligible = {patient for patient in missing_valid if recurrence[patient] != 2}

        absent_z = sum(patient not in full_features for patient in eligible) if full_z else None
        incomplete_z = sum(
            patient in full_features and not all(isfinite(number(item)) for item in full_features[patient])
            for patient in eligible
        ) if full_z else None
        missing_mean = sum(
            patient not in full_means or not isfinite(number(full_means[patient][0]))
            for patient in eligible
        ) if full_z else None
        additions = {
            patient: (*full_features[patient], *full_means[patient])
            for patient in clinical.rows if patient in eligible and patient in full_features and patient in full_means
            and all(isfinite(number(item)) for item in (*full_features[patient], *full_means[patient]))
        }
        compatible = {}
        if full_z:
            compatible = {
                "abs_z_compatibility": compare_source(archive, full_features, range(len(FEATURES))),
                "mean_fdc_compatibility": compare_source(archive, full_means, (len(FEATURES),)),
            }
            if additions and any(check["n_shared_with_disagreement"] or not check["n_shared_with_finite_values"]
                                 for check in compatible.values()):
                raise ValueError(f"{tag}: full-cohort feature inputs could not be verified against the visit file.")

        inside_clinical = {patient: values for patient, values in archive.items() if patient in clinical.rows}
        visit_rows[tag] = {**inside_clinical, **additions}
        audit["visits"][tag] = {
            "source_path": str(path.resolve()),
            "n_visit_source": len(archive),
            "n_source_outside_clinical": len(archive) - len(inside_clinical),
            "n_new_in_visit": len(new_ids & archive.keys()),
            "n_new_valid_mrs": len(valid_new),
            "n_new_valid_mrs_in_visit": len(valid_new & archive.keys()),
            "n_new_missing_in_visit_with_valid_mrs": len(missing_valid),
            "n_missing_new_with_recurrent_stroke_excluded": len(missing_valid - eligible),
            "n_missing_new_with_recurrence_unknown": sum(not isfinite(value) for value in recurrence.values()),
            "n_eligible_new_missing_abs_z_id": absent_z,
            "n_eligible_new_incomplete_abs_z": incomplete_z,
            "n_eligible_new_missing_mean_fdc": missing_mean,
            "n_new_appended": len(additions),
            "n_eligible_new_still_missing": len(eligible) - len(additions),
            "n_output": len(visit_rows[tag]),
            **compatible,
        }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {tag: out_dir / visit_filename(tag) for tag in visit_rows}
    if any(path.exists() for path in output_paths.values()):
        raise FileExistsError("A standardized C3 visit output already exists in the selected directory.")
    for tag, path in output_paths.items():
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", *VISIT_OUTPUT_FIELDS))
            writer.writerows((patient, *values) for patient, values in visit_rows[tag].items())
    return output_paths, audit
