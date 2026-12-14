"""Prepare the expanded C3 roster for the existing fixed-nine model loader."""
from __future__ import annotations

from collections import Counter
import csv
from importlib import import_module
from math import isfinite, log1p
from pathlib import Path


_tables = import_module("33_extend_c3_clinical_cst")
OUTCOMES = ("m3_mrs", "m6_mrs", "m12_mrs")
RECURRENCES = ("m3_stroke", "m6_stroke", "y1_stroke")
VISIT_FIELDS = (*OUTCOMES, *RECURRENCES)
SAS_FIELDS = ("d_hypt", "d_diab", "d_lipid")
CLINICAL = ("gender", "age", "a_nihss", "h_mrs", "h_stroke", *SAS_FIELDS, *VISIT_FIELDS)
VOLUME_FIELDS = ("volume", "lesion_volume_ml", "lesion_volume_mm3")
MODEL_FIELDS = (*CLINICAL, "volume", "log_volume")


def column_indices(table, fields, overrides=None):
    fields = tuple(fields)
    mapping = {}
    for target, original in (overrides or {}).items():
        target, original = _tables.clean_name(target), _tables.clean_name(original)
        if target not in fields or target in mapping or not original:
            raise ValueError(f"{table.path}: invalid model field mapping for {target!r}.")
        mapping[target] = original

    indices = {}
    for field in fields:
        name = mapping.get(field, field)
        matches = [i for i, column in enumerate(table.columns) if column == name and i != table.id_index]
        if len(matches) > 1 or (not matches and field in mapping):
            raise ValueError(f"{table.path}: expected one column named {name!r} for {field!r}.")
        if matches:
            indices[field] = matches[0]
    return indices


def read_value(table, patient, column):
    row = table.rows.get(patient)
    if row is None or _tables.is_missing(row[column]):
        return ""
    return row[column].strip()


def numeric_volume(value, divisor):
    if not value:
        return None
    try:
        volume = float(value) / divisor
    except ValueError:
        return None
    return volume if isfinite(volume) and volume >= 0 else None


def model_volume(value_for, fields, *, keep_missing_legacy):
    """Read volume in mL or convert an explicitly labelled mm³ column."""
    for field in fields:
        value, source = value_for(field)
        if not source:
            continue
        divisor = 1000 if field == "lesion_volume_mm3" else 1
        volume = numeric_volume(value, divisor)
        if volume is not None:
            return (value if divisor == 1 else format(volume, ".15g")), source, volume
        if keep_missing_legacy:
            break
    return "", "", None


def prepare_clinical(expanded, legacy_clinical, phenotype, out_path, expected_count=7582, *,
                     expanded_id=None, legacy_id="id", phenotype_id="id", outcome_csv=None,
                     outcome_id=None, outcome_column_map=None, expanded_column_map=None):
    """Write a standardized clinical input and return the new IDs and a counts-only audit.

    Old rows use the prior primary-versus-phenotype *column* priority, including blanks.
    New rows use the expanded input and any explicitly provided supplemental outcomes.
    CST remains a separate input to the model loader.
    """
    expanded = _tables.read_table(Path(expanded), expanded_id)
    legacy = _tables.read_table(Path(legacy_clinical), legacy_id)
    phenotype = _tables.read_table(Path(phenotype), phenotype_id, allow_id_only=True, allow_empty=True)
    if len(expanded.rows) != expected_count:
        raise ValueError(f"{expanded.path}: expected {expected_count} unique IDs, found {len(expanded.rows)}.")
    not_retained = legacy.rows.keys() - expanded.rows.keys()
    if not_retained:
        raise ValueError(f"{expanded.path}: {len(not_retained)} historical clinical IDs are missing.")
    new_ids = expanded.rows.keys() - legacy.rows.keys()
    input_fields = (*CLINICAL, *VOLUME_FIELDS, "log_volume")
    expanded_cols = column_indices(expanded, input_fields, expanded_column_map)
    legacy_sources = {}
    for label, table in (("historical_clinical", legacy), ("historical_phenotype", phenotype)):
        for field, column in column_indices(table, input_fields).items():
            legacy_sources.setdefault(field, (label, table, column))

    if not outcome_csv and (outcome_id or outcome_column_map):
        raise ValueError("An outcome table is required when an outcome ID or column mapping is supplied.")
    outcome = _tables.read_table(Path(outcome_csv), outcome_id) if outcome_csv else None
    outcome_cols = column_indices(outcome, VISIT_FIELDS, outcome_column_map) if outcome else {}
    if outcome and not outcome_cols:
        raise ValueError(f"{outcome.path}: no recognized follow-up mRS or recurrence columns were found.")

    audit_values = {group: {field: Counter() for field in MODEL_FIELDS} for group in ("old", "new")}
    legacy_volume_fields = tuple(field for field in VOLUME_FIELDS if field in legacy_sources)
    output = []
    for patient in expanded.rows:
        is_new = patient in new_ids

        def lookup(field):
            if not is_new and field in legacy_sources:
                label, table, column = legacy_sources[field]
                return read_value(table, patient, column), label
            if field in expanded_cols and (is_new or field not in SAS_FIELDS):
                return read_value(expanded, patient, expanded_cols[field]), "expanded"
            return "", ""

        result = {field: lookup(field) for field in CLINICAL}
        if outcome:
            for field, column in outcome_cols.items():
                supplemental = read_value(outcome, patient, column)
                available, source = result[field]
                can_supplement = (is_new and not available) or (field in RECURRENCES and not source)
                if can_supplement and supplemental:
                    result[field] = (supplemental, "supplemental_outcomes")

        use_legacy_volume = not is_new and bool(legacy_volume_fields)
        volume_fields = legacy_volume_fields if use_legacy_volume else VOLUME_FIELDS
        volume, volume_source, number = model_volume(lookup, volume_fields, keep_missing_legacy=use_legacy_volume)
        result["volume"] = (volume, volume_source)
        log, log_source = lookup("log_volume")
        if use_legacy_volume and "log_volume" not in legacy_sources:
            log, log_source = "", ""
        preserve_log = not is_new and "log_volume" in legacy_sources
        if not log and not preserve_log and number is not None:
            log, log_source = format(log1p(number), ".15g"), "derived_from_volume_ml"
        result["log_volume"] = (log, log_source)

        group = "new" if is_new else "old"
        for field, (value, label) in result.items():
            audit_values[group][field][label if value else "missing"] += 1
        output.append([patient, *(result[field][0] for field in MODEL_FIELDS)])

    target = Path(out_path)
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", *MODEL_FIELDS])
        writer.writerows(output)
    audit = {
        "expanded_path": str(expanded.path.resolve()),
        "historical_clinical_path": str(legacy.path.resolve()),
        "historical_phenotype_path": str(phenotype.path.resolve()),
        "supplemental_outcomes_path": str(outcome.path.resolve()) if outcome else None,
        "n_total": len(output),
        "n_old": len(legacy.rows),
        "n_new": len(new_ids),
        "n_old_matched_phenotype": len(legacy.rows.keys() & phenotype.rows.keys()),
        "historical_column_priority": {field: label for field, (label, _, _) in legacy_sources.items()},
        "expanded_column_map": {field: expanded.header[column] for field, column in expanded_cols.items()},
        "outcome_column_map": {field: outcome.header[column] for field, column in outcome_cols.items()},
        "field_sources_by_cohort": {group: {field: dict(counts) for field, counts in fields.items()}
                                    for group, fields in audit_values.items()},
    }
    return new_ids, audit
