"""Read fixed-nine or full 13 C3 SDC–NT Fisher-Z panels, with verified ROI reconstruction."""
from __future__ import annotations

from collections.abc import Mapping
import csv
from hashlib import sha256
from pathlib import Path
import re

import numpy as np
import pandas as pd


ALIASES = {
    "5ht1a_way_hc36_savli": "5HT1A", "5ht1b_p943_hc65_gallezot": "5HT1B",
    "5ht2a_cimbi_hc29_beliveau": "5HT2A", "5ht4_sb20_hc59_beliveau": "5HT4",
    "5ht6_gsk_hc30_radhakrishnan": "5HT6", "5htt_dasb_hc100_beliveau": "5HTT",
    "d1_sch23390_hc13_kaller": "D1", "d2_flb457_hc37_smith": "D2",
    "dat_fpcit_hc174_dukart_spect": "DAT", "gabaa-bz_flumazenil_hc16_norgaard": "GABAA_BZ",
    "mglur5_abp_hc22_rosaneto": "mGluR5", "vacht_feobv_hc18_aghourian_sum": "VAChT",
    "a4b2_flubatine_hc30_hillmer": "A4B2",
}
CANDIDATES = tuple(ALIASES)
FIXED_NINE = (*CANDIDATES[:6], CANDIDATES[-1], *CANDIDATES[9:11])
ID_HEADERS = {"id", "subject_id", "selected_id", "patient_id", "participant_id", "sub_id",
              "subject", "subjectid", "patientid", "code_n"}
ROI_HEADERS = {"roi", "roi_id", "roi_index", "parcel", "parcel_id", "region", "label"}
ROI_PATTERN = re.compile(r"(?:(?:sdc[_ -]*)?(?:roi|parcel|region|label)[_ -]*)?([0-9]+)(?:\.0+)?")
ROIS = tuple(range(1, 157))


def _digest(path):
    checksum = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _read(path):
    path = Path(path).expanduser().resolve(strict=True)
    before = _digest(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        original = [value.strip() for value in next(csv.reader(stream), [])]
    names = [value.casefold() or ("unnamed: 0" if i == 0 else "") for i, value in enumerate(original)]
    if not names or "" in names or len(names) != len(set(names)):
        raise ValueError(f"{path}: missing or duplicate header names.")
    table = pd.read_csv(path, header=0, names=names, dtype=str, encoding="utf-8-sig", low_memory=False)
    if table.empty or not isinstance(table.index, pd.RangeIndex):
        raise ValueError(f"{path}: expected a nonempty CSV with a consistent field count.")
    if _digest(path) != before:
        raise ValueError(f"{path}: source changed while being read.")
    return table, dict(zip(names, original)), {"path": str(path), "sha256": before}


def _key(table, path, recognised, explicit=None, *, allow_unnamed=False):
    candidates = [explicit.strip().casefold()] if explicit else [name for name in table if name in recognised]
    if not candidates and allow_unnamed and table.columns[0] == "unnamed: 0":
        candidates = [table.columns[0]]
    if len(candidates) != 1 or candidates[0] not in table:
        raise ValueError(f"{path}: expected a unique explicitly identified ID field, found {candidates}.")
    return candidates[0]


def _ids(values, path, *, reject_row_numbers=False):
    normal = []
    for value in values:
        match = re.fullmatch(r"([0-9]+)(?:\.0+)?", str(value).strip())
        key = match[1].lstrip("0") if match else ""
        if not key:
            raise ValueError(f"{path}: every subject ID must be a nonzero integer.")
        normal.append(key)
    if len(normal) != len(set(normal)):
        raise ValueError(f"{path}: duplicate normalized subject IDs.")
    if reject_row_numbers and set(normal) == {str(i) for i in range(1, len(normal) + 1)}:
        raise ValueError(f"{path}: the unnamed field appears to contain row numbers; specify the patient ID field.")
    return pd.Index(normal, name="id")


def _tokens(value):
    full = value.casefold()
    stripped = re.sub(r"^(?:sdc[_ -](?:nt[_ -])?)?(?:fisher[_ -]?z[_ -])?", "", full)
    stripped = re.sub(r"(?:[_ -](?:4s156|s156|parcellated|fisher[_ -]?z))+$", "", stripped)
    return {re.sub(r"[^a-z0-9]", "", label) for label in (full, stripped)}


def _column_overrides(items, columns, path):
    mapping = {}
    pairs = items.items() if isinstance(items, Mapping) else (item.split("=", 1) for item in (items or ()))
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError(f"{path}: specify feature aliases as CANONICAL_FEATURE=SOURCE_HEADER.")
        target, source = (part.strip().casefold() for part in pair)
        if target not in ALIASES or target in mapping or source not in columns:
            raise ValueError(f"{path}: invalid or repeated feature mapping {target!r}={source!r}.")
        mapping[target] = source
    return mapping


def _feature_map(table, overrides, path, targets=CANDIDATES):
    mapping = {feature: column for feature, column in _column_overrides(overrides, table.columns, path).items()
               if feature in targets}
    tokens = {name: _tokens(name) for name in table}
    ambiguous = {}
    for feature in targets:
        if feature in mapping:
            continue
        canonical = _tokens(feature)
        choices = [name for name, labels in tokens.items() if labels & canonical]
        if not choices:
            choices = [name for name, labels in tokens.items() if labels & _tokens(ALIASES[feature])]
        if len(choices) == 1:
            mapping[feature] = choices[0]
        elif choices:
            ambiguous[feature] = choices
    if ambiguous or len(mapping.values()) != len(set(mapping.values())):
        raise ValueError(f"{path}: ambiguous feature mappings {ambiguous or mapping}; specify exact source headers.")
    return mapping


def _numeric(table, path):
    try:
        values = table.apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: parcel and Fisher-Z measurements must be numeric or missing.") from error
    if np.isinf(values.to_numpy()).any():
        raise ValueError(f"{path}: infinite measurements are invalid.")
    return values


def _roi_label(value):
    match = ROI_PATTERN.fullmatch(str(value).strip().casefold())
    return int(match[1]) if match else None


def _roi_rows(table, key, path):
    labels = table.pop(key).map(_roi_label)
    if len(labels) != len(ROIS) or set(labels) != set(ROIS):
        raise ValueError(f"{path}: expected one labelled row for each 4S156 ROI 1–156.")
    table.index = labels.astype(int)
    return table.reindex(ROIS)


def _sdc_parcels(path, id_col, layout):
    table, _, audit = _read(path)
    source = audit["path"]
    numbered = [(roi, name) for name in table if (roi := _roi_label(name)) is not None]
    column_rois = [roi for roi, _ in numbered]
    by_patient = len(column_rois) == len(ROIS) and set(column_rois) == set(ROIS)
    if layout == "auto":
        layout = "patients-by-roi" if by_patient else "roi-by-patients"
    if layout == "patients-by-roi":
        if not by_patient:
            raise ValueError(f"{source}: expected one uniquely labelled column for each 4S156 ROI 1–156.")
        key = _key(table, source, ID_HEADERS, id_col, allow_unnamed=True)
        table.index = _ids(table.pop(key), source, reject_row_numbers=(key == "unnamed: 0" and not id_col))
        parcels = table[[name for _, name in sorted(numbered)]].set_axis(ROIS, axis=1)
    elif layout == "roi-by-patients":
        key = _key(table, source, ROI_HEADERS, id_col, allow_unnamed=True)
        parcels = _roi_rows(table, key, source).T
        parcels.index = _ids(parcels.index, source)
    else:
        raise ValueError(f"Unknown SDC ROI layout {layout!r}.")
    audit.update(layout=layout, id_column=key, n_patients=len(parcels))
    return _numeric(parcels, source), audit


def _calculated_z(sdc, pet, min_roi_fraction):
    x = sdc.to_numpy(float)
    patient_coverage = np.isfinite(x).mean(axis=1)
    values = {}
    for feature, parcel_map in pet.items():
        y = parcel_map.to_numpy(float)
        support = np.isfinite(y)
        keep = np.isfinite(x) & support
        count = keep.sum(axis=1)
        n = np.maximum(count, 1)
        a, b = np.where(keep, x, 0.0), np.where(keep, y, 0.0)
        a -= keep * (a.sum(axis=1) / n)[:, None]
        b -= keep * (b.sum(axis=1) / n)[:, None]
        scale = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        varies_x = np.where(keep, x, -np.inf).max(axis=1) > np.where(keep, x, np.inf).min(axis=1)
        varies_y = np.where(keep, y, -np.inf).max(axis=1) > np.where(keep, y, np.inf).min(axis=1)
        valid = ((count >= max(3, int(np.ceil(min_roi_fraction * support.sum()))))
                 & (patient_coverage >= min_roi_fraction) & varies_x & varies_y & (scale > 0))
        r = np.divide((a * b).sum(axis=1), scale, out=np.full(len(x), np.nan), where=valid)
        values[feature] = np.arctanh(np.clip(r, -.999999, .999999))
    return pd.DataFrame(values, index=sdc.index)


def _validate_reference(original, computed, path, min_reference, atol):
    shared_ids = original.index.intersection(computed.index)
    checks = {}
    for feature in original.columns.intersection(computed.columns):
        prior = original.loc[shared_ids, feature]
        current = computed.loc[shared_ids, feature]
        both = prior.notna() & current.notna()
        difference = (prior[both] - current[both]).abs()
        checks[feature] = {"n_shared_values": int(both.sum()),
                           "n_existing_lost": int((prior.notna() & current.isna()).sum()),
                           "max_abs_fisher_z_error": float(difference.max()) if both.any() else None,
                           "n_distinct_reference_values": int(prior[both].nunique())}
    failures = [feature for feature, item in checks.items() if item["n_existing_lost"] or
                (item["max_abs_fisher_z_error"] is not None and item["max_abs_fisher_z_error"] > atol)]
    usable = [feature for feature, item in checks.items() if item["n_shared_values"] >= min_reference
              and item["n_distinct_reference_values"] >= 2]
    if failures or len(usable) < 2:
        raise ValueError(f"{path}: ROI-derived Fisher Z failed the archived-score check. "
                         f"Nonmatching feature(s): {failures}. Eligible reference maps: {usable}. "
                         "Verify the original SDC parcel representation, PET templates and coverage rule.")
    return checks


def load_panel(path, features=CANDIDATES, *, id_col=None, column_map=(), sdc_roi_csv=None, pet_roi_csv=None,
               sdc_roi_id_col=None, pet_roi_col=None, pet_column_map=(), sdc_roi_layout="auto",
               min_reference=10, agreement_atol=1e-6, min_roi_fraction=.95):
    """Return available canonical Fisher Z and an aggregate availability/provenance audit.

    With explicit ROI sources, reproduce the clean-v2 Pearson/Fisher-Z coverage rule
    on the supplied parcel values and verify it against the previously observed scores.
    """
    features = tuple(features)
    if not features or len(set(features)) != len(features) or not set(features) <= set(CANDIDATES):
        raise ValueError("Features must be distinct canonical C3 neurotransmitter names.")
    if bool(sdc_roi_csv) != bool(pet_roi_csv):
        raise ValueError("ROI reconstruction requires both verified 4S156 SDC and PET parcel CSVs.")
    if min_reference < 2 or not 0 < min_roi_fraction <= 1 or not np.isfinite(agreement_atol) or agreement_atol < 0:
        raise ValueError("Invalid ROI coverage threshold or reference check settings.")

    table, original, audit = _read(path)
    source = audit["path"]
    key = _key(table, source, ID_HEADERS, id_col, allow_unnamed=True)
    table.index = _ids(table.pop(key), source, reject_row_numbers=(key == "unnamed: 0" and not id_col))
    mapping = _feature_map(table, column_map, source, CANDIDATES if sdc_roi_csv else features)
    archived = _numeric(table[list(mapping.values())], source).set_axis(list(mapping), axis=1)
    values = archived
    reconstruction = None
    if sdc_roi_csv:
        parcels, sdc_info = _sdc_parcels(sdc_roi_csv, sdc_roi_id_col, sdc_roi_layout)
        pet_table, pet_headers, pet_info = _read(pet_roi_csv)
        pet_key = _key(pet_table, pet_info["path"], ROI_HEADERS, pet_roi_col, allow_unnamed=True)
        pet_table = _roi_rows(pet_table, pet_key, pet_info["path"])
        pet_map = _feature_map(pet_table, pet_column_map, pet_info["path"])
        pet = _numeric(pet_table[list(pet_map.values())], pet_info["path"]).set_axis(list(pet_map), axis=1)
        unusable = pet.columns[(pet.notna().sum() < 3) | (pet.nunique() < 2)].tolist()
        if unusable:
            raise ValueError(f"{pet_info['path']}: insufficient coverage or variation for PET maps {unusable}.")
        derived = _calculated_z(parcels, pet, min_roi_fraction)
        reference = _validate_reference(archived, derived, source, min_reference, agreement_atol)
        values = archived.combine_first(derived)
        measured = archived.reindex(index=values.index, columns=values.columns).notna()
        reconstructed = values.notna() & ~measured
        reconstruction = {
            "sdc_roi": sdc_info, "pet_roi": {**pet_info, "roi_column": pet_key,
                                             "columns": {f: pet_headers[h] for f, h in pet_map.items()}},
            "method": "equal-ROI signed Pearson and Fisher Z; clip r to +/-0.999999; finite values including zero",
            "min_roi_fraction": min_roi_fraction, "min_reference_per_map": min_reference,
            "agreement_atol_fisher_z": agreement_atol, "reference": reference,
            "n_values_filled": {f: int(reconstructed[f].sum()) for f in features if f in reconstructed},
        }

    available = [feature for feature in features if feature in values and values[feature].notna().any()]
    missing = [feature for feature in features if feature not in available]
    result = values.loc[:, available]
    audit.update(id_column=original[key] or key, columns={f: original[h] for f, h in mapping.items()},
                 n_archived_rows=len(archived), n_rows=len(result), requested_features=list(features),
                 missing_schema=[f for f in features if f not in archived], missing_features=missing,
                 available_features=available, n_nonmissing={f: int(result[f].notna().sum()) if f in result else 0
                                                            for f in features},
                 n_complete=int(result.notna().all(axis=1).sum()) if not missing else 0,
                 roi_reconstruction=reconstruction)
    return result, audit
