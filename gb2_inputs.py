"""Read the GB2 4S156 ABS feature and clinical inputs used for frozen-score validation."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd

TAGS = ("m3", "m6", "m12")
C3_COVARIATES = (
    "gender", "age", "a_nihss", "h_mrs", "h_stroke", "log_volume", "d_hypt", "d_diab",
    "d_lipid", "cst_load(%)", "mean_fdc", "mean_sdc",
)
CLINICAL_FIELDS = {
    "gender": "gender", "age": "age", "a_nihss": "a_nihss_1", "h_mrs": "h_mrs",
    "h_stroke": "h_stroke01", "d_hypt": "h_hypt01", "d_diab": "h_diab01",
    "d_lipid": "h_lipid01", "cst_load(%)": "cst_load(%)", "group": "group",
    **{f"{tag}_mrs": f"{tag}_mrs" for tag in TAGS},
}
ID_HEADERS = ("id", "subject_id", "selected_id", "patient_id", "participant_id", "code_n", "subject")
CENTER_HEADERS = ("脱敏中心编码", "脱敏医院编码", "hospital_code", "center_code", "hospital_id", "center_id")
PET_ALIASES = {"gabaa-bz": "gabaa_bz"}
ROI_HEADERS = ("roi", "roi_id", "roi_index", "parcel", "parcel_id", "label")


def read_table(path, *, sheet=None):
    path = Path(path)
    if path.suffix.casefold() in (".xlsx", ".xls"):
        frame = pd.read_excel(path, sheet_name=0 if sheet is None else sheet, dtype=str)
        cols = [str(value).strip().casefold() for value in frame.columns]
    else:
        for encoding in ("utf-8-sig", "gb18030"):
            try:
                delim = "\t" if path.suffix.casefold() == ".tsv" else ","
                with path.open(encoding=encoding, newline="") as stream:
                    cols = [value.strip().casefold() for value in next(csv.reader(stream, delimiter=delim), [])]
                frame = pd.read_csv(path, encoding=encoding, sep=delim, dtype=str, keep_default_na=True)
                break
            except UnicodeDecodeError:
                if encoding == "gb18030":
                    raise
    if not cols or len(cols) != len(set(cols)):
        raise ValueError(f"Missing or duplicate case-insensitive headers in {path}")
    frame.columns = cols
    return frame


def indexed_patients(path, *, sheet=None, id_column=None):
    frame = read_table(path, sheet=sheet)
    candidates = [id_column.strip().casefold()] if id_column else [c for c in ID_HEADERS if c in frame]
    if len(candidates) != 1 or candidates[0] not in frame:
        raise ValueError(f"Specify a unique patient ID column for {path}: candidates {candidates}.")
    ids = frame.pop(candidates[0]).astype("string").str.strip().str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
        raise ValueError(f"Missing or duplicate patient IDs in {path}")
    frame.index = pd.Index(ids, name="id")
    return frame


def numeric(series, field):
    source = series.astype("string").str.strip().replace("", pd.NA)
    values = pd.to_numeric(source, errors="coerce").astype(float)
    invalid = source.notna() & ~np.isfinite(values)
    if invalid.any():
        raise ValueError(f"{field}: {int(invalid.sum())} nonnumeric or infinite values")
    return values


def hospital_code(index, explicit=None):
    # All 12,621 IDs in the historical GB2 clinical export begin with the recorded center code
    # and then a patient-letter suffix. Numeric-only IDs need the explicit center field.
    names = pd.Series(index, index=index, dtype="string").str.strip().str.upper()
    prefix = names.str.extract(r"^(C[0-9]{3})(?=[A-Z_\-]|$)", expand=False)
    if explicit is None:
        result = prefix
    else:
        centers = explicit.astype("string").str.strip().str.upper().replace("", pd.NA)
        invalid = centers.notna() & ~centers.str.fullmatch(r"C[0-9]{3}", na=False)
        mismatch = centers.notna() & prefix.notna() & centers.ne(prefix).fillna(False)
        if invalid.any() or mismatch.any():
            raise ValueError(f"Invalid explicit Cxxx codes: {int(invalid.sum())}; conflicts with patient-name prefix: {int(mismatch.sum())}")
        result = centers.combine_first(prefix)
    if result.isna().any():
        raise ValueError(f"No Cxxx hospital code for {int(result.isna().sum())} included GB2 patients")
    return result.rename("hospital")


def _name_token(value):
    return re.sub(r"[^a-z0-9]", "", value)


def map_columns(frame, features, label):
    header = {}
    for name in frame:
        stripped = re.sub(r"^(?:(?:fdc[_ -])?abs[_ -](?:nt[_ -])?)?(?:fisher[_ -]?z|n?valid[_ -]?roi|n[_ -]?roi)?[_ -]*", "", name)
        stripped = re.sub(r"[_ -](?:4s156|s156)$", "", stripped)
        header[name] = {_name_token(name), _name_token(stripped)}
    selected = {}
    for feature in features:
        short = feature.split("_", 1)[0]
        keys = {_name_token(feature), _name_token(PET_ALIASES.get(short, short))}
        matches = [name for name, tokens in header.items() if tokens & keys]
        if len(matches) != 1:
            raise ValueError(f"{label}: {feature} expected one feature column and found {matches}")
        selected[feature] = matches[0]
    if len(set(selected.values())) != len(features):
        raise ValueError(f"{label}: a column maps to multiple C3 features")
    return selected


def extract_features(frame, features, label):
    selected = map_columns(frame, features, label)
    return pd.DataFrame({key: numeric(frame[col], f"{label}: {col}") for key, col in selected.items()}), selected


def load_pet(path, features):
    table = read_table(path)
    columns = [name for name in ROI_HEADERS if name in table]
    if len(columns) != 1:
        raise ValueError(f"{path}: expected one ROI label column")
    labels = table.pop(columns[0]).str.strip().str.replace(r"^roi[ _-]?", "", case=False, regex=True)
    ids = pd.to_numeric(labels, errors="raise")
    if not ids.is_unique or set(ids) != set(range(1, 157)):
        raise ValueError(f"{path}: expected ROI labels 1–156 exactly once")
    table.index = ids.astype(int)
    return extract_features(table.sort_index(), features, str(path))


def load_gb_features(paths, features, min_roi):
    c3_pet, _ = load_pet(paths["c3_pet"], features)
    gb_pet, pet_columns = load_pet(paths["gb_pet"], features)
    for feature in features:
        values = c3_pet[feature].to_numpy()
        finite = np.isfinite(values)
        if finite.sum() < 3 or np.ptp(values[finite]) <= 0:
            raise ValueError(f"Invalid C3 4S156 PET template for {feature}")
        if not np.allclose(values, gb_pet[feature].to_numpy(), equal_nan=True, rtol=1e-5, atol=1e-8):
            raise ValueError(f"C3/GB2 4S156 PET ROI values differ for {feature}")

    z, cols = extract_features(indexed_patients(paths["fisher_z"]), features, str(paths["fisher_z"]))
    counts, _ = extract_features(indexed_patients(paths["roi_counts"]), features, str(paths["roi_counts"]))
    if not z.index.symmetric_difference(counts.index).empty:
        raise ValueError("GB2 ABS Fisher Z and ROI coverage table have different patient rosters")
    counts = counts.reindex(z.index)
    valid = counts.to_numpy()
    valid = valid[np.isfinite(valid)]
    if ((valid < 0) | (valid > 156) | (valid % 1 != 0)).any():
        raise ValueError("GB2 coverage columns require integer counts from 0 to 156")
    usable = z.where(counts.ge(min_roi))
    return usable, {"abs_columns": cols, "pet_columns": pet_columns, "minimum_valid_rois": min_roi,
                    "n_fisher_z": len(z), "n_complete_eight": int(usable.notna().all(axis=1).sum())}


def _resolve_column(frame, options, label):
    present = [col for col in options if col in frame]
    if len(present) != 1:
        raise ValueError(f"{label}: expected one of {options}, found {present}")
    return present[0]


def load_gb_clinical(paths, z, *, clinical_sheet, clinical_id, hospital_column=None):
    raw = indexed_patients(paths["clinical"], sheet=clinical_sheet, id_column=clinical_id)
    fdc = indexed_patients(paths["mean_fdc"])
    sdc = indexed_patients(paths["mean_sdc"])
    fdc_col = _resolve_column(fdc, ("mean_fdc", "fdc_mean"), "GB2 mean FDC")
    sdc_col = _resolve_column(sdc, ("mean_sdc", "sdc_mean"), "GB2 mean SDC")
    roster = indexed_patients(paths["roster"]).index if paths.get("roster") else fdc.index
    matched = roster.intersection(raw.index, sort=False)
    if matched.empty:
        raise ValueError("GB2 clinical and original eligible-analysis tables share no patient IDs")
    raw = raw.loc[matched]
    clinical = pd.DataFrame(index=matched)
    source_columns = {}
    for key, prior_col in CLINICAL_FIELDS.items():
        col = _resolve_column(raw, tuple(dict.fromkeys((prior_col, key))), key) if prior_col not in raw else prior_col
        source_columns[key] = col
        clinical[key] = (raw[col].astype("string").str.strip().replace("", pd.NA) if key == "group"
                         else numeric(raw[col], key))
    # The prior 15e pipeline used log1p of volume in mL before standardizing the term.
    if "lesion_volume_ml" in raw:
        volume = numeric(raw["lesion_volume_ml"], "lesion_volume_ml")
        if volume.lt(0).any():
            raise ValueError("GB2 lesion volume includes negative values")
        clinical["log_volume"] = np.log1p(volume)
        source_columns["log_volume"] = "log1p(lesion_volume_ml)"
    else:
        clinical["log_volume"] = numeric(raw["log_volume"], "log_volume")
        source_columns["log_volume"] = "log_volume"

    options = (hospital_column.strip().casefold(),) if hospital_column else CENTER_HEADERS
    present = [col for col in options if col in raw]
    if (hospital_column and not present) or len(present) > 1:
        raise ValueError(f"Ambiguous or missing hospital column {options}; found {present}")
    clinical["hospital"] = hospital_code(clinical.index, raw[present[0]] if present else None)
    if clinical["hospital"].nunique() < 2:
        raise ValueError("GB2 validation requires at least two Cxxx hospitals")
    clinical["mean_fdc"] = numeric(fdc[fdc_col].reindex(matched), "mean_fdc")
    clinical["mean_sdc"] = numeric(sdc[sdc_col].reindex(matched), "mean_sdc")
    z = z.reindex(matched)
    audit = {"n_original_roster": len(roster), "n_clinical_matched": len(clinical),
             "n_clinical_and_complete_eight": int(z.notna().all(axis=1).sum()),
             "n_hospitals": int(clinical["hospital"].nunique()),
             "hospital_source": (present[0] + " cross-checked against Cxxx subject-name prefix" if present
                                 else "Cxxx prefix of the original GB2 subject ID"),
             "center_level_group_count_distribution": {
                 str(groups): int(sites) for groups, sites in clinical.groupby("hospital")["group"].nunique().value_counts().items()
             }, "clinical_columns": source_columns, "mean_fdc_column": fdc_col, "mean_sdc_column": sdc_col}
    return clinical, z, audit
