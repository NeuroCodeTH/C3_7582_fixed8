"""Rebuild a single frozen C3 PC1 map from its 4S156 PET parcel values."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import nibabel as nib
import numpy as np
import pandas as pd


ROI_IDS = np.arange(1, 157)
ROI_COLUMNS = ("roi", "roi_id", "roi_index", "parcel", "parcel_id", "label")


def read_table(path, sep=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        columns = [name.strip().lower() for name in next(csv.reader(stream, delimiter=sep), [])]
    if not columns or "" in columns or len(set(columns)) != len(columns):
        raise ValueError(f"{path}: empty or duplicate column names.")
    table = pd.read_csv(path, sep=sep, header=0, names=columns, encoding="utf-8-sig",
                        float_precision="round_trip")
    if table.empty:
        raise ValueError(f"{path}: no data rows.")
    return table


def order_by_roi(table, path, candidates=ROI_COLUMNS):
    roi_fields = table.columns.intersection(candidates)
    if len(roi_fields) != 1:
        raise ValueError(f"{path}: expected one ROI identifier column, found {list(roi_fields)}.")
    values = table.pop(roi_fields[0]).astype(str).str.strip()
    ids = pd.to_numeric(values.str.replace(r"^roi[ _-]?", "", case=False, regex=True))
    if not ids.is_unique or not ids.isin(ROI_IDS).all():
        raise ValueError(f"{path}: ROI identifiers must be unique integers from 1 to 156.")
    return table.set_index(ids.astype(int)).reindex(ROI_IDS)


def read_formula(path):
    formula = read_table(path).sort_values("feature_order")
    features = formula["feature"].astype("string").str.strip().str.lower()
    weights = formula["oriented_pc1_weight"].to_numpy(dtype=float)
    if (len(formula) < 2 or features.isna().any() or features.eq("").any()
            or not features.is_unique
            or not np.array_equal(formula["feature_order"], np.arange(1, len(formula) + 1))
            or not np.isfinite(weights).all() or not np.isclose(weights @ weights, 1.0)):
        raise ValueError(f"{path}: expected one ordered formula with unique features and unit PC1 weights.")
    for field in ("formula_id", "mode", "formula_scope", "entry", "variant", "n_pca"):
        if field in formula and formula[field].nunique(dropna=False) != 1:
            raise ValueError(f"{path}: multiple values in {field}. Supply one fitted formula.")
    if "map_orientation" in formula and not formula["map_orientation"].eq(-1).all():
        raise ValueError(f"{path}: the saved map orientation differs from the C3 convention (-1).")
    return formula, features.tolist(), weights


def match_templates(table, features, mapping_path):
    aliases = {}
    if mapping_path:
        metadata = json.loads(mapping_path.read_text(encoding="utf-8-sig"))
        aliases = {str(key).strip().lower(): str(value).strip().lower()
                   for key, value in metadata["template_columns"].items()}
    columns = [feature if feature in table else aliases.get(feature) for feature in features]
    missing = [feature for feature, column in zip(features, columns) if column not in table]
    if missing:
        raise ValueError(f"No PET columns for {missing}. Supply the C3 spatial_qc.json as --column-map.")
    if len(set(columns)) != len(columns):
        raise ValueError("Multiple features resolve to the same PET column.")
    return columns


def backproject(basis, weights):
    common = np.isfinite(basis).all(axis=1)
    if np.isinf(basis).any() or common.sum() < 3:
        raise ValueError("PET basis contains infinity or has fewer than three common finite ROIs.")
    values = basis[common]
    scales = values.std(axis=0, ddof=0)
    if (scales == 0).any():
        raise ValueError("A PET template is constant on the common support.")
    weighted = -((values - values.mean(axis=0)) / scales @ weights)
    scale = weighted.std(ddof=0)
    if scale < np.finfo(float).eps or not np.isfinite(scale):
        raise ValueError("The weighted PET map is constant or invalid.")
    result = np.full(len(basis), np.nan)
    result[common] = (weighted - weighted.mean()) / scale
    return result


def load_atlas(path):
    atlas = nib.load(path)
    labels = np.asanyarray(atlas.dataobj)
    if labels.ndim != 3 or not np.array_equal(np.unique(labels), np.arange(157)):
        raise ValueError(f"{path}: expected a 3D 4S156 label volume with labels 0–156.")
    return atlas, labels.astype(np.int16)


def write_volume(atlas, labels, values, path):
    image_data = np.r_[np.nan, values].astype(np.float32)[labels]
    image = nib.Nifti1Image(image_data, atlas.affine, atlas.header.copy())
    image.set_data_dtype(np.float32)
    nib.save(image, path)
    saved = nib.load(path)
    if (not np.array_equal(saved.affine, atlas.affine)
            or not np.array_equal(np.asanyarray(saved.dataobj), image_data, equal_nan=True)):
        raise ValueError(f"{path}: NIfTI geometry or parcel values changed on write.")


def run(args):
    audit = getattr(args, "audit", False)
    if not audit and args.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    formula, features, weights = read_formula(args.formula)
    template_table = order_by_roi(read_table(args.templates), args.templates)
    columns = match_templates(template_table, features, args.column_map)
    values = backproject(template_table[columns].to_numpy(dtype=float), weights)

    reference_error = None
    if args.reference_map:
        reference = order_by_roi(read_table(args.reference_map), args.reference_map, ("roi",))
        expected = reference["risk_map_z"].to_numpy(dtype=float)
        if not np.allclose(values, expected, rtol=1e-8, atol=1e-8, equal_nan=True):
            raise ValueError(f"Rebuilt map differs from {args.reference_map} in coverage or values.")
        reference_error = float(np.nanmax(np.abs(values - expected)))

    atlas, voxel_labels = load_atlas(args.atlas)
    label_table = order_by_roi(read_table(args.labels, sep="\t"), args.labels, ("index",))
    if label_table["label"].isna().any() or not label_table["label"].is_unique:
        raise ValueError(f"{args.labels}: expected 156 distinct parcel labels.")
    valid = np.isfinite(values)
    parcel_table = pd.DataFrame({
        "ROI": ROI_IDS, "label": label_table["label"].to_numpy(), "risk_map_z": values,
        "reference_voxels": np.bincount(voxel_labels.ravel())[1:], "common_valid": valid,
    })
    inputs = ("formula", "templates", "column_map", "atlas", "labels", "reference_map")
    manifest = {
        "inputs": {key: {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                   for key in inputs if (path := getattr(args, key)) is not None},
        "formula": {key: str(formula[key].iat[0])
                    for key in ("formula_id", "entry", "variant", "n_pca") if key in formula},
        "features": [{"feature": feature, "pet_column": col, "oriented_pc1_weight": float(weight)}
                     for feature, col, weight in zip(features, columns, weights)],
        "map_orientation": -1,
        "spatial_zscore_ddof": 0,
        "n_valid_parcels": int(valid.sum()),
        "missing_roi_ids": ROI_IDS[~valid].tolist(),
        "reference_max_abs_error": reference_error,
    }
    if source_run := getattr(args, "source_run_metadata", None):
        manifest["source_run"] = source_run

    if audit:
        print(f"Verified {len(features)} PET templates and {valid.sum()}/156 common parcels.")
        return

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        stage = Path(temporary) / "map"
        stage.mkdir()
        write_volume(atlas, voxel_labels, values, stage / "frozen_risk_map_4S156.nii.gz")
        parcel_table.to_csv(stage / "frozen_risk_map_4S156.csv", index=False)
        (stage / "projection_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        stage.rename(args.output_dir)
    print(f"Mapped {len(features)} PET templates onto {valid.sum()}/156 parcels: {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formula", type=Path, required=True,
                        help="One frozen9_formula.csv or one Analysis17 frozen_formula.csv.")
    parser.add_argument("--templates", type=Path, required=True,
                        help="Original C3 NT_receptor_matrix.csv or the matching frozen_C3_templates.csv.")
    parser.add_argument("--column-map", type=Path, help="C3 spatial_qc.json with template_columns.")
    parser.add_argument("--atlas", type=Path, required=True, help="Original 4S156 NIfTI label image.")
    parser.add_argument("--labels", type=Path, required=True, help="4S156 atlas label TSV.")
    parser.add_argument("--reference-map", type=Path, help="Optional Analysis17 risk map CSV to verify.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for verified outputs.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
