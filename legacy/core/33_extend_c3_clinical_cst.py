#!/usr/bin/env python3
"""Append the newly eligible C3 subjects and calculate their CST lesion load."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
import io
import json
from math import log1p
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


ROOT = Path("/data02/linzhenzong/GB2/Pan-neuro")
BASE = ROOT / "C3/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed.csv"
SOURCE = ROOT / "FDC_NT_with_3death/clinical_with_lesion_selected.csv"
LESION_DIR = Path("/data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm")
ARCHIVED_LESION_DIR = Path("/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/LesionMNI1mm")
CST_DIR = ROOT.parent / "GB_lesion_MNI"
LESION_NAME = re.compile(r"([0-9]+)_Lesion2MNI1mmNL\.nii(?:\.gz)?", re.IGNORECASE)
ID_NAMES = {"id", "selected_id", "subject_id", "code_n"}
CST = "cst_load(%)"
CST_FIELDS = {CST, f"cst_{CST}", "l_cst(%)", "r_cst(%)",
              "l_cst(vox)", "r_cst(vox)", "l_cst(mm3)", "r_cst(mm3)"}
MISSING = {"", "na", "n/a", "nan", "null", "none", "<na>"}
CHECK_COLUMNS = {"gender", "age", "a_nihss", "h_mrs", "h_stroke", "d_hypt", "d_diab", "d_lipid",
                 "m3_mrs", "m6_mrs", "m12_mrs"}


@dataclass
class Table:
    path: Path
    header: list[str]
    columns: list[str]
    id_index: int
    rows: dict[str, list[str]]
    delimiter: str
    encoding: str


def clean_name(value):
    return value.replace("\ufeff", "").strip(" \t\r\n\"'").casefold()


def is_missing(value):
    return value.strip().casefold() in MISSING


def read_table(path, id_header, *, allow_id_only=False, allow_empty=False):
    contents = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            text = contents.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError(f"{path}: could not decode as UTF-8 or GB18030.")

    names = {clean_name(id_header)} if id_header else ID_NAMES
    candidates = []
    for delimiter in (",", "\t"):
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
        try:
            header = next((row for row in reader if row), [])
        except csv.Error:
            continue
        columns = [clean_name(value) for value in header]
        id_indices = [i for i, name in enumerate(columns) if name in names]
        if (len(columns) > 1 or allow_id_only) and len(id_indices) == 1:
            candidates.append((header, columns, id_indices[0], delimiter, reader))
    if allow_id_only and len(candidates) == 2 and all(len(item[1]) == 1 for item in candidates):
        candidates = candidates[:1]
    if len(candidates) != 1:
        raise ValueError(f"{path}: expected a comma/tab table with one ID column. "
                         "Use --base-id or --source-id if several ID columns are present.")

    header, columns, id_index, delimiter, reader = candidates[0]
    rows = {}
    for row in reader:
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"{path}: wrong number of fields near line {reader.line_num}.")
        match = re.fullmatch(r"([0-9]+)(?:\.0+)?", row[id_index].strip(" \t\"'"))
        key = match[1].lstrip("0") if match else ""
        if not key:
            raise ValueError(f"{path}: invalid patient ID near line {reader.line_num}. "
                             "Use the original IDs exported as integer text.")
        if key in rows:
            raise ValueError(f"{path}: duplicate patient ID near line {reader.line_num}.")
        rows[key] = row
    if not rows and not allow_empty:
        raise ValueError(f"{path}: no data rows.")
    return Table(path, header, columns, id_index, rows, delimiter, encoding)


def clinical_mapping(base, source, overrides):
    source_indices = defaultdict(list)
    for index, name in enumerate(source.columns):
        if name and index != source.id_index:
            source_indices[name].append(index)

    explicit = {}
    for item in overrides:
        target, equals, original = item.partition("=")
        target, original = clean_name(target), clean_name(original)
        if (not equals or target not in base.columns or target in explicit
                or target in CST_FIELDS or target == base.columns[base.id_index]
                or original not in source_indices or original in CST_FIELDS):
            raise ValueError(f"Invalid --column-map {item!r}; supply C3_COLUMN=SOURCE_COLUMN.")
        explicit[target] = original

    mapping = {}
    for index, name in enumerate(base.columns):
        if index == base.id_index or name in CST_FIELDS:
            continue
        matches = source_indices.get(explicit.get(name, name), [])
        if len(matches) > 1:
            raise ValueError(f"{source.path}: ambiguous source column for {base.header[index]!r}.")
        if matches:
            mapping[index] = matches[0]
    return mapping


def agree(left, right):
    left, right = left.strip(), right.strip()
    if left == right:
        return True
    try:
        return Decimal(left) == Decimal(right)
    except InvalidOperation:
        return False


def shared_value_checks(base, source, mapping, common):
    checks = {}
    for target, origin in mapping.items():
        if base.columns[target] not in CHECK_COLUMNS:
            continue
        compared, different = 0, 0
        for key in common:
            old, new = base.rows[key][target], source.rows[key][origin]
            if not is_missing(old) and not is_missing(new):
                compared += 1
                different += not agree(old, new)
        checks[base.header[target]] = {"compared": compared, "different": different}
    return checks


def find_lesions(folders, targets):
    found = defaultdict(list)
    for folder in dict.fromkeys(path.resolve(strict=True) for path in folders):
        remaining = targets - found.keys()
        if not remaining:
            break
        for path in sorted(folder.iterdir()):
            match = LESION_NAME.fullmatch(path.name)
            if match and match[1].lstrip("0") in remaining and path.is_file():
                found[match[1].lstrip("0")].append(path)
    return found


def calculate_cst(new_ids, lesions, templates):
    if not any(len(lesions[key]) == 1 for key in new_ids):
        return [lesion_match(key, lesions[key]) for key in new_ids]

    import numpy as np
    from nibabel.filebasedimages import ImageFileError
    from tms_cst_spatial import CSTExtractor

    extractor = CSTExtractor(*templates)
    results = []
    for key in new_ids:
        matches = lesions[key]
        row = lesion_match(key, matches)
        results.append(row)
        if len(matches) != 1:
            continue
        try:
            metrics = extractor.calculate(matches[0])
        except (OSError, EOFError, ValueError, ImageFileError, np.linalg.LinAlgError) as exc:
            row.update(status="invalid_lesion", reason=str(exc))
            continue
        load = metrics.pop(CST)
        row.update(metrics)
        if metrics["lesion_vox"] == 0:
            row.update(status="empty_lesion", reason="No positive lesion voxels")
        elif any(metrics[f"{side}_CST_source_vox_outside_fov"] for side in ("L", "R")):
            row.update(status="cropped_cst", reason="Lesion field of view does not cover both CST templates")
        else:
            row.update(status="ok", **{CST: load})
    return results


def lesion_match(key, matches):
    row = {"id": key, "n_lesion_matches": len(matches), "lesion_file": "", "reason": ""}
    if len(matches) == 1:
        row.update(status="found", lesion_file=str(matches[0]))
    elif matches:
        row.update(status="ambiguous_lesion", reason=" | ".join(map(str, matches)))
    else:
        row.update(status="missing_lesion", reason="No mask matching the ID in the specified directories")
    return row


def format_value(value):
    return format(value, ".15g") if isinstance(value, float) else str(value)


def added_rows(base, source, mapping, qc):
    appended = []
    for result in qc:
        key = result["id"]
        original = source.rows[key]
        row = [""] * len(base.header)
        row[base.id_index] = key
        for target, origin in mapping.items():
            row[target] = original[origin]

        values = {}
        if result["status"] == "ok":
            values.update({name.casefold(): value for name, value in result.items() if name.casefold() in CST_FIELDS})
            values[f"cst_{CST}"] = result[CST]
        if result.get("lesion_vox", 0) > 0:
            mm3 = result["lesion_mm3"]
            # The archived C3 cohort stores volume in mL and uses log1p(volume).
            values.update(file=result["lesion_file"], lesion_volume_mm3=mm3, lesion_volume_ml=mm3 / 1000,
                          volume=mm3 / 1000, log_volume=log1p(mm3 / 1000),
                          n_voxels_total=result["lesion_vox"], voxel_volume_mm3=mm3 / result["lesion_vox"])
        for i, name in enumerate(base.columns):
            if name in values:
                row[i] = format_value(values[name])
        appended.append(row)
    return appended


def write_table(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def write_outputs(out, base, appended, qc, base_only, summary):
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".c3_clinical_cst_", dir=out.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        filename = f"{base.path.stem}_{len(base.rows) + len(appended)}.csv"
        write_table(staging / filename, base.header, [*base.rows.values(), *appended])
        qc_keys = list(dict.fromkeys(["id", "status", CST, "L_CST(%)", "R_CST(%)", "lesion_file", "reason",
                                      *(name for row in qc for name in row)]))
        write_table(staging / "new_subjects_cst_qc.csv", qc_keys,
                    ([format_value(row.get(name, "")) for name in qc_keys] for row in qc))
        if base_only:
            write_table(staging / "base_only_ids.csv", ["id"], ([key] for key in base_only))
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        staging.rename(out)
    print(f"Integrated clinical table: {out / filename}")
    print(f"CST QC: {out / 'new_subjects_cst_qc.csv'}")


def run(args):
    legacy_spelling = BASE.with_name(BASE.name.replace("clinical", "dinical"))
    base_path = args.base_csv or (legacy_spelling if not BASE.is_file() and legacy_spelling.is_file() else BASE)
    base = read_table(base_path, args.base_id)
    source = read_table(args.source_csv, args.source_id)
    if len(set(base.columns)) != len(base.columns) or CST not in base.columns:
        raise ValueError(f"{base.path}: expected unique normalized headers and a {CST} column.")
    mapping = clinical_mapping(base, source, args.column_map)
    source_keys, base_keys = source.rows.keys(), base.rows.keys()
    common = source_keys & base_keys
    new_ids = [key for key in source_keys if key not in base_keys]
    base_only = [key for key in base_keys if key not in source_keys]
    print(f"Base table: {base.path}\nSelected table: {source.path}", flush=True)
    print(f"Patient ID match: {base.header[base.id_index]!r} <- {source.header[source.id_index]!r}", flush=True)
    print(f"Base: {len(base_keys)}, selected: {len(source_keys)}, shared: {len(common)}, "
          f"new: {len(new_ids)}, base-only: {len(base_only)}", flush=True)
    if len(source_keys) != args.expected_source_count:
        raise ValueError(f"Expected {args.expected_source_count} unique selected IDs, found {len(source_keys)}.")
    if not common:
        raise ValueError("No overlapping IDs. Check the cohort and patient identifier columns.")
    if not mapping:
        raise ValueError("No matching clinical columns. Check the input schemas or provide --column-map.")
    if base_only and not args.allow_base_only:
        raise ValueError("Some base IDs are absent from the selected table. Verify the cohort. "
                         "Use --allow-base-only for a confirmed cohort union.")
    if not new_ids:
        print("All selected IDs are already in the base table.")
        return 0

    folders = args.lesion_dir or [path for path in (LESION_DIR, ARCHIVED_LESION_DIR) if path.is_dir()]
    if not folders:
        raise FileNotFoundError(f"No lesion directory found at {LESION_DIR} or {ARCHIVED_LESION_DIR}. "
                                "Use --lesion-dir to specify the checked C3 masks.")
    templates = [args.cst_dir / f"{side}_CST.nii.gz" for side in ("L", "R")]
    lesions = find_lesions(folders, set(new_ids))
    match_counts = Counter(lesion_match(key, lesions[key])["status"] for key in new_ids)
    checks = shared_value_checks(base, source, mapping, common)
    print(f"Lesion filename matches: {dict(match_counts)}", flush=True)
    print(f"Shared clinical values: {checks}", flush=True)
    unmatched = [header for i, header in enumerate(base.header) if base.columns[i] in CHECK_COLUMNS and i not in mapping]
    if unmatched:
        print(f"Clinical fields without a source mapping: {', '.join(unmatched)}", flush=True)
        print("Use --column-map C3_COLUMN=SOURCE_COLUMN for verified renamed fields.", flush=True)
    missing_templates = [str(path) for path in templates if not path.is_file()]
    if missing_templates:
        raise FileNotFoundError(f"Historical CST mask(s) missing: {', '.join(missing_templates)}. Check --cst-dir.")
    if args.check_only:
        print("Preflight complete. CST image contents are checked during calculation.")
        return 0

    final_n = len(base_keys) + len(new_ids)
    output = args.out_dir or base.path.parent / f"C3_clinical_cst_{final_n}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    qc = calculate_cst(new_ids, lesions, templates)
    appended = added_rows(base, source, mapping, qc)
    counts = Counter(row["status"] for row in qc)
    primary_cst = base.columns.index(CST)
    summary = {
        "base_csv": str(base.path.resolve()), "source_csv": str(source.path.resolve()),
        "base_id_header": base.header[base.id_index], "source_id_header": source.header[source.id_index],
        "base_encoding": base.encoding, "source_encoding": source.encoding,
        "base_delimiter": base.delimiter, "source_delimiter": source.delimiter,
        "base_n": len(base_keys), "source_n": len(source_keys), "shared_n": len(common),
        "base_only_n": len(base_only), "new_n": len(new_ids), "final_n": len(base_keys) + len(appended),
        "nonmissing_cst_old_n": sum(not is_missing(row[primary_cst]) for row in base.rows.values()),
        "usable_cst_new_n": counts["ok"], "new_unresolved_cst_n": len(new_ids) - counts["ok"],
        "new_cst_status_counts": dict(counts), "cst_method": "bilateral_mean_pct",
        "lesion_dirs": [str(path.resolve()) for path in folders],
        "cst_templates": [str(path.resolve()) for path in templates],
        "clinical_column_map": {base.header[i]: source.header[j] for i, j in mapping.items()},
        "shared_value_checks": checks,
        "new_missing_by_column": {header: sum(is_missing(row[i]) for row in appended)
                                  for i, header in enumerate(base.header)},
    }
    print(f"New CST results: {dict(counts)}", flush=True)
    write_outputs(output, base, appended, qc, base_only, summary)
    if counts["ok"] < len(new_ids):
        print("Review unresolved new CST values in new_subjects_cst_qc.csv.", file=sys.stderr)
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-csv", type=Path, help="Existing C3 clinical table under Pan-neuro/C3 by default.")
    parser.add_argument("--source-csv", type=Path, default=SOURCE, help="New selected roster with clinical data.")
    parser.add_argument("--base-id", help="Explicit ID column name in the base table.")
    parser.add_argument("--source-id", help="Explicit ID column name in the selected table.")
    parser.add_argument("--column-map", action="append", default=[], metavar="C3_COLUMN=SOURCE_COLUMN",
                        help="Confirmed clinical name mapping. Repeat for each renamed variable.")
    parser.add_argument("--expected-source-count", type=int, default=7582, help="Expected unique selected IDs.")
    parser.add_argument("--lesion-dir", type=Path, action="append",
                        help="C3 folder of checked MNI1mm masks. Repeat in lookup priority order.")
    parser.add_argument("--cst-dir", type=Path, default=CST_DIR, help="Folder with the historical L/R CST masks.")
    parser.add_argument("--out-dir", type=Path, help="New output directory. Defaults to a timestamped sibling.")
    parser.add_argument("--check-only", action="store_true", help="Check inputs and counts without writing results.")
    parser.add_argument("--allow-base-only", action="store_true", help="Keep base IDs absent from the selected table.")
    args = parser.parse_args()
    try:
        return run(args)
    except (OSError, ValueError, csv.Error, ImportError) as exc:
        parser.exit(1, f"C3 cohort integration failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
