#!/usr/bin/env python3
"""Run the original C3 repeated CV and summarize fold-local neurotransmitter selection."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd


CV_SCRIPT = "08_run_repeated_cv.py"
CST_FIELD = "cst_load(%)"
CST_ID_COLUMNS = {"id", "selected_id", "subject_id", "code_n"}
TIMEPOINTS = ("m3", "m6", "m12")
CST_FILENAMES = (
    "C3_merged_dinical_lesion_add_CST_dinical_cst_recomputed.csv",
    "C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed.csv",
)


def find_driver():
    here = Path(__file__).resolve().parent
    for folder in (here, here / "fdc_nt_cv_sas", here.parent / "fdc_nt_cv_sas"):
        driver = folder / CV_SCRIPT
        if driver.is_file():
            return driver
    raise FileNotFoundError(f"Could not find fdc_nt_cv_sas/{CV_SCRIPT} beside the launcher.")


def cst_input(project, explicit_path, explicit_id):
    candidates = [project / "C3" / name for name in CST_FILENAMES]
    path = explicit_path or next((p for p in candidates if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Recomputed CST CSV not found in {project / 'C3'}. Use --cst-csv.")
    path = path.expanduser().resolve(strict=True)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [column.strip().casefold() for column in next(csv.reader(stream), [])]
    if headers.count(CST_FIELD) != 1:
        raise ValueError(f"{path}: expected exactly one {CST_FIELD} column.")
    id_columns = ([explicit_id.strip().casefold()] if explicit_id else
                  [column for column in headers if column in CST_ID_COLUMNS])
    if len(id_columns) != 1 or headers.count(id_columns[0]) != 1 or id_columns[0] == CST_FIELD:
        raise ValueError(f"{path}: ambiguous or missing CST patient ID column. Use --cst-id-col.")

    # Use the same missing-value parsing and continuous-value conversion as the CV loader.
    data = pd.read_csv(path, usecols=lambda name: name.strip().casefold() == CST_FIELD)
    original = data.iloc[:, 0]
    values = pd.to_numeric(original, errors="coerce")
    if (original.notna() & ~values.between(0, 100)).any():
        raise ValueError(f"{path}: CST values must be missing or numeric percentages between 0 and 100.")
    if not values.notna().any():
        raise ValueError(f"{path}: no usable CST values.")
    print(f"Recomputed CST source: {path}\nCST ID: {id_columns[0]}; "
          f"nonmissing values: {int(values.notna().sum())}/{len(values)}", flush=True)
    return path, id_columns[0]


def summarize_screening(out):
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))["settings"]
    table = pd.read_csv(out / "fold_screening.csv", dtype={"selected": "boolean"})
    keys = ["timepoint", "repeat", "fold", "feature"]
    expected = pd.MultiIndex.from_product([
        manifest["outcomes"], range(1, manifest["repeats"] + 1), range(1, manifest["folds"] + 1),
        manifest["features"],
    ], names=keys)
    actual = pd.MultiIndex.from_frame(table[keys])
    if not actual.is_unique or set(actual) != set(expected) or table["selected"].isna().any():
        raise ValueError("Unexpected training-fold screening rows. Review fold_screening.csv.")
    summary = table.groupby(["timepoint", "feature"], sort=False).agg(
        n_folds=("selected", "size"), n_valid_folds=("p", "count"), n_selected=("selected", "sum"),
    ).reset_index()
    summary["selection_frequency"] = summary["n_selected"] / summary["n_folds"]
    summary["timepoint"] = pd.Categorical(summary["timepoint"], categories=manifest["outcomes"], ordered=True)
    summary = summary.sort_values(["timepoint", "selection_frequency", "feature"], ascending=[True, False, True])
    path = out / "nt_selection_by_timepoint.csv"
    summary.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Neurotransmitter selection frequencies: {path}", flush=True)


def run(args):
    driver = find_driver()
    cv_dir = driver.parent.parent
    project = cv_dir.parent
    cst, cst_id = cst_input(project, args.cst_csv, args.cst_id_col)
    clinical = project / "FDC_NT_without_3death"
    fdnt = project / "tableone_outputs/s156"
    out = args.out_dir or cv_dir / "results" / f"sas_cv_recomputed_cst_r{args.repeats}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out = out.expanduser().resolve()
    command = [sys.executable, "-u", str(driver),
               "--clinical-csv1", str(clinical / "merged_clinical_lesion.csv"),
               "--clinical-csv2", str(clinical / "phenotype.csv"),
               "--cst-load-csv", str(cst), "--cst-id-col", cst_id,
               "--baseline-sas", str(cv_dir / "c3_bl_v1y_210714.sas7bdat"), "--sas-id-col", "code_n",
               "--repeats", str(args.repeats), "--seed", str(args.seed), "--jobs", str(args.jobs),
               "--out-dir", str(out)]
    for tag in TIMEPOINTS:
        command.extend([f"--{tag}-fdnt", str(fdnt / f"FDNT_absFDC_FisherZ_4S156_s156_{tag}.csv")])
    if args.check_only:
        return subprocess.run([*command, "--check-only"], check=False).returncode
    if args.resume:
        command.append("--resume")
    print(f"CV seed: {args.seed}; five-fold repetitions: {args.repeats}\nCV output directory: {out}", flush=True)
    screening = out / "fold_screening.csv"
    previous = screening.stat().st_mtime_ns if screening.is_file() else None
    status = subprocess.run(command, check=False).returncode
    if status in {0, 2} and screening.is_file() and screening.stat().st_mtime_ns != previous:
        summarize_screening(out)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cst-csv", type=Path, help="Recomputed CST CSV. Default: the updated clinical CSV under C3/.")
    parser.add_argument("--cst-id-col", help="Override the patient ID header in the recomputed CST CSV.")
    parser.add_argument("--repeats", type=int, default=20, help="Number of five-fold repetitions (default: 20).")
    parser.add_argument("--seed", type=int, default=20261204, help="Random seed for patient fold assignment (default: %(default)s).")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel fold workers (default: 4).")
    parser.add_argument("--out-dir", type=Path, help="CV output directory. Default: a new timestamped directory.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Match inputs and audit eligibility without fitting.")
    mode.add_argument("--resume", action="store_true", help="Resume with the same input and output directory.")
    args = parser.parse_args()
    if args.repeats < 1 or args.jobs < 1:
        parser.error("--repeats and --jobs must be positive.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be in [0, 2**32).")
    if args.resume and args.out_dir is None:
        parser.error("--resume requires the original --out-dir.")
    try:
        return run(args)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.exit(1, f"C3 CV with recomputed CST: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
