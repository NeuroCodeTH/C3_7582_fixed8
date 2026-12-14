#!/usr/bin/env python3
"""Run paired FDC–NT/SDC–NT incremental prediction with the fixed C3 eight-map panel."""

from __future__ import annotations

import argparse
from datetime import datetime
from importlib import import_module
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
PANEL = "fixed8"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="Original successful C3 7582 analysis directory.")
    parser.add_argument("--project-root", type=Path, help="Pan-neuro project directory for the SDC inputs.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--legacy-dir", type=Path, help="Original C3_7582_FDC_SDC_incremental code directory.")
    parser.add_argument("--pipeline-status", type=Path, help="Successful source-run pipeline_status.json, if needed.")
    parser.add_argument("--sdc-nt-csv", type=Path, help="Patient-level SDC–NT Fisher Z CSV.")
    parser.add_argument("--sdc-id-col")
    parser.add_argument("--sdc-map", action="append", default=[], metavar="TARGET=SOURCE")
    parser.add_argument("--sdc-roi-csv", type=Path, help="Verified patient-by-ROI SDC input for missing maps.")
    parser.add_argument("--pet-roi-csv", type=Path, help="Matched 4S156 PET-by-ROI input for missing maps.")
    parser.add_argument("--sdc-roi-id-col")
    parser.add_argument("--pet-roi-col")
    parser.add_argument("--pet-map", action="append", default=[], metavar="TARGET=SOURCE")
    parser.add_argument("--repeats", type=int, choices=range(1, 21), metavar="1–20", default=20)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261213)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs < 1 or args.bootstrap < 0 or args.bootstrap_seed < 0:
        parser.error("Use positive --jobs and nonnegative bootstrap settings.")
    if args.resume and args.check_only:
        parser.error("--resume applies to model fitting only.")
    if bool(args.sdc_roi_csv) != bool(args.pet_roi_csv):
        parser.error("Supply --sdc-roi-csv and --pet-roi-csv together.")
    args.expected_count = 7582
    return args


def locate_legacy(explicit):
    directories = [explicit] if explicit else [
        HERE / "legacy" / "incremental", HERE / "C3_7582_FDC_SDC_incremental",
        HERE.parent.parent / "C3_7582_FDC_SDC_incremental",
    ]
    names = ("35_run_c3_fdc_sdc_incremental.py", "16_cv_fdc_sdc_incremental.py", "c3_sdc_nt_panel.py",
             "c3_joint_reporting.py", "c3_joint_conditional.py", "analysis17/s17_7582_c3.py")
    for path in directories:
        directory = path.expanduser().resolve()
        if all((directory / name).is_file() for name in names):
            return directory
    raise FileNotFoundError("Missing original incremental code. Use --legacy-dir with the complete archive directory.")


def planned_features(candidates, legacy_panel):
    selected = tuple(name for name in legacy_panel if name != "5ht4_sb20_hc59_beliveau")
    if len(set(candidates)) != 13 or len(selected) != 8 or len(set(selected)) != 8 or not set(selected) <= set(candidates):
        raise ValueError("The source C3 candidate atlas or former nine-map panel is inconsistent with fixed eight.")
    return selected


def default_sdc(args):
    project = args.project_root
    if project is None and args.source_run.parent.parent.name == "C3_CV":
        project = args.source_run.parent.parent.parent
    return (project or PROJECT).expanduser() / "C3" / "C3_SDC_NT" / "4S156" / "SDC_NT_FisherZ_4S156.csv"


def run(args):
    os.umask(0o077)
    sys.path.insert(0, str(locate_legacy(args.legacy_dir)))
    legacy = import_module("35_run_c3_fdc_sdc_incremental")
    engine = import_module("16_cv_fdc_sdc_incremental")
    panel_source = import_module("c3_sdc_nt_panel")
    core = engine.CORE

    args.source_run = args.source_run.expanduser().resolve(strict=True)
    args.sdc_nt_csv = args.sdc_nt_csv or default_sdc(args)
    out = args.out_dir.expanduser().resolve()
    panel_manifest_path = out / PANEL / "run_manifest.json"

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    audit_dir = out / f"{'preflight' if args.check_only else 'audit'}_{stamp}"
    audit_dir.mkdir(parents=True, exist_ok=False)
    status_path = audit_dir / "pipeline_status.json"
    result = {"status": "loading_c3_inputs", "panel": PANEL, "source_run": str(args.source_run),
              "output": str(out), "check_only": args.check_only, "code_sha256": core.sha256(Path(__file__))}
    core.write_json(status_path, result)
    print(f"Output: {out}\nRun status: {status_path}", flush=True)
    try:
        snapshot, split = legacy.bind_snapshot(args, audit_dir, engine)
        if set(snapshot["features"]) != set(panel_source.CANDIDATES):
            raise ValueError("C3 source does not reproduce the original 13-map input atlas.")
        features = planned_features(snapshot["features"], panel_source.FIXED_NINE)
        if len(set(snapshot["cov"])) != 12 or not {"mean_fdc", "mean_sdc", "cst_load(%)"} <= set(snapshot["cov"]):
            raise ValueError("Incremental prediction requires the 12 original C3 adjustment variables.")
        result.update(status="loading_sdc_inputs", features=features)
        core.write_json(status_path, result)
        sdc, audit = legacy.load_sdc(args, features)
        legacy.persist_sdc_audit(core, audit_dir / f"{PANEL}_input.json", audit)
        missing = set(features) - set(sdc.columns)
        if missing:
            raise ValueError(f"SDC–NT Fisher Z is missing for {sorted(missing)}; see the input audit.")

        result["status"] = "checking" if args.check_only else "running"
        core.write_json(status_path, result)
        state = legacy.run_panel(args, engine, snapshot, split, sdc, audit, PANEL, features, features, out,
                                 audit_dir, audit_dir / "c3_7582_input_binding.json")
        result.update(state)
        if not args.check_only:
            panel_manifest = legacy.read_json(panel_manifest_path)
            conditional = panel_manifest.get("conditional", {})
            counts = conditional.get("rows_by_status", {})
            result.update(conditional=conditional)
            if conditional.get("error") or sum(counts.values()) != 6:
                result["status"] = "incomplete_conditional_associations"
            elif counts.get("ok", 0) != 6:
                print(f"Conditional models include partial or failed fits: {counts}. "
                      "See conditional_associations.csv for the reasons.", file=sys.stderr, flush=True)
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        raise
    finally:
        core.write_json(status_path, result)
    print(f"Fixed-eight incremental analysis: {result['status']} ({status_path})", flush=True)
    return 0 if result["status"] in {"checked", "completed"} else 2


def main():
    try:
        return run(parse_args())
    except (OSError, ImportError, ValueError, KeyError, RuntimeError) as exc:
        print(f"C3 fixed-eight incremental analysis: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
