#!/usr/bin/env python3
"""Run or resume the expanded C3 fixed-eight analysis in dependency order."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
C3_STAGES = ("full_pca", "directions", "modalities", "atlases")
DEFAULT_STAGES = (*C3_STAGES, "gb2", "cluster", "lesion", "spatial_projection", "spatial_null", "incremental")
STAGES = (*DEFAULT_STAGES, "spatial_gb2")
SPATIAL_NULL_STAGES = {"spatial_null", "spatial_gb2"}
REUSABLE = SPATIAL_NULL_STAGES | {"incremental"}
OUTPUTS = {
    **{stage: ("frozen8_formula.csv", "pc1_mrs_ordinal.csv") for stage in C3_STAGES},
    "gb2": ("gb2_pc1_mrs_ordinal.csv", "gb2_pc1_scores.csv", "gb2_validation_manifest.json"),
    "cluster": ("subtyping_manifest.json",), "lesion": ("run_manifest.json",),
    "spatial_projection": ("frozen_risk_map_4S156.csv", "frozen_risk_map_4S156.nii.gz", "projection_manifest.json"),
    "spatial_null": (), "spatial_gb2": (), "incremental": ("fixed8/run_manifest.json",),
}
RUNNER_FLAGS = {"--source-run", "--project-root", "--out-dir", "--out", "--output-dir", "--formula", "--model-inputs",
                "--observed-effects", "--projection-map", "--cluster-dir", "--check-only", "--audit",
                "--resume", "--jobs", "--repeats", "--bootstrap", "--permutations", "--validation-dir"}


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--source-run", type=Path, help="Original successful C3 7582 run directory.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Separate directory for the new analysis.")
    parser.add_argument("--stage", action="append", choices=STAGES,
                        help="Repeat to limit the plan; GB2 spatial validation is optional.")
    parser.add_argument("--include-gb2-spatial", action="store_true", help="Also run the hospital-adjusted GB2 spatial null.")
    parser.add_argument("--config", type=Path, help="JSON stage name to list of script-specific arguments.")
    parser.add_argument("--jobs", type=int, default=8, help="Worker count for permutation and incremental CV.")
    parser.add_argument("--permutations", type=int, default=9999)
    parser.add_argument("--cv-repeats", type=int, choices=range(1, 21), default=20, metavar="1–20")
    parser.add_argument("--cv-bootstrap", type=int, default=2000)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print commands only, without accessing patient inputs.")
    mode.add_argument("--check-only", action="store_true", help="Preflight runnable stages without fitting.")
    mode.add_argument("--resume", action="store_true", help="Continue the same plan and reuse validated checkpoints.")
    args = parser.parse_args()
    if args.jobs < 1 or args.permutations < 2 or args.cv_bootstrap < 0:
        parser.error("At least one worker and two permutations are required; bootstrap count cannot be negative.")
    args.project_root = args.project_root.expanduser().resolve()
    args.source_run = (args.source_run or args.project_root / "C3_CV/results_c3_7582/run_20261213_154153")
    args.source_run = args.source_run.expanduser().resolve()
    args.out_dir = args.out_dir.expanduser().resolve()
    if args.out_dir == args.source_run or args.out_dir in args.source_run.parents:
        parser.error("The new output directory must be separate from the original source run.")
    return args


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8-sig")) if path else {}
    if not isinstance(config, dict) or not set(config) <= set(STAGES):
        raise ValueError(f"Config keys must be valid stages from {STAGES}.")
    for stage, options in config.items():
        if not isinstance(options, list) or not all(isinstance(arg, str) and arg for arg in options):
            raise ValueError(f"{stage}: config arguments must be a JSON list of non-empty strings.")
        if any(arg.split("=", 1)[0] in RUNNER_FLAGS for arg in options):
            raise ValueError(f"{stage}: pass pipeline-managed options to run_fixed8.py itself.")
    return config


def build_stage(args, stage, destination, options, *, preflight=False):
    source = ("--source-run", args.source_run)
    project = ("--project-root", args.project_root)
    output = ("--out-dir", destination)
    full = args.out_dir / "full_pca"
    formula_file = full / "frozen8_formula.csv"
    formula = ("--formula", formula_file)
    cluster = args.out_dir / "cluster"
    projection_map = args.out_dir / "spatial_projection/frozen_risk_map_4S156.csv"
    pc1 = full / "pc1_mrs_ordinal.csv"
    spatial_inputs = full / "spatial_inputs.csv"
    preflight_flag = "--check-only"
    required = ()
    if stage in C3_STAGES:
        script, tail = "c3_fixed8.py", (stage, *source, *project, *output)
    elif stage == "gb2":
        script, tail = "gb2_validate.py", (*formula, *project, *output)
        required = (formula_file,)
    elif stage == "cluster":
        # The original snapshot and feature coverage can be audited without a fitted formula.
        script, tail = "cluster_c3.py", (*source, *output, *(() if preflight and not formula_file.is_file() else formula))
        required = () if preflight else (formula_file,)
    elif stage == "lesion":
        script, tail = "cluster_lesion.py", ("--cluster-dir", cluster, *output)
        required = (cluster / "subtyping_manifest.json",)
    elif stage == "spatial_projection":
        script, tail = "spatial_fixed8.py", ("project", *formula, *project, *output)
        required, preflight_flag = (formula_file,), "--audit"
    elif stage == "spatial_null":
        script, tail = "spatial_fixed8.py", ("null", *formula, *project, *output,
            "--model-inputs", spatial_inputs, "--observed-effects", pc1, "--projection-map", projection_map,
            "--jobs", args.jobs, "--permutations", args.permutations)
        required, preflight_flag = (formula_file, spatial_inputs, pc1, projection_map), "--audit"
    elif stage == "spatial_gb2":
        gb2 = args.out_dir / "gb2"
        script, tail = "spatial_gb2.py", (*formula, *project, *output, "--validation-dir", gb2,
                        "--projection-map", projection_map, "--jobs", args.jobs, "--permutations", args.permutations)
        required = (formula_file, projection_map, gb2 / "gb2_validation_manifest.json", gb2 / "gb2_pc1_mrs_ordinal.csv")
        preflight_flag = "--audit"
    else:
        script, tail = "incremental_run.py", (*source, *project, *output, "--jobs", args.jobs,
                                             "--repeats", args.cv_repeats, "--bootstrap", args.cv_bootstrap)
    flags = (preflight_flag,) if preflight else ()
    return [str(item) for item in (sys.executable, "-Bu", HERE / script, *tail, *options, *flags)], required


def atomic_json(path, value):
    scratch = path.with_suffix(".tmp")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


@contextmanager
def output_lock(out):
    with (out / ".pipeline.lock").open("a+b") as handle:
        handle.seek(0, 2)
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute_command(command, log):
    with log.open("w", encoding="utf-8") as stream:
        stream.write(shlex.join(command) + "\n\n")
        stream.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "MPLBACKEND": "Agg"}
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env).returncode


def preflight(args, stages, config):
    audit = args.out_dir / "preflight" / stamp()
    audit.mkdir(parents=True, exist_ok=False)
    report = {}
    for stage in stages:
        command, dependencies = build_stage(args, stage, audit / stage, config.get(stage, []), preflight=True)
        missing = [str(path) for path in dependencies if not path.is_file()]
        if missing:
            report[stage] = dict(status="deferred", missing_prerequisites=missing)
            print(f"{stage}: deferred until upstream results exist.", flush=True)
        else:
            log = audit / f"{stage}.log"
            print(f"{stage}: checking inputs ({log})", flush=True)
            status = execute_command(command, log)
            report[stage] = dict(status="checked" if status == 0 else "failed", returncode=status, log=str(log))
        atomic_json(audit / "preflight_status.json", report)
    return 2 if any(state["status"] == "failed" for state in report.values()) else 0


def artifacts(stage, directory, permutations):
    paths = [directory / item for item in OUTPUTS[stage]]
    if stage == "full_pca":
        paths.append(directory / "spatial_inputs.csv")
    if stage in SPATIAL_NULL_STAGES:
        paths.extend(directory / f"perm_{permutations}" / name for name in ("completed.json", "spatial_results.csv"))
    return paths


def execute(args, stages, config):
    out = args.out_dir
    status_file = out / "pipeline_status.json"
    plan = [str(args.project_root), str(args.source_run)]
    if status_file.exists():
        if not args.resume:
            raise ValueError("Output already has a pipeline record; use --resume or a different --out-dir.")
        state = json.loads(status_file.read_text(encoding="utf-8"))
        if state["inputs"] != plan:
            raise ValueError("The existing pipeline used a different project root or source run.")
    else:
        state = {"inputs": plan, "stages": {}}
    entries = state["stages"]
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    for stage in stages:
        destination = out / stage
        command, dependencies = build_stage(args, stage, destination, config.get(stage, []))
        previous = entries.get(stage)
        if previous and previous["command"][2:] != command[2:]:
            raise ValueError(f"{stage}: arguments differ from the recorded plan. Use a new --out-dir.")
        if previous and previous["status"] == "complete":
            if not all(path.is_file() for path in artifacts(stage, destination, args.permutations)):
                raise ValueError(f"{stage}: a previously completed output is missing.")
            print(f"{stage}: already complete.", flush=True)
            continue
        if any(not path.is_file() for path in dependencies):
            absent = [str(path) for path in dependencies if not path.is_file()]
            raise FileNotFoundError(f"{stage}: run its upstream stages first. Missing {absent}")
        actual_command = command.copy()
        if destination.exists() and not previous:
            raise ValueError(f"{destination} already exists without a pipeline record.")
        if destination.exists() and stage not in REUSABLE:
            previous_output = out / "previous_attempts"
            previous_output.mkdir(exist_ok=True)
            destination.rename(previous_output / f"{stage}_{stamp()}")
        if destination.exists() and stage == "incremental":
            actual_command.append("--resume")
        log = logs / f"{stage}_{stamp()}.log"
        entries[stage] = {"status": "running", "command": command, "log": str(log)}
        atomic_json(status_file, state)
        print(f"{stage}: running ({log})", flush=True)
        status = execute_command(actual_command, log)
        success = status == 0 and all(path.is_file() for path in artifacts(stage, destination, args.permutations))
        entries[stage].update(status="complete" if success else "failed", returncode=status)
        atomic_json(status_file, state)
        if not success:
            print(f"{stage}: failed or missing expected outputs. See {log}", file=sys.stderr)
            return 2
    return 0


def main():
    args = arguments()
    requested = set(args.stage or DEFAULT_STAGES)
    if args.include_gb2_spatial:
        requested.add("spatial_gb2")
    stages = [stage for stage in STAGES if stage in requested]
    config = read_config(args.config)
    if args.dry_run:
        for stage in stages:
            command, _ = build_stage(args, stage, args.out_dir / stage, config.get(stage, []))
            print(shlex.join(command))
        return 0
    os.umask(0o077)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with output_lock(args.out_dir):
        if args.check_only:
            return preflight(args, stages, config)
        return execute(args, stages, config)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError) as exc:
        print(f"C3 fixed-eight pipeline: {exc}", file=sys.stderr)
        sys.exit(2)
