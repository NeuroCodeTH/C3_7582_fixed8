#!/usr/bin/env python3
"""Compare lesion distributions only for the primary K=2 C3 solution."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cluster_support import add_code_path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-dir", type=Path, required=True, help="Completed cluster_c3.py output.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--lesion-code-dir", type=Path)
    parser.add_argument("--cohort", choices=("pooled", "m3"), default="pooled",
                        help="Compare all clustered patients or the complete 3-month model sample.")
    parser.add_argument("--lesion-dir", type=Path, action="append", help="Repeat to supply several mask folders.")
    parser.add_argument("--reference-nifti", type=Path)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--allow-missing-masks", action="store_true")
    parser.add_argument("--grid-policy", choices=("resample", "strict"), default="resample")
    parser.add_argument("--min-lesioned", type=int, default=20)
    parser.add_argument("--min-spared", type=int, default=20)
    parser.add_argument("--volume-strata", type=int, default=10)
    parser.add_argument("--check-only", action="store_true", help="Verify ID-to-mask matching in a temporary directory.")
    return parser.parse_args(argv)


def run(args):
    os.umask(0o077)
    cluster = args.cluster_dir.expanduser().resolve(strict=True)
    manifest_path = cluster / "subtyping_manifest.json"
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw.decode("utf-8-sig"))
    selected_k = manifest.get("clustering", {}).get("selected_k")
    if manifest.get("status") != "complete" or type(selected_k) is not int or selected_k < 2:
        raise ValueError(f"A complete primary C3 clustering result is required: {manifest_path}")
    if len(set(manifest.get("inputs", {}).get("features", []))) != 8:
        raise ValueError(f"The primary C3 clustering must use eight features: {manifest_path}")

    out = args.out_dir.expanduser().resolve()
    if selected_k != 2:
        skipped = {"status": "skipped", "reason": "selected_k_is_not_two", "selected_k": selected_k,
                   "cluster_manifest": str(manifest_path), "cluster_manifest_sha256": sha256(raw).hexdigest(),
                   "cohort": args.cohort}
        if not args.check_only:
            out.mkdir(parents=True, exist_ok=False)
            (out / "run_manifest.json").write_text(json.dumps(skipped, indent=2) + "\n", encoding="utf-8")
        print(f"Lesion comparison skipped because primary K={selected_k}.")
        return 0

    support = add_code_path("lesion", ("run_c3_lesion_group_comparison.py", "c3_lesion_groups_io.py",
                                      "c3_lesion_groups_stats.py", "c3_lesion_groups_plot.py"), args.lesion_code_dir)
    basename = "cluster_membership_m3.csv" if args.cohort == "m3" else "cluster_membership.csv"
    membership = (cluster / basename).resolve(strict=True)
    command = [sys.executable, "-Bu", str(support / "run_c3_lesion_group_comparison.py"),
               "--cluster-csv", str(membership), "--grid-policy", args.grid_policy,
               "--min-lesioned", str(args.min_lesioned), "--min-spared", str(args.min_spared),
               "--volume-strata", str(args.volume_strata)]
    for folder in args.lesion_dir or []:
        command.extend(("--lesion-dir", str(folder)))
    if args.reference_nifti is not None:
        command.extend(("--reference-nifti", str(args.reference_nifti)))
    if args.background is not None:
        command.extend(("--background", str(args.background)))
    if args.allow_missing_masks:
        command.append("--allow-missing-masks")
    if args.check_only:
        with TemporaryDirectory(prefix="c3_fixed8_lesion_check_") as directory:
            return subprocess.run([*command, "--check-only", "--out-dir", str(Path(directory) / "check")]).returncode
    returncode = subprocess.run([*command, "--out-dir", str(out)]).returncode
    if returncode == 0:
        lesion_manifest_path = out / "run_manifest.json"
        lesion_manifest = json.loads(lesion_manifest_path.read_text(encoding="utf-8-sig"))
        lesion_manifest.update(cohort=args.cohort, cluster_manifest=str(manifest_path),
                               cluster_manifest_sha256=sha256(raw).hexdigest(), subtyping_selected_k=selected_k)
        pending = lesion_manifest_path.with_suffix(".tmp")
        pending.write_text(json.dumps(lesion_manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
        pending.replace(lesion_manifest_path)
    return returncode


def main():
    try:
        return run(parse_args())
    except (OSError, ImportError, KeyError, ValueError) as exc:
        print(f"C3 fixed-eight lesion comparison: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
