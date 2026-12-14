"""Compare MNI lesion prevalence in a completed C3 FDC–NT K=2 assignment."""
import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import nibabel as nib
import numpy as np
import pandas as pd
import scipy

from c3_lesion_groups_io import accumulate_masks, match_masks, stratified_counts
from c3_lesion_groups_stats import adjust_pvalues, cmh_volume, fisher_exact_voxels, volume_strata


DEFAULT_LESION_DIR = Path("/data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm")
INTEGER_TEXT = re.compile(r"[0-9]+(?:\.0+)?")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--subtyping-run", type=Path, help="Completed FDNT_subtyping/run_* directory.")
    source.add_argument("--cluster-csv", type=Path, help="Explicit K=2 cluster_membership.csv.")
    parser.add_argument("--id-col", default="id")
    parser.add_argument("--cluster-col", default="cluster")
    parser.add_argument("--lesion-dir", type=Path, action="append",
                        help=f"Search directory. Repeat in priority order. Default: {DEFAULT_LESION_DIR}")
    parser.add_argument("--out-dir", type=Path, help="New output directory. Existing directories are rejected.")
    parser.add_argument("--check-only", action="store_true", help="Check ID-to-filename matching only.")
    parser.add_argument("--allow-missing-masks", action="store_true",
                        help="Proceed after dropping unmatched or invalid masks. Review QC first.")
    parser.add_argument("--threshold", type=float,
                        help="Optional positive threshold instead of the default nonzero foreground rule.")
    parser.add_argument("--reference-nifti", type=Path,
                        help="Optional NIfTI defining the common MNI analysis grid.")
    parser.add_argument("--grid-policy", choices=("resample", "strict"), default="resample",
                        help="Align mismatch by nearest neighbor (default), or require identical grids.")
    parser.add_argument("--min-lesioned", type=int, default=20, help="Minimum pooled lesion count per test voxel.")
    parser.add_argument("--min-spared", type=int, default=20, help="Minimum pooled spared count per test voxel.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Cutoff for both corrected maps.")
    parser.add_argument("--volume-strata", type=int, default=10,
                        help="Target pooled lesion-volume quantile bins for CMH. Use 0 to skip.")
    parser.add_argument("--background", type=Path, help="Optional T1 in the same MNI space for plotting.")
    parser.add_argument("--cut-z", type=float, nargs="+", help="Optional axial slice positions in MNI mm.")
    args = parser.parse_args()
    if (args.threshold is not None and not 0 <= args.threshold < 1) or not 0 < args.alpha < 1:
        parser.error("Use 0 <= --threshold < 1 and 0 < --alpha < 1.")
    if min(args.min_lesioned, args.min_spared) < 1:
        parser.error("Both pooled coverage thresholds must be positive.")
    if args.volume_strata != 0 and args.volume_strata < 2:
        parser.error("--volume-strata must be zero or at least two.")
    if args.cut_z is not None and not np.isfinite(args.cut_z).all():
        parser.error("--cut-z must contain finite coordinates.")
    if args.id_col == args.cluster_col:
        parser.error("--id-col and --cluster-col must differ.")
    return args


def choose_membership(args):
    if args.cluster_csv:
        return args.cluster_csv.expanduser().resolve(strict=True), None, None
    run = args.subtyping_run.expanduser().resolve(strict=True)
    manifest = json.loads((run / "subtyping_manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Subtyping run is not marked complete: {run}")
    selected_k = manifest.get("clustering", {}).get("selected_k")
    if not isinstance(selected_k, int) or selected_k < 2:
        raise ValueError(f"No valid selected_k in {run / 'subtyping_manifest.json'}. Use --cluster-csv for a verified K=2 roster.")
    membership = run / "cluster_membership.csv" if selected_k == 2 else (
        run / "alternatives" / "k_02" / "cluster_membership.csv"
    )
    if not membership.is_file():
        raise FileNotFoundError(f"K=2 membership not found: {membership}. Run subtype analysis with --compare-k 2 or provide --cluster-csv.")
    return membership.resolve(strict=True), run, selected_k


def read_assignments(path, id_column, group_column):
    raw = path.read_bytes()
    reader = csv.reader(StringIO(raw.decode("utf-8-sig")))
    header = next(reader, [])
    for column in (id_column, group_column):
        if header.count(column) != 1:
            raise ValueError(f"Expected exactly one '{column}' column in {path}.")
    table = pd.read_csv(StringIO(raw.decode("utf-8-sig")), usecols=[id_column, group_column],
                        dtype=str, keep_default_na=False, skip_blank_lines=True)
    ids = table[id_column].str.strip()
    groups = table[group_column].str.strip()
    if not ids.str.fullmatch(INTEGER_TEXT).all():
        raise ValueError("Membership has an empty or nonintegral ID. Export IDs as full unrounded digits.")
    ids = ids.str.split(".", n=1, regex=False).str[0].str.lstrip("0")
    if (ids == "").any() or ids.duplicated().any():
        raise ValueError("Membership contains a zero ID or duplicated IDs after normalization.")
    if not groups.str.fullmatch(INTEGER_TEXT).all():
        raise ValueError("Membership cluster labels must be integers 1 and 2.")
    groups = groups.str.split(".", n=1, regex=False).str[0].str.lstrip("0")
    if set(groups) != {"1", "2"}:
        raise ValueError("Expected a K=2 membership table containing both cluster 1 and cluster 2.")
    assignments = pd.DataFrame({"cluster": groups.astype(int).to_numpy()},
                               index=pd.Index(ids, name="id"))
    return assignments, sha256(raw).hexdigest()


def write_manifest(out, manifest):
    pending = out / ".run_manifest.json.tmp"
    pending.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(out / "run_manifest.json")


def output_directory(args, membership, run):
    if args.out_dir:
        out = args.out_dir.expanduser().resolve()
    else:
        try:
            local_time = ZoneInfo("Asia/Shanghai")
        except ZoneInfoNotFoundError:
            local_time = timezone.utc
        stamp = datetime.now(local_time).strftime("%Y%m%d_%H%M%S_%f")
        kind = "check" if args.check_only else "run"
        base = run if run is not None else membership.parent
        out = base / "lesion_k02" / f"{kind}_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    return out


def group_summary(qc):
    rows = []
    for group in (1, 2):
        subset = qc.loc[qc["cluster"] == group]
        row = {"cluster": group, "assigned": len(subset)}
        row.update({str(key): int(n) for key, n in subset["status"].value_counts().items()})
        row.setdefault("missing", 0)
        row.setdefault("ambiguous", 0)
        if "lesion_volume_ml" in subset:
            row.setdefault("ok", 0)
            for status in ("empty_mask", "invalid_mask", "grid_mismatch", "outside_reference",
                           "empty_after_resampling"):
                row.setdefault(status, 0)
            included = subset.loc[subset["status"] == "ok"]
            row.update(included=len(included), excluded=len(subset) - len(included),
                       resampled_included=int(included["grid_action"].eq("resampled").sum()),
                       with_foreground_outside_reference=int(subset["outside_reference_voxels"].gt(0).sum()),
                       included_with_foreground_outside_reference=int(included["outside_reference_voxels"].gt(0).sum()))
            for column in ("lesion_volume_ml", "native_lesion_volume_ml"):
                for name, quantile in (("q25", 0.25), ("median", 0.5), ("q75", 0.75)):
                    row[f"{column}_{name}"] = float(included[column].quantile(quantile)) if len(included) else None
        else:
            row.setdefault("matched", 0)
        rows.append(row)
    return rows


def enforce_coverage(qc, wanted_status, allow_missing):
    excluded = qc["status"] != wanted_status
    if excluded.any() and not allow_missing:
        raise ValueError(f"{int(excluded.sum())} masks did not pass {wanted_status} QC. See the QC CSVs. "
                         "Resolve input issues or explicitly use --allow-missing-masks.")
    if qc.loc[~excluded, "cluster"].nunique() != 2:
        raise ValueError(f"Both groups must have masks with status '{wanted_status}'.")


def save_map(directory, stem, data, reference, dtype):
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_intent("none")
    array = np.asarray(data, dtype=dtype).reshape(reference.shape)
    image = reference.__class__(array, reference.affine, header=header)
    image.header.set_slope_inter(1, 0)
    nib.save(image, directory / f"{stem}.nii.gz")


def expand(values, tested_indices, total_voxels, dtype, fill=np.nan):
    grid = np.full(total_voxels, fill, dtype=dtype)
    grid[tested_indices] = values
    return grid


def save_comparison(directory, stem, reference, effect, values, indices, alpha, groups=None):
    total_voxels = effect.size
    tested = np.isfinite(values)
    coverage = expand(tested, indices, total_voxels, np.uint8, fill=0)
    save_map(directory, f"{stem}_test_mask", coverage, reference, np.uint8)
    save_map(directory, f"{stem}_diff_group2_minus_group1_pp", effect, reference, np.float32)
    save_map(directory, f"{stem}_p_raw", expand(values, indices, total_voxels, np.float64),
             reference, np.float64)
    plot_data = {"difference_pp": effect.reshape(reference.shape), "ns": groups}
    summary = {"tested_voxels": int(tested.sum())}
    for key, corrected in adjust_pvalues(values).items():
        grid = expand(corrected, indices, total_voxels, np.float64)
        save_map(directory, f"{stem}_{key}", grid, reference, np.float64)
        selected = grid <= alpha
        delta = np.where(selected, effect, np.nan)
        save_map(directory, f"{stem}_diff_significant_{key}_pp", delta, reference, np.float32)
        summary[key] = {"significant_voxels": int(selected.sum()),
                        "higher_group_1": int(np.count_nonzero(delta < 0)),
                        "higher_group_2": int(np.count_nonzero(delta > 0))}
        plot_data[key] = grid.reshape(reference.shape)
    return plot_data, summary


def run_analysis(args, out, manifest, matched):
    # Sparse cache lives beside the results only while volume-stratified counts are computed.
    with TemporaryDirectory(prefix=".lesion_cache_", dir=out) as temp:
        cache = Path(temp) / "voxels.u32" if args.volume_strata else None
        reference, counts, qc = accumulate_masks(
            matched, cache, threshold=args.threshold,
            reference_path=args.reference_nifti, grid_policy=args.grid_policy,
            progress=lambda number, total: print(f"Reading lesion mask {number:,}/{total:,}", flush=True),
        )
        qc.drop(columns=["cache_offset", "cache_length"]).to_csv(out / "lesion_qc.csv")
        manifest["group_summary"] = group_summary(qc)
        pd.DataFrame(manifest["group_summary"]).to_csv(out / "group_summary.csv", index=False)
        enforce_coverage(qc, "ok", args.allow_missing_masks)
        valid = qc.loc[qc["status"] == "ok"]
        groups = valid["cluster"].value_counts().reindex([1, 2]).to_numpy(dtype=np.int64)
        for row in manifest["group_summary"]:
            print(f"Group {row['cluster']}: {row['included']:,} usable, {row['resampled_included']:,} "
                  f"resampled, {row['included_with_foreground_outside_reference']:,} included masks "
                  "with foreground partly outside the reference", flush=True)
        manifest["reference"] = {"path": reference.get_filename(), "shape": list(reference.shape),
                                 "affine": reference.affine.tolist()}
        maps = out / "maps"
        maps.mkdir()
        prevalence = []
        for i in range(2):
            rate = (counts[i] / groups[i] * 100).astype(np.float32)
            prevalence.append(rate.reshape(reference.shape))
            save_map(maps, f"group{i + 1}_lesion_count", counts[i], reference, counts.dtype)
            save_map(maps, f"group{i + 1}_lesion_prevalence_pct", rate, reference, np.float32)
        pooled = counts.sum(axis=0, dtype=np.int32)
        eligible = (pooled >= args.min_lesioned) & (groups.sum() - pooled >= args.min_spared)
        indices = np.flatnonzero(eligible)
        difference = (prevalence[1] - prevalence[0]).ravel()
        print(f"Fisher test coverage: {len(indices):,} voxels", flush=True)
        fisher_p = fisher_exact_voxels(counts[:, indices], groups)
        main, manifest["fisher"] = save_comparison(maps, "fisher", reference, difference, fisher_p,
                                                   indices, args.alpha, groups=groups)
        adjusted = None
        manifest["cmh_volume"] = {"status": "disabled"}
        if args.volume_strata:
            volume_column = "native_lesion_volume_ml"
            strata, strata_table = volume_strata(valid, args.volume_strata, volume_column=volume_column)
            strata_table.to_csv(out / "volume_strata.csv", index=False)
            overlap = strata_table.loc[strata_table["overlap"]]
            cmh_status = {"strata": len(strata_table), "overlapping_strata": len(overlap),
                          "stratified_by": volume_column,
                          "overlap_n": [int(overlap[f"n_group{i}"].sum()) for i in (1, 2)]}
            if not len(indices) or not len(overlap):
                cmh_status["status"] = "no_test_voxels" if not len(indices) else "no_overlapping_strata"
            else:
                stratified, strata_ns = stratified_counts(valid, strata, indices, cache)
                result = cmh_volume(stratified, strata_ns)
                del stratified
                effect = expand(result["difference_pp"], indices, difference.size, np.float32)
                adjusted, stats = save_comparison(maps, "cmh_volume", reference, effect, result["p"],
                                                  indices, args.alpha)
                cmh_status.update(stats, status="complete" if result["test_eligible"].any() else "no_test_voxels")
            manifest["cmh_volume"] = cmh_status

    from c3_lesion_groups_plot import plot_group_results

    manifest["figures"] = plot_group_results(out, reference, prevalence, main, adjusted,
                                             background=args.background, cut_coords=args.cut_z,
                                             alpha=args.alpha)


def main():
    os.umask(0o077)
    args = parse_args()
    out = None
    manifest = {"status": "started"}
    try:
        membership, run, selected_k = choose_membership(args)
        assignments, digest = read_assignments(membership, args.id_col, args.cluster_col)
        folders = [p.expanduser().resolve(strict=True) for p in (args.lesion_dir or [DEFAULT_LESION_DIR])]
        if args.reference_nifti:
            args.reference_nifti = args.reference_nifti.expanduser().resolve(strict=True)
        if args.background and not args.check_only:
            args.background = args.background.expanduser().resolve(strict=True)
            if len(nib.load(args.background).shape) != 3:
                raise ValueError("--background must be a 3D MNI-space NIfTI.")
        out = output_directory(args, membership, run)
        manifest.update(check_only=args.check_only, cluster_csv=str(membership),
                        cluster_csv_sha256=digest, subtyping_run=str(run) if run else None,
                        subtyping_selected_k=selected_k, compared_k=2, lesion_dirs=list(map(str, folders)),
                        alpha=args.alpha, min_lesioned=args.min_lesioned, min_spared=args.min_spared,
                        mask_binarization="nonzero" if args.threshold is None else "above_threshold",
                        grid_policy=args.grid_policy,
                        reference_nifti_requested=str(args.reference_nifti) if args.reference_nifti else None,
                        mask_threshold_strictly_above=args.threshold, volume_strata_requested=args.volume_strata,
                        allow_missing_masks=args.allow_missing_masks, contrast="group2 minus group1",
                        software={"python": sys.version.split()[0], "nibabel": nib.__version__,
                                  "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__})
        write_manifest(out, manifest)
        print(f"K=2 membership: {membership}\nOutput: {out}", flush=True)
        matched = match_masks(assignments, folders)
        matched.to_csv(out / "lesion_match_qc.csv")
        manifest["match_summary"] = group_summary(matched)
        print(pd.DataFrame(manifest["match_summary"]).fillna(0).to_string(index=False), flush=True)
        enforce_coverage(matched, "matched", args.allow_missing_masks)
        if not args.check_only:
            run_analysis(args, out, manifest, matched)
        manifest["status"] = "matched_only" if args.check_only else "complete"
        write_manifest(out, manifest)
        print(f"{manifest['status']}: {out / 'run_manifest.json'}", flush=True)
        return 0
    except Exception as exc:
        if out is not None:
            manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            try:
                write_manifest(out, manifest)
            except OSError as write_error:
                print(f"Cannot write failure manifest: {write_error}", file=sys.stderr)
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
