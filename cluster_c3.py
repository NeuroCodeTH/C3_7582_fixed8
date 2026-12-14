#!/usr/bin/env python3
"""Cluster the eight original ABS FDC–NT features and conditionally compare mRS."""

from __future__ import annotations

import argparse
from importlib import import_module
import os
from pathlib import Path
import sys

from cluster_support import add_code_path


TAGS = ("m3", "m6", "m12")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="Successful original C3 7582 run.")
    parser.add_argument("--formula", type=Path, help="Pooled ABS fixed-eight formula CSV. Required for fitting.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cv-code-dir", type=Path)
    parser.add_argument("--subtyping-code-dir", type=Path)
    parser.add_argument("--pipeline-status", type=Path, help="Explicit successful script-34 pipeline_status.json.")
    parser.add_argument("--feature-csv", type=Path, help="Optional patient-level ABS features for expanded coverage.")
    parser.add_argument("--feature-id-col", help="ID field in --feature-csv.")
    parser.add_argument("--kmax", type=int, default=6)
    parser.add_argument("--min-cluster-fraction", type=float, default=0.05)
    parser.add_argument("--resamples", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261213)
    parser.add_argument("--skip-gmm", action="store_true")
    parser.add_argument("--check-only", action="store_true", help="Audit inputs and coverage without fitting.")
    args = parser.parse_args(argv)
    if args.feature_id_col and not args.feature_csv:
        parser.error("--feature-id-col requires --feature-csv.")
    if not args.check_only and not args.formula:
        parser.error("--formula is required for fitting.")
    args.k = None
    return args


def fixed8_features(path, old_manifest, pd):
    excluded = "5ht4_sb20_hc59_beliveau"
    old_features = list(old_manifest["features"])
    if len(set(old_features)) != 9 or excluded not in old_features:
        raise ValueError("The archived C3 nine-map specification is invalid.")
    planned = [feature for feature in old_features if feature != excluded]
    if path is None:
        return planned
    path = path.expanduser().resolve(strict=True)
    formula = pd.read_csv(path, encoding="utf-8-sig")
    required = {"feature", "feature_order", "mode", "formula_scope"}
    if not required.issubset(formula):
        raise ValueError(f"Invalid pooled ABS formula, missing {sorted(required - set(formula))}: {path}")
    order = pd.to_numeric(formula["feature_order"], errors="raise")
    features = formula.assign(feature_order=order).sort_values("feature_order")["feature"].astype(str).str.lower().tolist()
    if (set(features) != set(planned) or len(features) != 8 or set(order) != set(range(1, 9))
            or not formula["mode"].astype(str).str.upper().eq("ABS").all()
            or not formula["formula_scope"].astype(str).str.lower().eq("pooled").all()):
        raise ValueError(f"Expected the pooled C3 ABS fixed-eight formula: {path}")
    return features


def load_inputs(args, source, helpers, core, pd):
    stages = helpers.completed_stages(source, args.pipeline_status)
    cv_stage, cv_status = stages["cv"]
    pca_stage, pca_status = stages["full_pca"]
    cv, pca = helpers.parse_stage_inputs(cv_stage, pca_stage)
    new_ids, digests = helpers.verify_snapshot(source, cv, 7582)
    old_manifest_path = Path(pca_stage["output"]).resolve(strict=True) / "analysis_manifest.json"
    old_manifest = helpers.read_json(old_manifest_path)
    features = fixed8_features(args.formula, old_manifest, pd)
    upstream = core.get_upstream()
    model = upstream["06"]
    covariates = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc", "mean_sdc"]
    if covariates != old_manifest["covariates"]:
        raise ValueError("The archived C3 covariate specification differs from the current C3 model.")
    roster = helpers.cv_inputs._read_patients(Path(cv.clinical_csv1), "C3 clinical snapshot", cv.clinical_id_col, model)
    clinical_ids = pd.Index(roster[cv.clinical_id_col], dtype="string", name="id")
    if len(clinical_ids) != 7582 or not new_ids.issubset(clinical_ids):
        raise ValueError("The clinical roster or newly added C3 IDs differ from the 7582 snapshot.")
    mean_sdc, sdc_info = helpers.load_mean_sdc(pca, old_manifest, model)
    visits = core.load_inputs(cv, upstream)
    for tag in TAGS:
        visits[tag] = visits[tag].join(mean_sdc, validate="one_to_one")
    matrix, feature_audit = helpers.load_feature_table(args, source, features, visits, model)
    inside = matrix.index.intersection(clinical_ids, sort=False)
    feature_audit.update(n_feature_file_rows=len(matrix), n_feature_ids_outside_c3=len(matrix) - len(inside))
    formula = args.formula.expanduser().resolve(strict=True) if args.formula else None
    provenance = {
        "source_run": str(source), "cv_pipeline_status": str(cv_status), "pca_pipeline_status": str(pca_status),
        "source_pca_manifest": str(old_manifest_path), "prepared_sha256": digests, "mean_sdc": sdc_info,
        "features": features, "covariates": covariates, "feature_source": feature_audit,
        "fixed8_formula": str(formula) if formula else None,
        "fixed8_formula_sha256": helpers.file_hash(formula) if formula else None,
    }
    return matrix.loc[inside], visits, clinical_ids, new_ids, provenance


def analyze_selected(out, features, visits, new_ids, provenance, args, cluster_fit, mrs_fit):
    assignments, clustering = cluster_fit(features, args, out)
    if not assignments.index.equals(features.index):
        raise ValueError("Cluster assignment IDs differ from the audited 8-map feature roster.")
    assignments = assignments.assign(new_subject=assignments.index.isin(new_ids))
    assignments.rename_axis("id").reset_index().to_csv(out / "cluster_membership.csv", index=False)
    if clustering["selected_k"] != 2:
        return clustering, {"status": "skipped", "reason": "selected_k_is_not_two"}

    covariates = provenance["covariates"]
    m3 = visits["m3"]
    m3_eligible = m3["m3_mrs"].isin(range(7)) & m3[covariates].notna().all(axis=1) & m3[features.columns].notna().all(axis=1)
    m3_assignments = assignments.loc[assignments.index.isin(m3.index[m3_eligible])]
    m3_assignments.rename_axis("id").reset_index().to_csv(out / "cluster_membership_m3.csv", index=False)
    return clustering, {"status": "complete", "n_m3_eligible": len(m3_assignments),
                        "comparisons": mrs_fit(visits, assignments, out, covariates)}


def run(args):
    os.umask(0o077)
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    os.environ.setdefault("MPLBACKEND", "Agg")
    add_code_path("c3", ("08_run_repeated_cv.py", "cv_inputs.py", "cv_models.py", "c3_fixed9_atlas_inputs.py",
                         "upstream/06_compare_pca_ordinal_models.py"), args.cv_code_dir)
    add_code_path("subtyping", ("run_c3_fdnt_subtyping.py", "c3_subtype_inputs.py", "c3_subtype_cluster.py",
                                "c3_subtype_stats.py"), args.subtyping_code_dir)
    import pandas as pd
    from c3_subtype_cluster import fit_clusters
    from c3_subtype_stats import analyze_mrs
    import c3_subtype_inputs as helpers
    import run_c3_fdnt_subtyping as legacy

    core = import_module("08_run_repeated_cv")
    source = args.source_run.expanduser().resolve(strict=True)
    features, visits, clinical_ids, new_ids, provenance = load_inputs(args, source, helpers, core, pd)
    usable, provenance = legacy.audit_inputs(features, visits, clinical_ids, new_ids, provenance)
    if args.check_only:
        return 0

    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out / "subtyping_manifest.json"
    manifest = {"status": "started", "source_run": str(source), "inputs": provenance,
                "options": vars(args)}
    legacy.write_manifest(manifest_path, manifest)
    try:
        manifest["clustering"], manifest["mrs"] = analyze_selected(
            out, usable, visits, new_ids, provenance, args, fit_clusters, analyze_mrs,
        )
        manifest["status"] = "complete"
    except Exception as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        legacy.write_manifest(manifest_path, manifest)
    print(f"Selected K={manifest['clustering']['selected_k']}; mRS: {manifest['mrs']['status']}")
    return 0


def main():
    try:
        return run(parse_args())
    except (OSError, ImportError, KeyError, ValueError) as exc:
        print(f"C3 fixed-eight subtyping: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    sys.exit(main())
