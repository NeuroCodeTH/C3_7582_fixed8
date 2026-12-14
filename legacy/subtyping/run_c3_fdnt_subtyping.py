#!/usr/bin/env python3
"""Cluster C3 patient-level FDC–NT features and compare follow-up mRS by cluster."""
from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')

import numpy as np
import pandas as pd

from c3_subtype_cluster import fit_cluster_candidates
from c3_subtype_stats import _holm, analyze_mrs


HERE = Path(__file__).resolve().parent
SOURCE_RUN = Path('/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153')
CV_CODE_FILES = ('cv_inputs.py', 'cv_models.py', '08_run_repeated_cv.py', 'c3_fixed9_atlas_inputs.py',
                 'upstream/04_run_univariate_ordinal_regression.py',
                 'upstream/05_run_pca_on_significant_fdnt_features.py',
                 'upstream/06_compare_pca_ordinal_models.py')


def locate_cv_code(explicit):
    ancestors = list(HERE.parents)[:4]
    candidates = ((explicit.expanduser().resolve(),) if explicit else
                  (HERE, HERE.parent, *(path / 'fdc_nt_cv_sas' for path in ancestors)))
    for path in candidates:
        if all((path / name).is_file() for name in CV_CODE_FILES):
            return path
    if explicit:
        missing = [name for name in CV_CODE_FILES if not (candidates[0] / name).is_file()]
        raise FileNotFoundError(f'{candidates[0]} CV code files missing: {", ".join(missing)}')
    raise FileNotFoundError('CV helper files (including cv_inputs.py) are missing. '
                            'Extract all of C3_7582_FDNT_subtyping.zip, or use --cv-code-dir with the '
                            'complete C3_CV/fdc_nt_cv_sas directory.')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, default=SOURCE_RUN, help='Successful expanded C3 run directory.')
    parser.add_argument('--pipeline-status', type=Path, help='Explicit successful script-34 pipeline_status.json.')
    parser.add_argument('--cv-code-dir', type=Path, help='Directory containing the CV helpers and their pinned upstream scripts.')
    parser.add_argument('--expected-count', type=int, default=7582, help='Expected unique IDs in the C3 clinical roster.')
    parser.add_argument('--features', choices=('fixed9', 'all13'), default='fixed9')
    feature_input = parser.add_mutually_exclusive_group()
    feature_input.add_argument('--feature-csv', type=Path, help='Explicit patient-level FDC–NT Fisher Z CSV.')
    feature_input.add_argument('--analysis17-variant', choices=('within', 'volume', 'within_volume'),
                               help='Use one Analysis17 C3 patient_scores.csv instead of the standard ABS visits.')
    parser.add_argument('--feature-id-col', help='Patient ID header override for --feature-csv.')
    parser.add_argument('--analysis17-entry', choices=('fixed9', 'union13'), default='fixed9')
    parser.add_argument('--analysis17-stage', choices=('pilot', 'run', 'cv', 'spatial'), default='run')
    parser.add_argument('--analysis17-root', type=Path, help='Override the Analysis17 result directory.')
    parser.add_argument('--k', type=int, help='Prespecify K. Default selects the highest eligible silhouette.')
    parser.add_argument('--kmax', type=int, default=6)
    parser.add_argument('--compare-k', nargs='*', type=int, metavar='K',
                        help='Export memberships and mRS comparisons for specified K values. With no values, use all eligible K.')
    parser.add_argument('--min-cluster-fraction', type=float, default=0.05)
    parser.add_argument('--resamples', type=int, default=20)
    parser.add_argument('--seed', type=int, default=20261213)
    parser.add_argument('--skip-gmm', action='store_true', help='Skip the supplemental K=1..Kmax GMM BIC diagnostic.')
    parser.add_argument('--out-dir', type=Path, help='New result folder. Defaults to a timestamped folder in the source run.')
    parser.add_argument('--check-only', action='store_true', help='Audit inputs and eligible subjects without fitting or writing results.')
    args = parser.parse_args()
    if args.expected_count < 1 or args.kmax < 2 or (args.k is not None and not 2 <= args.k <= args.kmax):
        parser.error('Require --expected-count >= 1 and 2 <= --k <= --kmax when K is prespecified.')
    if args.resamples < 0 or not 0 <= args.seed < 2**32 or not 0 < args.min_cluster_fraction < 0.5:
        parser.error('Check --resamples, --seed, and --min-cluster-fraction.')
    if args.compare_k and (len(set(args.compare_k)) != len(args.compare_k) or
                           any(not 2 <= k <= args.kmax for k in args.compare_k)):
        parser.error('--compare-k requires distinct K values between 2 and --kmax.')
    if args.feature_id_col and not args.feature_csv:
        parser.error('--feature-id-col requires --feature-csv.')
    if args.analysis17_root and not args.analysis17_variant:
        parser.error('--analysis17-root requires --analysis17-variant.')
    return args


def audit_inputs(features, visits, clinical_ids, new_ids, details):
    if not features.index.is_unique or not features.index.isin(clinical_ids).all():
        raise ValueError('Feature rows must have unique patient IDs from the archived clinical roster.')
    complete = np.isfinite(features.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
    usable = features.loc[complete].sort_index()
    present_new = int(features.index.isin(new_ids).sum())
    complete_new = int(usable.index.isin(new_ids).sum())
    visit_counts = {}
    for tag, frame in visits.items():
        valid = frame[f'{tag}_mrs'].isin(range(7))
        has_features = frame.index.isin(usable.index)
        visit_counts[tag] = {
            'n_valid_mrs': int(valid.sum()),
            'n_valid_mrs_and_cluster_features': int((valid & has_features).sum()),
            'n_new_valid_mrs_and_cluster_features': int((valid & has_features & frame.index.isin(new_ids)).sum()),
        }
    details = {**details, 'cluster_coverage': {
        'n_clinical': len(clinical_ids), 'n_clinical_new': len(new_ids), 'n_matched_feature_ids': len(features),
        'n_complete_features': len(usable), 'n_ids_missing_features': len(clinical_ids) - len(features),
        'n_incomplete_feature_rows': len(features) - len(usable), 'n_matched_feature_ids_new': present_new,
        'n_complete_features_new': complete_new, 'mrs_coverage': visit_counts,
    }}
    print(f"Feature source: {details['feature_source']}", flush=True)
    print(f'Clinical N={len(clinical_ids)}, matched features={len(features)}, complete features={len(usable)}, '
          f'new subjects with complete features={complete_new}/{len(new_ids)}', flush=True)
    for tag, row in visit_counts.items():
        print(f'{tag}: valid mRS and complete features={row["n_valid_mrs_and_cluster_features"]}, '
              f'new={row["n_new_valid_mrs_and_cluster_features"]}', flush=True)
    if usable.empty or (new_ids and complete_new == 0):
        raise ValueError('Chosen feature source has no usable rows for the newly added C3 subjects.')
    return usable, details


def write_manifest(path, manifest):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False, default=str) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def save_assignment_results(out, features, visits, assignments, new_ids, covariates):
    if not assignments.index.equals(features.index):
        raise ValueError('Cluster assignment IDs differ from the ordered feature roster.')
    result = assignments.assign(new_subject=assignments.index.isin(new_ids))
    result.rename_axis('id').reset_index().to_csv(out / 'cluster_membership.csv', index=False, encoding='utf-8-sig')
    return analyze_mrs(visits, result, out, covariates)


def summarize_mrs_across_k(out, directories, clustering):
    metrics = pd.read_csv(out / 'cluster_kmeans_metrics.csv')
    paths = {k: folder.relative_to(out).as_posix() for k, folder in directories.items()}
    metrics['mrs_output_subdir'] = metrics.k.map(paths)
    skipped = {int(k): reason for k, reason in clustering['skipped_comparison_k'].items()}
    metrics['mrs_comparison_status'] = metrics.k.map(skipped).fillna('not_requested')
    metrics.loc[metrics['mrs_output_subdir'].notna(), 'mrs_comparison_status'] = 'exported'
    metrics.to_csv(out / 'k_comparison_index.csv', index=False, encoding='utf-8-sig')

    rows = []
    for k, folder in sorted(directories.items()):
        rank_test = pd.read_csv(folder / 'mrs_unadjusted_global.csv').assign(model='unadjusted')
        rank_test = rank_test.rename(columns={'n': 'n_cases', 'h_statistic': 'statistic'})
        ordinal = pd.read_csv(folder / 'mrs_ordinal_global.csv').assign(test='ordinal_likelihood_ratio')
        ordinal = ordinal.rename(columns={'n_complete': 'n_cases', 'lrt_chi2': 'statistic'})
        columns = ['timepoint', 'model', 'test', 'n_cases', 'statistic', 'df', 'p_value', 'p_holm', 'status', 'reason']
        rows.append(pd.concat([rank_test[columns], ordinal[columns]], ignore_index=True)
                    .assign(k=k, selected_for_primary=(k == clustering['selected_k'])))
    comparison = pd.concat(rows, ignore_index=True).rename(columns={'p_holm': 'p_holm_within_k'})
    comparison = _holm(comparison, ('model',)).rename(columns={'p_holm': 'p_holm_across_k_and_visits'})
    identifiers = ['k', 'selected_for_primary', 'timepoint', 'model']
    ordered = [*identifiers, *[column for column in comparison if column not in identifiers]]
    comparison[ordered].to_csv(out / 'mrs_global_across_k.csv', index=False, encoding='utf-8-sig')


def run(args):
    os.umask(0o077)
    cv_code = locate_cv_code(args.cv_code_dir)
    sys.path.insert(0, str(cv_code))
    from c3_subtype_inputs import load_inputs

    print(f'CV helper directory: {cv_code}', flush=True)
    features, visits, clinical_ids, new_ids, provenance = load_inputs(args)
    features, provenance = audit_inputs(features, visits, clinical_ids, new_ids, provenance)
    if args.check_only:
        print('Input audit complete.', flush=True)
        return 0

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    default_out = args.source_run.expanduser().resolve() / 'FDNT_subtyping' / f'run_{stamp}'
    out = (args.out_dir or default_out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest_path = out / 'subtyping_manifest.json'
    manifest = {'status': 'started', 'source_run': str(args.source_run.expanduser().resolve()),
                'cv_helper_directory': str(cv_code),
                'options': vars(args), 'inputs': provenance,
                'packages': {name: version(name) for name in ('numpy', 'scipy', 'pandas', 'scikit-learn', 'statsmodels')}}
    write_manifest(manifest_path, manifest)
    print(f'Output directory: {out}', flush=True)
    try:
        assignments, clustering, alternatives = fit_cluster_candidates(features, args, out, args.compare_k)
        manifest['clustering'] = clustering
        write_manifest(manifest_path, manifest)
        print(f'Cluster results: {clustering}', flush=True)
        covariates = provenance['covariates']
        manifest['mrs'] = save_assignment_results(out, features, visits, assignments, new_ids, covariates)
        if args.compare_k is not None:
            selected_k = clustering['selected_k']
            directories = {selected_k: out}
            manifest['mrs_by_k'] = {selected_k: manifest['mrs']}
            for k, candidate in sorted(alternatives.items()):
                folder = out / 'alternatives' / f'k_{k:02d}'
                print(f'Comparing follow-up mRS for K={k}: {folder}', flush=True)
                manifest['mrs_by_k'][k] = save_assignment_results(folder, features, visits, candidate, new_ids, covariates)
                directories[k] = folder
                write_manifest(manifest_path, manifest)
            summarize_mrs_across_k(out, directories, clustering)
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest.update(status='failed', error=str(exc))
        write_manifest(manifest_path, manifest)
        raise
    write_manifest(manifest_path, manifest)
    print(f'Completed: {manifest_path}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args()))
    except (OSError, ImportError, KeyError, ValueError) as exc:
        print(f'C3 FDC–NT subtyping: {exc}', file=sys.stderr, flush=True)
        sys.exit(2)
