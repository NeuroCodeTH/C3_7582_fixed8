#!/usr/bin/env python3
"""Compare FDC–NT and SDC–NT with fixed 9- and 13-map panels in expanded C3."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
SOURCE_RUN = Path('/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153')
SDC_DIR = Path('/data02/linzhenzong/GB2/Pan-neuro/C3/C3_SDC_NT/4S156')
TAGS = ('m3', 'm6', 'm12')
PANELS = ('fixed9', 'all13')

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run', type=Path, default=SOURCE_RUN)
    p.add_argument('--pipeline-status', type=Path, help='Successful source-run pipeline_status.json, if needed.')
    p.add_argument('--expected-count', type=int, default=7582)
    p.add_argument('--panel', choices=('both', *PANELS), default='both')
    p.add_argument('--common-13-sample', action='store_true', help='Also require both 13-map panels for the 9-map comparison.')
    p.add_argument('--sdc-nt-csv', type=Path, default=SDC_DIR/'SDC_NT_FisherZ_4S156.csv')
    p.add_argument('--sdc-id-col')
    p.add_argument('--sdc-map', action='append', default=[], metavar='TARGET=SOURCE')
    p.add_argument('--sdc-roi-csv', type=Path, help='Verified patient-by-ROI SDC input for missing templates.')
    p.add_argument('--pet-roi-csv', type=Path, help='Matched 4S156 PET-by-ROI input for missing templates.')
    p.add_argument('--sdc-roi-id-col')
    p.add_argument('--pet-roi-col')
    p.add_argument('--pet-map', action='append', default=[], metavar='TARGET=SOURCE')
    p.add_argument('--repeats', type=int, choices=range(1, 21), metavar='1–20', default=20)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--bootstrap-seed', type=int, default=20261213)
    p.add_argument('--out-dir', type=Path)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    if a.jobs < 1 or a.expected_count < 1 or a.bootstrap < 0 or a.bootstrap_seed < 0:
        p.error('Invalid jobs, expected count or bootstrap settings.')
    if a.resume and (a.out_dir is None or a.check_only):
        p.error('--resume needs the original --out-dir and a fit run.')
    if bool(a.sdc_roi_csv) != bool(a.pet_roi_csv):
        p.error('Supply both ROI CSVs when overriding the reconstruction inputs.')
    if a.common_13_sample and a.panel == 'all13':
        p.error('--common-13-sample is for fixed9 or both.')
    return a


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def bind_snapshot(a, out, engine):
    sys.path.insert(0, str(HERE/'analysis17'))
    from s17_7582_c3 import load_shared_c3

    core = engine.CORE
    upstream = core.get_upstream()
    model = upstream['06']
    source_tools = SimpleNamespace(
        require=require, sha=core.sha256, readj=read_json,
        save=lambda df, p: core.write_csv(p, df), dumpj=core.write_json,
        m=SimpleNamespace(C3_COV=[*model.clinical_candidate_covariates, 'cst_load(%)', 'mean_fdc', 'mean_sdc'],
                          _c3_regression=lambda: (model,)),
    )
    snapshot = load_shared_c3(source_tools, out, {'run_dir': a.source_run, 'status_path': a.pipeline_status,
                                                 'expected_count': a.expected_count})
    archive = snapshot['folds'].loc[lambda frame: frame['repeat'].le(a.repeats)]
    split = archive.pivot(index='id', columns='repeat', values='fold')
    return snapshot, split


def load_sdc(a, features):
    from c3_sdc_nt_panel import load_panel

    path = a.sdc_nt_csv.expanduser().resolve(strict=True)
    options = dict(id_col=a.sdc_id_col, column_map=a.sdc_map)
    table, audit = load_panel(path, features, **options)
    if not audit['missing_features']:
        return table, audit
    raw = (a.sdc_roi_csv or path.parent/'SDC_mean_matrix_4S156.csv').expanduser()
    pet = (a.pet_roi_csv or path.parent/'NT_receptor_matrix_4S156.csv').expanduser()
    if (raw.is_file() and pet.is_file()) or a.sdc_roi_csv is not None:
        try:
            return load_panel(path, features, **options, sdc_roi_csv=raw, pet_roi_csv=pet,
                              sdc_roi_id_col=a.sdc_roi_id_col, pet_roi_col=a.pet_roi_col,
                              pet_column_map=a.pet_map)
        except (OSError, ValueError) as exc:
            audit['reconstruction_error'] = str(exc)
    audit['reconstruction_paths_checked'] = [str(raw), str(pet)]
    return table, audit


def paired_inputs(snapshot, sdc, features, eligibility_features, split):
    import pandas as pd

    data, counts = {}, []
    covariates = snapshot['cov']
    new = snapshot['new_ids']
    for tag in TAGS:
        frame = snapshot['frames'][tag]
        y = f'{tag}_mrs'
        sdc_visit = sdc.reindex(frame.index)
        valid = frame[y].isin(range(7))
        baseline = frame[covariates].notna().all(axis=1) & valid
        fdc_complete = frame[list(eligibility_features)].notna().all(axis=1)
        sdc_complete = sdc_visit[list(eligibility_features)].notna().all(axis=1)
        pair = baseline & fdc_complete & sdc_complete
        added = frame.index.isin(new)
        ix = frame.index[pair]
        data[tag] = pd.concat([
            frame.loc[ix, [y, *covariates]],
            frame.loc[ix, list(features)].add_prefix('FDC__'),
            sdc_visit.loc[ix, list(features)].add_prefix('SDC__'),
        ], axis=1)
        folds = split.loc[ix]
        held_counts = [int(folds[repeat].eq(fold).sum()) for repeat in folds for fold in range(1, 6)]
        counts.append(dict(timepoint=tag, n_visit_roster=len(frame), n_new_visit_roster=int(added.sum()),
                           n_valid_mrs=int(valid.sum()), n_complete_baseline=int(baseline.sum()),
                           n_complete_fdc_panel=int((baseline & fdc_complete).sum()),
                           n_complete_sdc_panel=int((baseline & sdc_complete).sum()),
                           n_match_sdc_id=int((baseline & frame.index.isin(sdc.index)).sum()),
                           n_paired_model=len(ix), n_new_paired_model=int((pair & added).sum()),
                           n_baseline_excluded_for_panel=int((baseline & ~pair).sum()),
                           min_fold_train=len(ix)-max(held_counts), min_fold_test=min(held_counts),
                           n_mrs_levels=int(frame.loc[ix, y].nunique())))
    return data, pd.DataFrame(counts)


def persist_sdc_audit(core, path, audit):
    core.write_json(path, audit)
    if audit['missing_features']:
        absent = ', '.join(audit['missing_features'])
        print(f'SDC Fisher Z fields still missing: {absent}. See {path}', flush=True)
        if audit.get('reconstruction_error'):
            print(audit['reconstruction_error'], flush=True)


def sdc_binding(audit, required):
    binding = {key: audit[key] for key in ('path', 'sha256', 'id_column')}
    binding['columns'] = {key: audit['columns'][key] for key in required if key in audit['columns']}
    reconstruction = audit.get('roi_reconstruction')
    if reconstruction and any(reconstruction['n_values_filled'].get(key, 0) for key in required):
        binding['reconstruction'] = {key: reconstruction[key] for key in (
            'sdc_roi', 'pet_roi', 'method', 'min_roi_fraction', 'min_reference_per_map', 'agreement_atol_fisher_z')}
    return binding


def fit_checkpoints(a, engine, tasks, data, split, covariates, features, output):
    core = engine.CORE
    (output/'checkpoints').mkdir(exist_ok=True)
    pending = [key for key in tasks if not core.checkpoint_path(output, key).is_file()]
    already_finished = len(tasks) - len(pending)
    progress_path = output/'progress.json'
    core.write_json(progress_path, dict(total_folds=len(tasks), finished_folds=already_finished,
                                       status='fitting' if pending else 'folds_written'))
    print(f'{output.name}: pending {len(pending)}/{len(tasks)} folds', flush=True)
    worker_args = (data, split, covariates, {key: list(features) for key in tasks})

    def save_results(results):
        for i, (key, record) in enumerate(results, 1):
            core.write_json(core.checkpoint_path(output, key), record)
            if i == 1 or i % 5 == 0 or i == len(pending):
                core.write_json(progress_path, dict(total_folds=len(tasks), finished_folds=already_finished+i,
                                                   status='folds_written' if i == len(pending) else 'fitting'))
                print(f'{output.name}: {i}/{len(pending)} pending folds completed', flush=True)

    if pending and a.jobs == 1:
        engine.init_worker(*worker_args)
        save_results((key, engine.fit_fold(key)) for key in pending)
    elif pending:
        with ProcessPoolExecutor(max_workers=min(len(pending), a.jobs), initializer=engine.init_worker,
                                 initargs=worker_args) as pool:
            jobs = {pool.submit(engine.fit_fold, key): key for key in pending}
            save_results((jobs[job], job.result()) for job in as_completed(jobs))


def collect_checkpoints(engine, tasks, output):
    import pandas as pd

    tables = {key: [] for key in ('oof', 'diagnostics', 'pca', 'associations')}
    for key in tasks:
        record = read_json(engine.CORE.checkpoint_path(output, key))
        for name, chunks in tables.items():
            if record[name]:
                chunks.append(pd.DataFrame(record[name]))
    empty_assoc = [*engine.FOLD_KEYS, 'n_selected', 'n_train', 'n_test', 'n_test_complete_pair_inputs',
                   'model', 'component', 'beta_per_train_sd', 'or_per_train_sd', 'orientation_defined']
    combined = {name: pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
                for name, chunks in tables.items()}
    combined['associations'] = combined['associations'].reindex(columns=empty_assoc)
    return combined


def run_panel(a, engine, snapshot, split, sdc, sdc_meta, panel, features, required, out, audit_dir, binding):
    from c3_joint_reporting import write_panel_report
    from c3_joint_conditional import write_conditional_associations

    core = engine.CORE
    data, counts = paired_inputs(snapshot, sdc, features, required, split)
    core.write_csv(audit_dir/f'{panel}_sample_counts.csv', counts)
    print(counts.assign(panel=panel).to_string(index=False), flush=True)
    ready = counts['min_fold_train'].ge(20) & counts['min_fold_test'].gt(0) & counts['n_mrs_levels'].ge(2)
    if not ready.all():
        raise ValueError(f'{panel}: insufficient paired observations in {counts.loc[~ready, "timepoint"].tolist()}.')
    if a.check_only:
        return {'status': 'checked', 'output': str(audit_dir/f'{panel}_sample_counts.csv')}

    output = out/panel
    output.mkdir(exist_ok=True)
    manifest_path = output/'run_manifest.json'
    settings = dict(panel=panel, features=list(features), pairing_features=list(required), covariates=snapshot['cov'],
                    repeats=a.repeats, folds=5, bootstrap=a.bootstrap, seed=a.bootstrap_seed,
                    c3_source_run=str(a.source_run), c3_input_sha256=core.sha256(binding),
                    paired_frame_fingerprints={tag: core.fingerprint(frame) for tag, frame in data.items()},
                    sdc_nt=sdc_binding(sdc_meta, required), python=sys.version.split()[0],
                    packages={name: version(name) for name in ('numpy', 'pandas', 'scipy', 'statsmodels', 'scikit-learn')},
                    code={name: core.sha256(HERE/name) for name in [Path(__file__).name,
                         '16_cv_fdc_sdc_incremental.py', 'c3_sdc_nt_panel.py', 'c3_joint_reporting.py',
                         'c3_joint_conditional.py', 'cv_inputs.py', 'cv_models.py', '11_fold_effects_freeze9.py']})
    tasks = [(tag, repeat, fold) for repeat in split for fold in range(1, 6) for tag in TAGS]
    with core.output_lock(output):
        if manifest_path.is_file():
            prior = read_json(manifest_path)
            if not a.resume or prior['settings'] != settings:
                raise ValueError(f'{output}: use --resume with identical inputs and settings or a new output directory.')
        elif any(path.name != '.cv.lock' for path in output.iterdir()):
            raise ValueError(f'{output}: choose an empty panel output directory.')
        core.write_json(manifest_path, {'settings': settings, 'status': 'running'})
        core.write_csv(output/'sample_counts.csv', counts)
        fit_checkpoints(a, engine, tasks, data, split, snapshot['cov'], features, output)
        tables = collect_checkpoints(engine, tasks, output)
        for name, table in (('fold_pca', tables['pca']), ('fold_diagnostics', tables['diagnostics']),
                            ('fold_mrs_associations', tables['associations']), ('oof_predictions', tables['oof'])):
            core.write_csv(output/f'{name}.csv', table)
        reports = write_panel_report(engine, panel, tables['oof'], tables['diagnostics'], tables['associations'],
                                     counts, output, n_boot=a.bootstrap, seed=a.bootstrap_seed)
        try:
            associations = write_conditional_associations(engine, data, features, snapshot['cov'], output)
            conditional = {'rows_by_status': associations.status.value_counts().to_dict()}
        except (ValueError, RuntimeError, ArithmeticError) as exc:
            conditional = {'error': str(exc)}
            print(f'{panel} pooled conditional models: {exc}', flush=True)
        status = 'completed' if reports['primary_complete'] else 'incomplete_primary_coverage'
        core.write_json(manifest_path, {'settings': settings, 'status': status, 'conditional': conditional})
    return {'status': status, 'output': str(output)}


def run(a):
    from c3_joint_reporting import combine_panel_reports
    from c3_sdc_nt_panel import CANDIDATES, FIXED_NINE

    os.umask(0o077)
    engine = import_module('16_cv_fdc_sdc_incremental')
    core = engine.CORE
    a.source_run = a.source_run.expanduser().resolve()
    if a.out_dir is None and not a.source_run.is_dir():
        raise FileNotFoundError(f'C3 source run does not exist: {a.source_run}')
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out = (a.out_dir or a.source_run/'fdc_sdc_incremental'/f'run_{stamp}').expanduser().resolve()
    audit_dir = out/f'{"preflight" if a.check_only else "audit"}_{stamp}'
    audit_dir.mkdir(parents=True, exist_ok=False)
    selected = PANELS if a.panel == 'both' else (a.panel,)
    results_path = audit_dir/'pipeline_status.json'
    result = dict(source_run=str(a.source_run), output=str(out), check_only=a.check_only, status='loading_c3_inputs',
                  panels={panel: {'status': 'pending'} for panel in selected})
    core.write_json(results_path, result)
    print(f'Output directory: {out}\nRun status: {results_path}', flush=True)
    try:
        snapshot, split = bind_snapshot(a, audit_dir, engine)
        require(set(snapshot['features']) == set(CANDIDATES),
                'The C3 archive does not match the historical 13-map panel.')
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        result.update(status='input_error', error=str(exc))
        core.write_json(results_path, result)
        raise
    binding = audit_dir/'c3_7582_input_binding.json'
    panels = {'fixed9': tuple(FIXED_NINE), 'all13': tuple(snapshot['features'])}
    matrix13 = None
    source_error = None
    result['status'] = 'loading_sdc_inputs'
    core.write_json(results_path, result)
    if 'all13' in selected or a.common_13_sample:
        try:
            matrix13, audit13 = load_sdc(a, panels['all13'])
            persist_sdc_audit(core, audit_dir/'sdc_nt_all13.json', audit13)
        except (OSError, ValueError) as exc:
            source_error = str(exc)
            core.write_json(audit_dir/'sdc_nt_all13.json', {'error': source_error})
    result['status'] = 'checking_panels' if a.check_only else 'fitting_panels'
    written = {}
    for panel in selected:
        result['panels'][panel] = {'status': 'checking' if a.check_only else 'running'}
        core.write_json(results_path, result)
        features = panels[panel]
        required = panels['all13'] if a.common_13_sample else features
        try:
            if panel == 'all13' or a.common_13_sample:
                if matrix13 is None:
                    raise ValueError(source_error or 'No 13-map SDC source.')
                sdc, audit = matrix13, audit13
            elif matrix13 is not None and set(features) <= set(matrix13.columns):
                sdc, audit = matrix13, audit13
            else:
                sdc, audit = load_sdc(a, features)
            persist_sdc_audit(core, audit_dir/f'{panel}_input.json', audit)
            absent = [feature for feature in required if feature not in sdc]
            if absent:
                raise ValueError(f'{panel}: SDC Fisher Z is unavailable for {absent}. See its input audit.')
            state = run_panel(a, engine, snapshot, split, sdc, audit, panel, features, required, out, audit_dir, binding)
            if not a.check_only:
                written[panel] = Path(state['output'])
        except (OSError, ValueError, KeyError, RuntimeError) as exc:
            state = {'status': 'failed', 'error': str(exc)}
            print(f'{panel}: {exc}', file=sys.stderr, flush=True)
        result['panels'][panel] = state
        core.write_json(results_path, result)
    if written:
        for panel in PANELS:
            existing = out/panel/'run_manifest.json'
            if panel in written or not existing.is_file():
                continue
            manifest = read_json(existing)
            settings = manifest['settings']
            if (manifest['status'] in {'completed', 'incomplete_primary_coverage'}
                    and settings['c3_source_run'] == str(a.source_run) and settings['repeats'] == a.repeats):
                written[panel] = existing.parent
        combine_panel_reports({panel: written[panel] for panel in PANELS if panel in written}, out)
    ok = all(panel['status'] in {'checked', 'completed'} for panel in result['panels'].values())
    result['status'] = ('checked' if a.check_only else 'completed') if ok else 'incomplete'
    core.write_json(results_path, result)
    print(f'Run status: {results_path}', flush=True)
    return 0 if ok else 2


if __name__ == '__main__':
    try:
        sys.exit(run(parse_args()))
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        print(f'C3 FDC/SDC comparison: {exc}', file=sys.stderr)
        sys.exit(2)
