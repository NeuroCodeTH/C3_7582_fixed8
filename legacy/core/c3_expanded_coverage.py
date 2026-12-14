"""Aggregate coverage of newly added C3 patients in the actual analysis inputs."""
from __future__ import annotations

import argparse
from importlib import import_module
from pathlib import Path
import re


STAGES = {"cv", "full_pca", "directions", "modalities", "atlases"}


def _clinical_parser(core):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    core.add_input_args(parser)
    parser.add_argument("--no-baseline-sas", dest="baseline_sas", action="store_const", const=None)
    return parser


def _comparison_inputs(stage, arguments, reference, effects, model):
    shared = import_module("19_compare_three_nt_fixed9")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    if stage == "atlases":
        atlas = import_module("20_compare_atlas_fixed9")
        parser.add_argument("--fdc-root", type=Path, default=atlas.PROJECT / "C3/FDC_NT_ABS_POS_NEG")
        parser.add_argument("--sdc-root", type=Path, default=atlas.PROJECT / "C3/C3_SDC_NT")
        parser.add_argument("--mode", choices=("ABS", "SIGNED"), default="ABS")
        parser.add_argument("--native-156", action="store_true")
        parser.add_argument("--signed-min-rois", type=int, choices=range(3, 157), default=3)
        parser.add_argument("--baseline", choices=("original", "both-means"), default="original")
        args = parser.parse_args(arguments)
        manifest = {"atlas_inputs": {}}
        matrices, means, issues = atlas.read_atlases(args, reference, manifest)
        if issues:
            raise ValueError(" | ".join(issues))
        clinical_terms = [*model.clinical_candidate_covariates, "cst_load(%)"]
        adjustment_terms = ["mean_fdc"]
        if args.baseline == "both-means":
            adjustment_terms.append("mean_sdc")
        common_ids, model_inputs, _ = atlas.matched_samples(
            reference, matrices, means, clinical_terms, adjustment_terms, manifest)
        model_frames = {tag: model_inputs[atlas.ATLASES[0], tag] for tag in reference}
        return matrices, common_ids, model_frames

    if stage == "directions":
        directions = import_module("21_compare_fdc_directions_fixed9")
        directions.add_direction_input_args(parser)
        shared.add_baseline_args(parser)
        args = parser.parse_args(arguments)
        matrices = directions.read_directions(args, reference, {})
        adjusted, covariates = shared.add_mean_covariates(reference, args, model, {})
    elif stage == "modalities":
        shared.add_three_nt_args(parser)
        args = shared.set_three_nt_paths(parser.parse_args(arguments))
        _, fdc = effects._freeze_matrices(reference, shared.FEATURES, "FDC_ABS", shared.TAGS)
        sdc, sdc_input = shared.read_sdc(args.sdc_nt_csv)
        lesion, lesion_input = shared.lesion_analysis.read_lesion(args, model)
        if sdc_input["path"].samefile(lesion_input["path"]):
            raise ValueError("SDC–NT and lesion–NT point to the same file.")
        matrices = {"FDC_ABS": fdc, "SDC": sdc, "LESION": lesion}
        adjusted, covariates = shared.add_mean_covariates(reference, args, model, {})
    else:
        parser.add_argument("--sdc-mean-csv", type=Path, default=shared.SDC_DIR / "SDC_mean_matrix_4S156.csv")
        parser.add_argument("--sdc-mean-id-col")
        parser.add_argument("--sdc-mean-col")
        args = parser.parse_args(arguments)
        sdc_reader = import_module("16_cv_fdc_sdc_incremental")
        mean_sdc, _ = sdc_reader.load_mean_sdc(args, model.normalize_id)
        adjusted = {tag: frame.join(mean_sdc, validate="one_to_one") for tag, frame in reference.items()}
        covariates = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc", "mean_sdc"]
        _, fdc = effects._freeze_matrices(reference, shared.FEATURES, "ABS", shared.TAGS)
        matrices = {"ABS": fdc}

    common_ids, model_frames, _, _ = shared.common_sample(adjusted, matrices, covariates, modes=tuple(matrices))
    return matrices, common_ids, model_frames


def _count_fields(frame, tag, new_ids, baseline, fixed_nine, candidate_features):
    is_new = frame.index.isin(new_ids)
    outcome = f"{tag}_mrs"
    valid_mrs = frame[outcome].notna()
    baseline_complete = frame[[outcome, *baseline]].notna().all(axis=1)
    nine_ready = frame.reindex(columns=fixed_nine).notna().all(axis=1)
    ct = dict(timepoint=tag, n_reference=len(frame), n_new_reference=int(is_new.sum()))
    for name, mask in (("valid_mrs", valid_mrs), ("core_complete", baseline_complete),
                       ("complete_nine_this_visit", nine_ready)):
        ct[f"n_{name}"] = int(mask.sum())
        ct[f"n_new_{name}"] = int((mask & is_new).sum())
    if candidate_features:
        all_candidates = baseline_complete & frame.reindex(columns=candidate_features).notna().all(axis=1)
        ct["n_core_and_all_cv_candidates"] = int(all_candidates.sum())
        ct["n_new_core_and_all_cv_candidates"] = int((all_candidates & is_new).sum())
    return ct


def _without_subject_details(exc):
    # The frozen-feature reader can include the first conflicting ID and values.
    return re.sub(r"; first id=.*", "", str(exc), flags=re.DOTALL)


def audit_coverage(clinical_args: list[str], stage_args: dict[str, list[str]], new_ids: set[str], out_path: Path):
    """Write stage-by-visit input completeness, retaining only aggregate counts."""
    if not stage_args or stage_args.keys() - STAGES:
        raise ValueError("Coverage needs at least one recognized analysis stage.")

    core = import_module("08_run_repeated_cv")
    effects = import_module("11_fold_effects_freeze9")
    import pandas as pd

    args = _clinical_parser(core).parse_args(clinical_args)
    upstream = core.get_upstream()
    reference = core.load_inputs(args, upstream)
    model = upstream["06"]
    baseline = [*model.clinical_candidate_covariates, "cst_load(%)", "mean_fdc"]
    candidates = [name.lower() for name in upstream["04"].feature_cols]
    rows = []
    for stage, arguments in stage_args.items():
        status, reason = "ok", ""
        common_ids, model_frames, matrices = None, None, {}
        if stage != "cv":
            try:
                matrices, common_ids, model_frames = _comparison_inputs(stage, arguments, reference, effects, model)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                status, reason = "input_error", _without_subject_details(exc)
        for tag, frame in reference.items():
            row = dict(stage=stage, status=status, reason=reason)
            row.update(_count_fields(frame, tag, new_ids, baseline, effects.FREEZE_NINE_FEATURES,
                                     candidates if stage == "cv" else None))
            row.update(n_paired_pca_inputs=None, n_new_paired_pca_inputs=None,
                       n_model_complete=None, n_new_model_complete=None)
            if common_ids is not None:
                is_new = frame.index.isin(new_ids)
                paired = frame.index.isin(common_ids)
                model_frame = model_frames[tag]
                row.update(n_paired_pca_inputs=int(paired.sum()), n_new_paired_pca_inputs=int((paired & is_new).sum()),
                           n_model_complete=len(model_frame), n_new_model_complete=int(model_frame.index.isin(new_ids).sum()))
                for component, matrix in matrices.items():
                    ready = matrix.reindex(frame.index).notna().all(axis=1)
                    row[f"n_complete_nine_{component.lower()}"] = int(ready.sum())
                    row[f"n_new_complete_nine_{component.lower()}"] = int((ready & is_new).sum())
            rows.append(row)

    table = pd.DataFrame(rows)
    for column in table.filter(regex=r"^n_"):
        table[column] = table[column].astype("Int64")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    core.write_csv(out_path, table)
    return table
