#!/usr/bin/env python3
"""Run the repeated CV and fixed-nine analyses on the expanded C3 roster."""
from __future__ import annotations

import argparse
from datetime import datetime
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
PROJECT = Path("/data02/linzhenzong/GB2/Pan-neuro")
CLINICAL = ("C3/C3_clinical_cst_7582_20261213_123250_575247/"
            "C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed_7582.csv")
VISITS = Path("/data01/home/tanghui/hansen_receptors/code/4S156_3death/"
              "FDNT_absFDC_Hansen_correlation_results/fdnt_pipeline_runs/20260729_130231/tableone_outputs/s156")
LESION = Path("/data02/linzhenzong/c3/Lesion_NT_4S156/04_lesion_NT_Z_matrix.csv")
TAGS = ("m3", "m6", "m12")
STAGES = {
    "cv": "08_run_repeated_cv.py",
    "full_pca": "32_run_c3_full_cohort_fixed9.py",
    "directions": "21_compare_fdc_directions_fixed9.py",
    "modalities": "19_compare_three_nt_fixed9.py",
    "atlases": "20_compare_atlas_fixed9.py",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=PROJECT)
    parser.add_argument("--clinical-csv", type=Path, help="Expanded clinical/CST CSV from script 33.")
    parser.add_argument("--clinical-id", help="ID column in the expanded CSV, if not detected automatically.")
    parser.add_argument("--legacy-clinical", type=Path, help="Historical clinical roster used for the original C3 models.")
    parser.add_argument("--phenotype", type=Path, help="Historical C3 supplementary clinical table.")
    parser.add_argument("--outcome-csv", type=Path, help="Verified outcome supplement for new subjects with missing mRS.")
    parser.add_argument("--outcome-id", help="ID field in --outcome-csv.")
    parser.add_argument("--outcome-column", action="append", default=[], metavar="TARGET=SOURCE")
    parser.add_argument("--clinical-column", action="append", default=[], metavar="TARGET=SOURCE")
    parser.add_argument("--expected-count", type=int, default=7582)
    parser.add_argument("--visit-root", type=Path, default=VISITS, help="Directory containing the three expanded S156 visit CSVs.")
    for tag in TAGS:
        parser.add_argument(f"--{tag}-fdnt", type=Path, help=f"Override the {tag} patient-level ABS visit file.")
    parser.add_argument("--full-abs-z", type=Path, help="Verified full 4S156 ABS Fisher Z for rebuilding missing new visit rows.")
    parser.add_argument("--full-mean-fdc", type=Path, help="Corresponding patient-level mean ABS FDC or its 156 ROI table.")
    sas = parser.add_mutually_exclusive_group()
    sas.add_argument("--baseline-sas", type=Path, help="Baseline medical-history SAS7BDAT (default: original C3 input).")
    sas.add_argument("--no-baseline-sas", action="store_true", help="Use verified disease history fields in the clinical CSVs.")
    parser.add_argument("--sas-id-col", default="code_n")
    parser.add_argument("--fdc-root", type=Path, help="Directory containing 4S156/4S256/4S356 FDC matrices.")
    parser.add_argument("--sdc-root", type=Path, help="Directory containing 4S156/4S256/4S356 SDC matrices.")
    parser.add_argument("--lesion-fisher-z", type=Path, default=LESION)
    for mode in ("abs", "pos", "neg"):
        parser.add_argument(f"--{mode}-fisher-z", type=Path, help=f"Override the {mode.upper()} input for directions.")
    parser.add_argument("--sdc-nt-csv", type=Path, help="Override the 4S156 patient-level SDC–NT Fisher Z input.")
    parser.add_argument("--atlas-mode", choices=("ABS", "SIGNED"), default="ABS")
    parser.add_argument("--jobs", type=int, default=4, help="Number of concurrent CV fold workers.")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--check-only", action="store_true", help="Prepare inputs and audit counts without fitting models.")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--run-dir", type=Path, help="Use this output directory. Defaults to a new timestamped directory.")
    parser.add_argument("--resume-cv", action="store_true", help="Resume CV using the original --run-dir and options.")
    args = parser.parse_args()
    if args.jobs < 1 or args.expected_count < 1 or not 0 <= args.seed < 2**32:
        parser.error("--jobs, --expected-count and --seed are out of range.")
    if args.resume_cv and (args.run_dir is None or args.stage not in {"all", "cv"} or args.check_only):
        parser.error("--resume-cv needs the original --run-dir and a CV fit stage.")
    if bool(args.full_mean_fdc) != bool(args.full_abs_z):
        parser.error("Supply --full-abs-z and --full-mean-fdc together.")
    if (args.outcome_id or args.outcome_column) and not args.outcome_csv:
        parser.error("--outcome-id and --outcome-column need --outcome-csv.")
    return args


def assignment_map(items):
    mapping = {}
    for item in items:
        target, _, source = (part.strip() for part in item.partition("="))
        target = target.casefold()
        if not target or not source or target in mapping:
            raise ValueError(f"Expected a unique TARGET=SOURCE assignment, got {item!r}.")
        mapping[target] = source
    return mapping


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_identity(path):
    if path is None:
        return None
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return {"path": str(path), "sha256": checksum.hexdigest()}


def prepare_inputs(args, run_dir, project):
    from c3_expanded_clinical import prepare_clinical
    from c3_expanded_visits import prepare_visits
    from cv_inputs import _read_patients

    expanded = (args.clinical_csv or project / CLINICAL).expanduser().resolve()
    legacy = project / "FDC_NT_without_3death"
    clinical = (args.legacy_clinical or legacy / "merged_clinical_lesion.csv").expanduser().resolve()
    phenotype = (args.phenotype or legacy / "phenotype.csv").expanduser().resolve()
    visits = {tag: (getattr(args, f"{tag}_fdnt") or args.visit_root /
                   f"FDNT_absFDC_FisherZ_4S156_s156_{tag}.csv").expanduser().resolve() for tag in TAGS}
    outcome = args.outcome_csv.expanduser().resolve() if args.outcome_csv else None
    full_z = args.full_abs_z.expanduser().resolve() if args.full_abs_z else None
    mean_fdc = args.full_mean_fdc.expanduser().resolve() if args.full_mean_fdc else None
    sources = {"expanded": expanded, "legacy_clinical": clinical, "phenotype": phenotype,
               "outcome_csv": outcome, **visits, "full_abs_z": full_z, "full_mean_fdc": mean_fdc}
    assignment = {"clinical": assignment_map(args.clinical_column), "outcome": assignment_map(args.outcome_column)}
    settings = {"sources": {name: file_identity(path) for name, path in sources.items()},
                "expanded_id": args.clinical_id, "outcome_id": args.outcome_id,
                "expected_count": args.expected_count, "assignments": assignment}
    frozen = run_dir / "inputs"
    if frozen.exists():
        manifest = json.loads((frozen / "input_manifest.json").read_text(encoding="utf-8"))
        if manifest["settings"] != settings:
            raise ValueError(f"The prepared clinical/visit inputs differ from {frozen}. Use a new --run-dir.")
        if any(file_identity(frozen / name)["sha256"] != digest for name, digest in manifest["prepared_sha256"].items()):
            raise ValueError(f"Prepared inputs have changed in {frozen}. Use a new --run-dir.")
        new_ids = set((frozen / "new_ids.txt").read_text(encoding="utf-8").splitlines())
        return frozen, {tag: frozen / filename for tag, filename in manifest["visits"].items()}, new_ids

    with TemporaryDirectory(prefix=".prepare_c3_", dir=run_dir) as temporary:
        inputs = Path(temporary) / "inputs"
        inputs.mkdir()
        model_path = inputs / "clinical_model.csv"
        new_ids, clinical_audit = prepare_clinical(
            expanded, clinical, phenotype, model_path, args.expected_count, expanded_id=args.clinical_id,
            outcome_csv=outcome, outcome_id=args.outcome_id,
            outcome_column_map=assignment["outcome"], expanded_column_map=assignment["clinical"],
        )
        if not new_ids:
            raise ValueError("The expanded roster adds no IDs to the historical clinical roster.")
        cst_launcher = import_module("30_run_c3_cv_recomputed_cst")
        model = import_module("08_run_repeated_cv").get_upstream()["06"]
        cst_path, cst_id = cst_launcher.cst_input(project, expanded, args.clinical_id)
        cst = _read_patients(cst_path, "expanded CST", cst_id, model)
        cst[[cst_id, "cst_load(%)"]].rename(columns={cst_id: "id"}).to_csv(inputs / "cst.csv", index=False)
        (inputs / "clinical_supplement.csv").write_text("id\n", encoding="utf-8")
        (inputs / "new_ids.txt").write_text("\n".join(sorted(new_ids)) + "\n", encoding="utf-8")
        prepared, visit_audit = prepare_visits(model_path, new_ids, visits, inputs,
                                                full_z=full_z, mean_fdc=mean_fdc)
        if any(path.parent.resolve() != inputs.resolve() for path in prepared.values()):
            raise ValueError("Prepared visit CSVs must be saved inside the analysis input directory.")
        names = {tag: path.name for tag, path in prepared.items()}
        manifest = {"settings": settings, "clinical": clinical_audit, "visit_audit": visit_audit,
                    "visits": names, "n_new_ids": len(new_ids),
                    "prepared_sha256": {path.name: file_identity(path)["sha256"]
                                        for path in inputs.iterdir() if path.is_file()}}
        write_json(inputs / "input_manifest.json", manifest)
        inputs.rename(frozen)
    print(f"Prepared clinical roster: {args.expected_count}, including {len(new_ids)} newly eligible IDs.", flush=True)
    for tag, audit in visit_audit["visits"].items():
        print(f"{tag}: new valid mRS={audit['n_new_valid_mrs']}, archived visit matches="
              f"{audit['n_new_valid_mrs_in_visit']}, reconstructed visit rows={audit['n_new_appended']}", flush=True)
    return frozen, {tag: frozen / filename for tag, filename in names.items()}, new_ids


def model_arguments(args, project, inputs, visits):
    common = ["--clinical-csv1", str(inputs / "clinical_model.csv"),
              "--clinical-csv2", str(inputs / "clinical_supplement.csv"), "--clinical-id-col", "id",
              "--cst-load-csv", str(inputs / "cst.csv"), "--cst-id-col", "id", "--fdnt-id-col", "id"]
    for tag in TAGS:
        common.extend([f"--{tag}-fdnt", str(visits[tag])])
    if not args.no_baseline_sas:
        sas = (args.baseline_sas or project / "C3_CV/c3_bl_v1y_210714.sas7bdat").expanduser().resolve(strict=True)
        common.extend(["--baseline-sas", str(sas), "--sas-id-col", args.sas_id_col])

    fdc = (args.fdc_root or project / "C3/FDC_NT_ABS_POS_NEG").expanduser().resolve()
    sdc = (args.sdc_root or project / "C3/C3_SDC_NT").expanduser().resolve()
    sdc_mean = ["--sdc-mean-csv", str(sdc / "4S156/SDC_mean_matrix_4S156.csv")]
    directions = ["--fdc-dir", str(fdc / "4S156")]
    for mode in ("abs", "pos", "neg"):
        path = getattr(args, f"{mode}_fisher_z")
        if path is not None:
            directions.extend([f"--{mode}-fisher-z", str(path.expanduser().resolve())])
    extra = {
        "cv": [],
        "full_pca": sdc_mean,
        "directions": [*directions, *sdc_mean, "--baseline", "both-means"],
        "modalities": ["--lesion-fisher-z", str(args.lesion_fisher_z.expanduser().resolve()),
                       "--sdc-nt-csv", str((args.sdc_nt_csv or sdc / "4S156/SDC_NT_FisherZ_4S156.csv").expanduser().resolve()),
                       *sdc_mean, "--baseline", "both-means"],
        "atlases": ["--fdc-root", str(fdc), "--sdc-root", str(sdc), "--baseline", "both-means",
                    "--mode", args.atlas_mode],
    }
    # The historical comparison launchers each default to the old baseline SAS.
    if args.no_baseline_sas:
        for name in STAGES:
            if name != "cv":
                extra[name] = [*extra[name], "--no-baseline-sas"]
    return common, extra


def call(script, arguments, log):
    command = [sys.executable, "-u", "-B", str(HERE / script), *arguments]
    print(f"{script}  {log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            return process.wait()


def run_analysis(args):
    from c3_expanded_coverage import audit_coverage

    os.environ.setdefault("MPLBACKEND", "Agg")
    project = args.project_dir.expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = (args.run_dir or project / "C3_CV/results_c3_7582" / f"run_{stamp}").expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Analysis directory: {run_dir}", flush=True)
    inputs, visits, new_ids = prepare_inputs(args, run_dir, project)
    common, extra = model_arguments(args, project, inputs, visits)
    selected = tuple(STAGES) if args.stage == "all" else (args.stage,)
    invocation = run_dir / (f"preflight_{stamp}" if args.check_only else f"logs_{stamp}")
    invocation.mkdir()
    manifest_path = invocation / "pipeline_status.json"
    manifest = {"stage": args.stage, "check_only": args.check_only, "run_dir": str(run_dir),
                "n_new_clinical": len(new_ids), "cv_repeats": 20, "cv_folds": 5, "seed": args.seed,
                "input_manifest": str(inputs / "input_manifest.json"), "stages": {}}
    coverage = None
    try:
        coverage = audit_coverage(common, {name: [flag for flag in extra[name] if flag != "--no-baseline-sas"]
                                           for name in selected}, new_ids, invocation / "new_subject_coverage.csv")
        manifest["coverage"] = {"path": str(invocation / "new_subject_coverage.csv")}
    except (OSError, ValueError, KeyError) as exc:
        print(f"New-subject coverage audit failed: {exc}", file=sys.stderr, flush=True)
        manifest["coverage"] = {"error": str(exc)}
    write_json(manifest_path, manifest)

    for name in selected:
        check = ["--check-only"] if args.check_only else []
        output = (invocation if args.check_only else run_dir) / name
        arguments = [*common, *extra[name], *check]
        if name == "cv":
            arguments.extend(["--repeats", "20", "--seed", str(args.seed), "--jobs", str(args.jobs)])
            if not args.check_only:
                arguments.extend(["--out-dir", str(output)])
                if args.resume_cv:
                    arguments.append("--resume")
        elif name == "full_pca":
            arguments.extend(["--out-dir", str(output)])
        else:
            arguments.extend(["--out-root", str(output), "--covariate-report"])
        if name == "cv" and coverage is not None and not coverage.loc[coverage["stage"].eq("cv"), "n_new_core_complete"].any():
            reason = "No newly added patient has a valid follow-up mRS and all required CV covariates in the visit rosters."
            print(reason, file=sys.stderr, flush=True)
            manifest["stages"][name] = {"returncode": 2, "status": "no_new_complete_cases", "reason": reason}
            write_json(manifest_path, manifest)
            continue
        code = call(STAGES[name], arguments, invocation / f"{name}.log")
        record = {"returncode": code, "output": str(output), "arguments": arguments}
        if name == "cv" and not args.check_only and (output / "fold_screening.csv").is_file():
            record["nt_review_returncode"] = call("31_review_c3_nt_selection.py", ["--run-dir", str(output)],
                                                   invocation / "cv_nt_review.log")
        manifest["stages"][name] = record
        write_json(manifest_path, manifest)
    print(f"Pipeline status: {manifest_path}", flush=True)
    return 2 if ("error" in manifest["coverage"] or
                 any(stage["returncode"] or stage.get("nt_review_returncode", 0) for stage in manifest["stages"].values())) else 0


def main():
    args = parse_args()
    try:
        return run_analysis(args)
    except (OSError, ValueError, ImportError, KeyError) as exc:
        print(f"Expanded C3 analysis: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
