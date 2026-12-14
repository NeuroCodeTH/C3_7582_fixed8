"""SIGNED FDC sensitivity analysis using existing C3 cross-validation code."""
import sys, os, re, json, argparse, importlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
cvdir, project = here.parent, here.parent.parent
core = importlib.import_module("08_run_repeated_cv")
sdc = importlib.import_module("09_cv_mean_sdc")
import numpy as np
import pandas as pd
import cv_models

def config():
    p = argparse.ArgumentParser()
    core.add_input_args(p)
    clin = project/"FDC_NT_without_3death"
    p.set_defaults(clinical_csv1=str(clin/"merged_clinical_lesion.csv"), clinical_csv2=str(clin/"phenotype.csv"),
        cst_load_csv=str(clin/"cst_load.csv"), baseline_sas=str(cvdir/"c3_bl_v1y_210714.sas7bdat"),
        sas_id_col="code_n", **{t+"_fdnt":str(project/"tableone_outputs/s156"/f"FDNT_absFDC_FisherZ_4S156_s156_{t}.csv") for t in core.TAGS})
    p.add_argument("--signed-dir", type=Path, default=Path(os.environ.get(
        "SIGNED_DIR", project / "C3/FDC_NT_ABS_POS_NGE/4s156")))
    p.add_argument("--abs11",type=Path,default=cvdir/"results/sas_cv_r20_20261204_021259_2614141")
    p.add_argument("--abs12",type=Path,default=cvdir/"results_sdc/sdc_20261204_133256_3229412")
    p.add_argument("--min-rois",type=int,default=os.environ.get("SIGNED_MIN_ROIS"))
    p.add_argument("--jobs",type=int,default=30)
    p.add_argument("--repeats",type=int,default=20)
    p.add_argument("--check-only",action="store_true")
    p.add_argument("--resume-dir", type=Path, help="Resume an interrupted SIGNED run with identical inputs.")
    a=p.parse_args()
    a.seed=20261204
    if (a.min_rois is not None and not 3 <= a.min_rois <= 156) or not 1 <= a.repeats <= 20 or a.jobs<1:
        p.error("Require 3..156 ROIs, 1..20 repeats, and positive jobs.")
    return a

def reference(d, version, a, features):
    cfg=json.loads((d/"run_manifest.json").read_text(encoding="utf-8"))["settings"]
    cov=[*core.get_upstream()["06"].clinical_candidate_covariates,"cst_load(%)","mean_fdc"]
    if version==12: cov.append("mean_sdc")
    if set(cfg["covariates"])!=set(cov) or set(cfg["features"])!=set(features) or cfg["repeats"]<a.repeats:
        raise ValueError(f"Incorrect archived ABS run: {d}")
    for key in ("fold_screening","fold_pca","oof_predictions","fold_diagnostics","gain_by_repeat","gain_by_timepoint"):
        if not (d/(key+".csv")).is_file(): raise FileNotFoundError(d/(key+".csv"))
    f=pd.read_csv(d/"fold_assignments.csv",dtype={"id":str})
    f=f.loc[f["repeat"].between(1,a.repeats),["id","repeat","fold"]].sort_values(["repeat","id"]).reset_index(drop=True)
    if f.duplicated(["id","repeat"]).any() or set(f["repeat"])!=set(range(1,a.repeats+1)) or any(set(g.fold)!={1,2,3,4,5} or set(g.id)!=set(f.id.unique()) for _,g in f.groupby("repeat")):
        raise ValueError(f"Invalid saved folds: {d}")
    return f,cov,cfg

def get_frames(a, up, cfg, folds, with_sdc):
    if not with_sdc:
        return core.load_inputs(a,up)
    # Reuse the exact previously run 09 join, ROI definition and exclusions in check-only mode.
    from copy import copy
    opts=copy(a); opts.check_only=True; opts.folds_file=folds
    meta=cfg["sdc"]
    opts.sdc_csv=Path(meta["path"])
    if core.sha256(opts.sdc_csv)!=meta["sha256"]:
        raise ValueError("The SDC input changed since the archived 12-covariate analysis.")
    opts.sdc_id_col=cfg.get("sdc_id_col")
    opts.sdc_mean_col=cfg.get("sdc_mean_col")
    if str(meta["method"]).startswith("已有均值列 "):
        opts.sdc_mean_col=meta["method"].split()[-1]
    old=sdc.load_inputs
    saved={}
    def remember(*args):
        saved.update(old(*args))
        return saved
    sdc.load_inputs=remember
    try:
        sdc.execute(opts)
    finally:
        sdc.load_inputs=old
    if any("mean_sdc" not in saved[t] for t in core.TAGS):
        raise RuntimeError("09 did not attach mean_sdc.")
    return saved

def full_fit(frames, feat, cov, up, out):
    screens=[]; weights=[]; statuses=[]; scores=[]
    for t,f in frames.items():
        y=t+"_mrs"; train=f.loc[f[y].notna()]
        chosen,tab=cv_models._screen(train,y,feat,cov,up["04"],up["05"],0.05)
        screens.append(tab.assign(timepoint=t))
        state="no_valid_test" if tab.p.notna().sum()==0 else "fewer_than_two_selected"
        if len(chosen)>=2:
            try:
                _,score,records=cv_models._project_pc(train,f,chosen,up["05"])
                w=pd.DataFrame(records)
                w["raw_weight"]=w.weight/w.scale
                w["raw_intercept"]=-(w.weight*(w["mean"]/w.scale+w.pca_center)).sum()
                weights.append(w.assign(timepoint=t))
                scores.append(score.rename("pc1").rename_axis("id").reset_index().assign(timepoint=t))
                state="ok"
            except (ValueError,np.linalg.LinAlgError) as e:
                state="PCA failed: "+str(e)
        statuses.append(dict(timepoint=t,n_selected=len(chosen),status=state))
    core.write_csv(out/"full_screen.csv",pd.concat(screens))
    core.write_csv(out/"full_fit_status.csv",pd.DataFrame(statuses))
    if weights:
        core.write_csv(out/"full_score_formula.csv",pd.concat(weights))
        core.write_csv(out/"full_scores.csv",pd.concat(scores))

def run_branch(frames,folds,feat,cov,driver,out,a,settings):
    keys=[(t,r,k) for r in range(1,a.repeats+1) for k in range(1,6) for t in core.TAGS]
    out.mkdir(exist_ok=True); manifest=out/"run_manifest.json"
    settings.update(input_fingerprints={t:core.fingerprint(f) for t,f in frames.items()},
                    assignment_fingerprint=core.fingerprint(folds),
                    modules={p:core.sha256(here/p) for p in ("08_run_repeated_cv.py","09_cv_mean_sdc.py","cv_inputs.py","cv_models.py")},
                    python=sys.version.split()[0],packages={p:core.importlib.metadata.version(p) for p in
                    ("numpy","pandas","scipy","statsmodels","scikit-learn")})
    if manifest.is_file():
        if not a.resume_dir or json.loads(manifest.read_text(encoding="utf-8"))["settings"]!=settings:
            raise ValueError(f"Cannot resume a different run: {out}")
    elif any(out.iterdir()):
        raise ValueError(f"Existing branch without its SIGNED manifest: {out}")
    else:
        core.write_json(manifest,{"settings":settings})
    (out/"checkpoints").mkdir(exist_ok=True)
    core.write_csv(out/"fold_assignments.csv",folds)
    pending=[k for k in keys if not core.checkpoint_path(out,k).is_file()]
    print(f"{out.name}: {len(pending)}/{len(keys)} pending fits",flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=min(a.jobs,len(pending)),initializer=driver.initialize_jobs,
                                 initargs=(frames,folds,feat,cov)) as pool:
            for i,(key,result) in enumerate(pool.map(driver.fit_job,pending),len(keys)-len(pending)+1):
                core.write_json(core.checkpoint_path(out,key),result)
                print(f"{out.name} {i}/{len(keys)} {key} {result['diagnostics']['status']}",flush=True)
    tables=core.collect_results(out,keys)
    pred=core.add_losses(tables.pop("predictions"))
    repeat,summary=core.summarize(pred,tables["diagnostics"])
    for name,df in [("oof_predictions",pred),("gain_by_repeat",repeat),("gain_by_timepoint",summary),
                    ("fold_screening",tables["screening"]),("fold_pca",tables["pca"]),("fold_diagnostics",tables["diagnostics"])]:
        core.write_csv(out/(name+".csv"),df)
    full_fit(frames,feat,cov,driver.get_upstream(),out)
    return bool(summary.complete_coverage.all() and not summary.n_failed_folds.any())


def signed_features(folder, features, minroi, normalize_id):
    """Return per-patient signed Fisher Z, finite ROI pair counts and aggregate QC for 4S156."""
    folder, features = Path(folder), list(features)
    keys = [str(f).strip().casefold() for f in features]
    if len(keys) != 13 or len(set(keys)) != 13 or int(minroi) != minroi or not 3 <= minroi <= 156:
        raise ValueError("Expect 13 unique study features and an integer minroi between 3 and 156.")

    def read(name):
        paths = [p for p in folder.iterdir() if p.is_file() and p.name.casefold() == name.casefold()]
        if len(paths) != 1:
            raise ValueError(f"Expect exactly one {name} in {folder}; found {len(paths)}.")
        header = pd.read_csv(paths[0], header=None, nrows=1, dtype=str, keep_default_na=False).iloc[0]
        cols = [str(c).strip().casefold() for c in header]
        if "" in cols or len(cols) != len(set(cols)):
            raise ValueError(f"{name}: blank or duplicate column names.")
        return pd.read_csv(paths[0], dtype=str).set_axis(cols, axis=1)

    def col(table, options, label):
        hits = [k for k in options if k in table]
        if len(hits) != 1:
            raise ValueError(f"{label}: expected one of {options}; found {hits}. Headers: {list(table)[:24]}")
        return hits[0]

    def roi(value):
        m = re.fullmatch(r"(?:roi[ _-]?)?([0-9]+)(?:\.0+)?", str(value).strip(), flags=re.I)
        return int(m[1]) if m else None

    fdc = read("FDC_SIGNED_ROI_mean_4S156.csv")
    pet = read("NT_receptor_matrix.csv")
    idcol = col(fdc, ("id", "subject_id", "selected_id", "patient_id", "participant_id"), "FDC ID")
    ids = pd.Index(normalize_id(fdc[idcol]), name="id")
    if len(ids) == 0 or ids.hasnans or ids.has_duplicates or (ids.astype(str).str.strip() == "").any():
        raise ValueError("FDC input needs unique, nonmissing patient IDs.")
    ref = list(range(1, 157))
    cols = [(roi(c), c) for c in fdc if c != idcol and roi(c) is not None]
    parcel = col(pet, ("roi", "roi_id", "roi_index", "parcel", "parcel_id", "label"), "PET ROI")
    parcel_ids = pet[parcel].map(roi)
    if sorted(i for i, _ in cols) != ref or parcel_ids.isna().any() or sorted(parcel_ids) != ref:
        raise ValueError("FDC ROI columns and PET ROI rows must each provide labels 1–156 exactly once.")
    pet = pet.set_index(parcel_ids).loc[ref].drop(columns=parcel)
    matched = {k: k for k in keys if k in pet}
    if len(matched) < len(keys):
        manifest = read("receptor_manifest.csv")
        aliases = {"alias", "short_name", "short", "matrix_column", "matrix_col", "column", "nt", "nt_key",
                   "receptor_key", "receptor", "name", "key", "feature"}
        sources = {"feature", "study_template", "template", "template_name", "canonical_feature", "full_name",
                   "source", "source_file", "source_path", "file", "filename", "path", "map_file", "map_name",
                   "pet_file", "map_path", "pet_path", "source_map"}
        # Only exact manifest pairs linking a full study identifier to an existing matrix column qualify.
        def stem(v):
            name = re.split(r"[/\\]", str(v).strip().casefold())[-1]
            name = re.sub(r"\.(?:nii(?:\.gz)?|csv|tsv)$", "", name)
            return re.sub(r"(?:_(?:parcellated|atlas_4s156|4s156))+$", "", name)
        for k in keys:
            if k in matched:
                continue
            candidates = {alias for s in sources.intersection(manifest) for a in aliases.intersection(manifest) if s != a
                          for v in manifest.loc[manifest[s].map(stem).eq(k), a].dropna()
                          if (alias := str(v).strip().casefold()) in pet}
            if len(candidates) != 1:
                raise ValueError(f"{k}: need one explicit receptor_manifest.csv mapping; matches={sorted(candidates)}, "
                                 f"manifest headers={list(manifest)}, matrix headers={list(pet)[:24]}.")
            matched[k] = candidates.pop()
    if len(set(matched.values())) != 13:
        raise ValueError("Different study templates resolve to the same PET matrix column.")
    x = fdc[[c for _, c in sorted(cols)]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    y = pet[[matched[k] for k in keys]].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    z, counts = {}, {}
    for name, template in zip(features, y.T):
        keep = np.isfinite(x) & np.isfinite(template)
        n = keep.sum(axis=1)
        def centered(v):
            mean = np.where(keep, v, 0.).sum(axis=1) / np.maximum(n, 1)
            varies = np.where(keep, v, -np.inf).max(axis=1) > np.where(keep, v, np.inf).min(axis=1)
            return np.where(keep, v - mean[:, None], 0.), varies
        (a, varies_x), (b, varies_y) = centered(x), centered(template)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        valid = (n >= minroi) & varies_x & varies_y & (denom > 0)
        r = np.divide((a * b).sum(axis=1), denom, out=np.full(len(x), np.nan), where=valid)
        z[name], counts[name] = np.arctanh(np.clip(r, -0.999999, 0.999999)), n
    z, counts = pd.DataFrame(z, index=ids), pd.DataFrame(counts, index=ids)
    qc = dict(n_patients=len(ids), n_parcels=156, minroi=int(minroi), template_columns=matched,
              negative_cells=int(((x < 0) & np.isfinite(x)).sum()), zero_cells=int((x == 0).sum()),
              missing_z_by_feature=z.isna().sum().astype(int).to_dict(), minimum_valid_pairs=int(counts.min().min()))
    return z, counts, qc

def compare(absdir, newdir, taglist, features):
    """Paired ABS/SIGNED evaluation; PC1 alignment uses training weights only."""
    wanted = set(pd.read_csv(Path(newdir)/"gain_by_repeat.csv",usecols=["repeat"])["repeat"])
    keys = ["timepoint", "repeat", "fold"]
    predcols = ["id", "y", "eligible", "status", "pc1", "m3_logloss", "m4_logloss"]
    sels, oof, loads = [], [], []
    for mode, folder in [("abs", absdir), ("signed", newdir)]:
        def read(name, cols, unique):
            d = pd.read_csv(Path(folder) / (name + ".csv"), usecols=keys + cols,
                            dtype={"id": str} if "id" in cols else None)
            d = d.loc[d.timepoint.isin(taglist) & d['repeat'].isin(wanted)].copy()
            if d.duplicated(unique).any() or d[unique].isna().any().any():
                raise ValueError(f"Duplicate/missing keys in {mode} {name}")
            return d
        s = read("fold_screening", ["feature", "p", "beta", "selected"], keys + ["feature"])
        if (set(s.timepoint) != set(taglist) or set(s.feature) != set(features)
                or not s.groupby(keys).size().eq(len(features)).all()):
            raise ValueError(f"Incomplete candidate screening table in {mode}")
        s["positive"], s["negative"] = s.beta.gt(0), s.beta.lt(0)
        s["sel_positive"], s["sel_negative"] = s.selected & s.positive, s.selected & s.negative
        groups = s.groupby(["timepoint", "feature"])
        f = groups.agg(n_folds=("selected", "size"), n_valid=("p", "count"), n_selected=("selected", "sum"),
                       positive=("positive", "sum"), negative=("negative", "sum"),
                       selected_positive=("sel_positive", "sum"), selected_negative=("sel_negative", "sum"))
        sels.append(f.assign(selection_frequency=f.n_selected / f.n_folds).add_prefix(mode + "_"))
        w = read("fold_pca", ["feature", "weight"], keys + ["feature"])
        if not set(w.feature) <= set(features) or not np.isfinite(w.weight.to_numpy(dtype=float)).all():
            raise ValueError(f"Unknown feature or invalid PC1 weight in {mode}")
        wide = w.pivot(index=keys, columns="feature", values="weight").reindex(
            index=s.groupby(keys).size().index, columns=features).fillna(0.)
        loads.append(wide.div(np.linalg.norm(wide, axis=1), axis=0))  # zero rows mean no PC1
        oof.append(read("oof_predictions", predcols, ["timepoint", "repeat", "id"]))
    if not loads[0].index.equals(loads[1].index):
        raise ValueError("ABS/SIGNED screening fold keys differ")
    pred = oof[0].merge(oof[1], on=["timepoint", "repeat", "id"], how="outer",
                        suffixes=("_abs", "_signed"), validate="one_to_one", indicator=True)
    common = pred.loc[pred._merge.eq("both")]
    if not (common.fold_abs.eq(common.fold_signed).all() and
            (common.y_abs.eq(common.y_signed) | (common.y_abs.isna() & common.y_signed.isna())).all()):
        raise ValueError("ABS/SIGNED patient fold assignment or observed mRS differs")
    pred["fold"] = pred.fold_abs.where(pred.fold_abs.notna(), pred.fold_signed)
    for mode in ("abs", "signed"):
        pred["ok_" + mode] = pred["status_" + mode].eq("ok")
        losses = pred.loc[pred["ok_" + mode], [m + "_logloss_" + mode for m in ("m3", "m4")]]
        if not np.isfinite(losses).all().all():
            raise ValueError(f"Scored patient has invalid {mode} log loss")
    paired = pred.loc[pred.ok_abs & pred.ok_signed].copy()
    repeat_rows, axis_rows = [], []
    for (tag, r), g in pred.groupby(keys[:2]):
        h = g.loc[g.ok_abs & g.ok_signed]
        row = dict(timepoint=tag, repeat=r, n_paired=len(h),
                   n_common_eligible=(g.eligible_abs.eq(True) & g.eligible_signed.eq(True)).sum())
        row["paired_coverage"] = len(h) / row["n_common_eligible"] if row["n_common_eligible"] else np.nan
        for mode in ("abs", "signed"):
            n = g["eligible_" + mode].eq(True).sum()
            scored = g["ok_" + mode].sum()
            row["n_eligible_" + mode], row["n_scored_" + mode] = n, scored
            row["coverage_" + mode] = scored / n if n else np.nan
            for m in ("m3", "m4"):
                row[m + "_paired_" + mode] = h[m + "_logloss_" + mode].mean()
            row["gain_" + mode] = row["m3_paired_" + mode] - row["m4_paired_" + mode]
        row["gain_signed_minus_abs"] = row["gain_signed"] - row["gain_abs"]
        repeat_rows.append(row)
    for tag in taglist:
        a, b = (frame.xs(tag, level="timepoint") for frame in loads)
        stab = []
        for w in (a, b):
            cos = np.abs(w.to_numpy() @ w.to_numpy().T)
            np.fill_diagonal(cos, np.nan)
            stab.append(pd.DataFrame(cos, index=w.index).mean(axis=1))
        for r, k in a.index:
            dot = float(np.clip(a.loc[r, k] @ b.loc[r, k], -1., 1.))
            h = paired.loc[paired.timepoint.eq(tag) & paired.repeat.eq(r) & paired.fold.eq(k),
                           ["pc1_abs", "pc1_signed"]].dropna()
            rho = h.pc1_abs.rank().corr(h.pc1_signed.rank()) if len(h) >= 3 and h.nunique().min() > 1 else np.nan
            orientable = bool(np.isfinite(dot) and abs(dot) > 1e-8)
            axis_rows.append(dict(timepoint=tag, repeat=r, fold=k, common_pc1_n=len(h),
                                  abs_within_cos=stab[0].loc[r, k], signed_within_cos=stab[1].loc[r, k],
                                  loading_cos=dot, abs_loading_cos=abs(dot), orientable=orientable,
                                  abs_score_rho=abs(rho), aligned_score_rho=np.sign(dot)*rho if orientable else np.nan))
    rep, axis = pd.DataFrame(repeat_rows), pd.DataFrame(axis_rows)
    summary = rep.groupby("timepoint").mean(numeric_only=True).drop(columns="repeat")
    summary = summary.add_prefix("mean_repeat_").join(rep.groupby("timepoint").gain_abs.count().rename("n_evaluable_repeats"))
    summary = summary.join(axis.groupby("timepoint")[["abs_within_cos", "signed_within_cos", "abs_loading_cos",
                                                     "aligned_score_rho", "orientable"]].mean().add_prefix("mean_fold_"))
    for i, mode in enumerate(("abs","signed")):
        for tag in taglist:
            w=loads[i].xs(tag,level="timepoint").dropna()
            sims=np.abs(w.to_numpy() @ w.to_numpy().T)[np.triu_indices(len(w),1)]
            summary.loc[tag,mode+"_n_pc1_folds"]=len(w)
            if len(sims):
                summary.loc[tag,[mode+"_within_cos_median",mode+"_within_cos_p10"]]=np.quantile(sims,[.5,.1])
    for name, table in [("features", sels[0].join(sels[1]).reset_index()), ("pc1", axis),
                        ("repeats", rep), ("summary", summary.reset_index())]:
        table.to_csv(Path(newdir) / f"abs_signed_{name}.csv", index=False)
    print(summary[["n_evaluable_repeats", "mean_repeat_n_paired","mean_repeat_paired_coverage",
                   "mean_repeat_gain_abs", "mean_repeat_gain_signed",
                   "mean_repeat_gain_signed_minus_abs", "mean_fold_abs_loading_cos"]].to_string())

def main():
    a=config()
    a.signed_dir=a.signed_dir.resolve()
    if not a.signed_dir.is_dir():
        raise SystemExit(f"SIGNED input directory not found: {a.signed_dir}")
    qc_source="command line" if a.min_rois is not None else "original 03 Pearson minimum"
    if a.min_rois is None:
        a.min_rois=3
        for cfg_file in (a.signed_dir/"analysis_config_4S156.json",a.signed_dir/"analysis_config.json",a.signed_dir.parent/"analysis_config.json"):
            if cfg_file.is_file():
                val=json.loads(cfg_file.read_text(encoding="utf-8-sig")).get("min_roi")
                if val is not None:
                    if not 0 <= float(val) <= 156 or not float(val).is_integer():
                        raise ValueError(f"Unclear min_roi in {cfg_file}: set --min-rois explicitly.")
                    a.min_rois=max(3,int(float(val))); qc_source=str(cfg_file); break
    up=core.get_upstream()
    feat=[x.lower() for x in up["04"].feature_cols]
    refs=[reference(d,v,a,feat) for d,v in ((a.abs11,11),(a.abs12,12))]
    folds=refs[0][0]
    if not folds.equals(refs[1][0]):
        raise ValueError("Archived 11- and 12-covariate patient folds differ.")
    z,nroi,qc=signed_features(a.signed_dir,feat,a.min_rois,up["06"].normalize_id)
    output_root=(cvdir/"results_signed").resolve()
    out=a.resume_dir.resolve() if a.resume_dir else output_root/("signed_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if out.parent!=output_root or (a.resume_dir and not (out/"spatial_qc.json").is_file()):
        raise ValueError("Use a previous results_signed/signed_* run for --resume-dir.")
    qc["minroi_source"]=qc_source
    print("SIGNED input:",a.signed_dir.resolve()," QC:",qc,flush=True)
    state=[]; all_ok=True; prepared=[]
    for version,ref,(_,cov,cfg) in zip((11,12),(a.abs11,a.abs12),refs):
        frames=get_frames(a,up,cfg,ref/"fold_assignments.csv",version==12)
        for t,f in list(frames.items()):
            zt=z.reindex(f.index)
            has=zt.notna().any(axis=1)
            if not has.any() or not set(f.index)<=set(folds.id):
                raise ValueError(f"{t}: invalid C3 ID alignment; check original roster and --signed-dir.")
            enriched=f.assign(**{c:zt[c] for c in feat})
            y=t+"_mrs"
            before=f[[y,*cov]].notna().all(axis=1)
            qt={"n_primary_roster":len(f),"n_matched_signed_id":int(f.index.isin(z.index).sum()),
                "n_original_eligible":int(before.sum()),"n_signed_eligible":int((before & has).sum()),
                "n_all_13_signed":int((before & zt.notna().all(axis=1)).sum())}
            if not qt["n_signed_eligible"]:
                raise ValueError(f"No eligible signed patients in {t}.")
            print(version,t,qt,flush=True)
            frames[t]=enriched.loc[has].copy()
            state.append(dict(branch=version,timepoint=t,**qt))
        prepared.append((version,ref,cov,frames))
    if a.check_only: return 0
    for version,ref,cov,frames in prepared:
        if version==11:
            spatial=dict(directory=str(a.signed_dir.resolve()),fingerprint=core.fingerprint(z),
                         count_fingerprint=core.fingerprint(nroi),**qc)
            if a.resume_dir:
                if json.loads((out/"spatial_qc.json").read_text(encoding="utf-8"))!=core.json_value(spatial):
                    raise ValueError("SIGNED features or ROI coverage changed since the previous run.")
            else:
                out.mkdir(parents=True,exist_ok=False)
                core.write_csv(out/"SIGNED_FisherZ.csv",z.reset_index())
                core.write_csv(out/"SIGNED_NvalidROI.csv",nroi.reset_index())
                core.write_json(out/"spatial_qc.json",spatial)
            print("Output:",out,flush=True)
        dst=out/f"signed_{version}"
        with core.output_lock(out):
            settings=dict(covariates=cov,features=feat,repeats=a.repeats,folds=5,
                          absolute_reference=str(ref.resolve()),min_valid_rois=a.min_rois,
                          fold_file=str((ref/"fold_assignments.csv").resolve()),script_sha256=core.sha256(Path(__file__)))
            all_ok=run_branch(frames,folds,feat,cov,sdc if version==12 else core,dst,a,settings) and all_ok
            compare(ref,dst,core.TAGS,feat)
    if not a.check_only:
        core.write_csv(out/"eligibility.csv",pd.DataFrame(state))
        print("Results:",out,flush=True)
    return 0 if all_ok else 2

if __name__=="__main__":
    sys.exit(main())
