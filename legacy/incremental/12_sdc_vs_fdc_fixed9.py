#!/usr/bin/env python3
"""Matched repeated five-fold comparison of fixed nine-map FDC and SDC scores in C3."""
import os
import sys
sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
import argparse
import importlib
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

def add_sdc12_args(parser):
    import importlib
    from pathlib import Path
    m11 = importlib.import_module("11_fold_effects_freeze9")
    original = importlib.import_module("10_cv_signed_fdc")
    m11.add_archive_args(parser)
    parser.add_argument("--sdc-nt-csv", type=Path, default=original.project /
                        "C3/C3_SDC_NT/4S156/SDC_NT_FisherZ_4S156.csv")
    parser.add_argument("--sdc-id-col", "--sdc-nt-id-col", default=None,
                        help="Subject-ID column in the SDC Fisher-Z table")
    parser.add_argument("--sdc-map", action="append", default=[], metavar="TARGET=SOURCE",
                        help="Explicit study-template/SDC-table column mapping; repeat as needed")


def _read_sdc12_features(path, features, options, normalize_id):
    import csv
    import re
    import numpy as np
    import pandas as pd

    # Retain the distinction between duplicate source headers before pandas mangles them.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        header = [x.strip() for x in next(csv.reader(handle))]
    if not header:
        raise ValueError(f"Missing SDC Fisher-Z header: {path}")
    cols = [name.casefold() or f"unnamed: {i}" for i, name in enumerate(header)]
    if len(set(cols)) != len(cols):
        raise ValueError(f"Duplicate column names in {path}: {header}")
    tab = pd.read_csv(path, header=0, names=cols, dtype=str, encoding="utf-8-sig")
    candidates = [c for c in cols if c in {
        "id","subject_id","selected_id","patient_id","participant_id","sub_id",
        "subject","subjectid","patientid","code_n"}]
    if options.sdc_id_col:
        candidates = [options.sdc_id_col.strip().casefold()]
    elif not candidates and cols[0] == "unnamed: 0":
        candidates = [cols[0]]
    if len(candidates) != 1 or candidates[0] not in tab:
        raise ValueError(f"Ambiguous SDC subject IDs. Provide --sdc-id-col; actual headers: {header}")
    idcol = candidates[0]
    ids = pd.Index(normalize_id(tab.pop(idcol)), name="id")
    if not len(ids) or ids.hasnans or not ids.is_unique:
        raise ValueError(f"Missing, duplicate, or empty SDC patient IDs: {path}")
    if idcol=="unnamed: 0" and not options.sdc_id_col and list(ids)==list(map(str,range(len(ids)))):
        raise ValueError("SDC Fisher-Z first column looks like a row number; supply the patient ID column.")
    tab.index = ids

    def token(value):
        return re.sub(r"[^a-z0-9]+", "", value.casefold())
    def labels(value):
        # Allow known output-field decorations, retaining receptor, tracer, sample and study.
        name = re.sub(r"^(?:sdc[_ -]nt[_ -](?:fisher[_ -]?z[_ -])?|sdc[_ -]|fisher[_ -]?z[_ -])", "", value, flags=re.I)
        name = re.sub(r"(?:[_ -](?:4s156|s156|fisher[_ -]?z))+$", "", name, flags=re.I)
        return {token(value), token(name)}
    specified = {}
    for item in options.sdc_map:
        target, sep, source = item.partition("=")
        target, source = target.strip().casefold(), source.strip().casefold()
        if not sep or target not in features or target in specified or source not in tab:
            raise ValueError(f"Invalid --sdc-map {item!r}. Expected TARGET=SOURCE. Targets: {features}; columns: {list(tab)}")
        specified[target] = source
    mapped = dict(specified)
    for key in features:
        if key not in mapped:
            hits = [c for c in tab if token(key) in labels(c)]
            if len(hits) != 1:
                raise ValueError(f"No unique SDC Fisher-Z column for {key!r}. Matches: {hits}. "
                                 f"Use --sdc-map '{key}=ACTUAL_COLUMN' after checking the study template. Columns: {list(tab)}")
            mapped[key] = hits[0]
    if len(set(mapped.values())) != len(features):
        raise ValueError(f"SDC map columns not unique: {mapped}")
    data = tab[[mapped[f] for f in features]].copy()
    data.columns = features
    data = data.astype(float)  # retain round-trip precision of stored Fisher Z coefficients
    if np.isinf(data.to_numpy()).any():
        raise ValueError(f"Infinite Fisher Z detected in {path}: check upstream spatial extraction.")
    return data, {f: header[cols.index(mapped[f])] for f in features}, idcol


def load_sdc12_inputs(args):
    import importlib
    from pathlib import Path
    import pandas as pd
    from hashlib import sha256

    m11 = importlib.import_module("11_fold_effects_freeze9")
    # Verify historic input/assignment fingerprints and reapply the archived mean-SDC computation.
    branches, folds, _, _ = m11.load_archives(args)
    up = importlib.import_module("09_cv_mean_sdc").get_upstream()
    nine = list(m11.FREEZE_NINE_FEATURES)
    sdc_path = Path(args.sdc_nt_csv).resolve()
    if not sdc_path.is_file():
        raise FileNotFoundError(f"SDC Fisher-Z file not found: {sdc_path}")
    z, mapping, idcol = _read_sdc12_features(sdc_path, nine, args, up["06"].normalize_id)
    common = [c for c in branches["ABS",11]["covariates"] if c != "mean_fdc"]
    if len(common)!=10 or branches["ABS",12]["covariates"] != branches["ABS",11]["covariates"]+["mean_sdc"]:
        raise ValueError("Archived common clinical/CST covariates differ from the prior FDC run.")
    can_use = {10:common, 11:common+["mean_sdc"]}
    frames, audit = {}, {}
    roster = pd.Index(folds.id.unique())
    if not roster.isin(z.index).any():
        raise ValueError(f"No SDC Fisher Z patient IDs match the archived folds. Recheck {sdc_path} and the ID field.")
    for t in ("m3","m6","m12"):
        orig = branches["ABS",11]["frames"][t]
        signed = branches["SIGNED",11]["frames"][t]
        sdc_augmented = branches["ABS",12]["frames"][t]
        out = orig[[t+"_mrs", *common]].copy()
        out["mean_sdc"] = sdc_augmented["mean_sdc"].reindex(out.index)
        for name, mat in (("SDC",z),("ABS",orig),("SIGNED",signed)):
            out = out.join(mat[nine].add_prefix(name+"__"), how="left", validate="one_to_one")
        frames[t] = out
        audit[t] = {"visit_roster":len(out), "matched_sdc_ids":int(out.index.isin(z.index).sum()),
                    "available_nine":{name:int(out[[name+"__"+c for c in nine]].notna().all(axis=1).sum())
                                      for name in ("SDC","ABS","SIGNED")}}
        if not audit[t]["available_nine"]["SDC"]:
            raise ValueError(f"{t}: no patients complete on the nine SDC Fisher-Z features.")
    qc = dict(sdc_fisher_z_file=str(sdc_path), sha256=sha256(sdc_path.read_bytes()).hexdigest(),
              sdc_id_column=idcol, sdc_column_mapping=mapping, n_sdc_rows=len(z), n_archived_patients=len(roster),
              n_sdc_ids_outside_discovery_roster=int((~z.index.isin(roster)).sum()), by_timepoint=audit)
    return frames, folds, nine, can_use, up, qc

from concurrent.futures import ProcessPoolExecutor

_PAIRED = {}


def _paired_init(frames, split, covs, features):
    source = importlib.import_module("10_cv_signed_fdc")
    # 09 uses the same original models and treats mean_sdc as continuous.
    _PAIRED.update(frames=frames, split=split, covs=covs, features=list(features),
                   up=source.sdc.get_upstream(), cv=importlib.import_module("cv_models"),
                   ordinal=importlib.import_module("11_fold_effects_freeze9")._effect_ordinal)


def _paired_one(key):
    adj, t, repeat, fold = key
    state = _PAIRED
    data = state["frames"][adj, t]
    labels = state["split"][repeat].loc[data.index]
    train, test = data.loc[labels.ne(fold)], data.loc[labels.eq(fold)]
    cov = state["covs"][adj]
    outcome = t + "_mrs"
    m3 = train[[outcome, *cov]].copy()
    held = test[[outcome, *cov]].copy()
    y_test = held[outcome].astype(int).to_numpy()
    losses = pd.DataFrame(index=test.index)
    feature_names = state["features"]
    base = dict(timepoint=t, adjustment=adj, repeat=repeat, fold=fold)
    diag_rows, pca_rows = [], []
    baseline_aic = np.nan
    for mode in ("base", "ABS", "SIGNED", "SDC"):
        diag = dict(**base, model=mode, n_train=len(train), n_test=len(test),
                    n_predicted=0, status="failed", reason="", warnings="", dropped="",
                    or_per_train_sd=np.nan, delta_aic=np.nan, aic=np.nan)
        losses["loss_" + mode] = np.nan
        try:
            if len(train) < 20 or test.empty:
                raise ValueError("Insufficient training cases or empty paired test fold")
            terms = list(cov)
            if mode != "base":
                cols = [mode + "__" + f for f in feature_names]
                x = train[cols].set_axis(feature_names, axis=1)
                xt = test[cols].set_axis(feature_names, axis=1)
                if (x.nunique() <= 1).any():
                    raise ValueError("At least one of the nine training features is constant")
                scores, scores_test, records = state["cv"]._project_pc(x, xt, feature_names, state["up"]["05"])
                w = np.asarray([r["weight"] for r in records])
                cosine = float(w.sum() / (np.sqrt(len(w)) * np.linalg.norm(w)))
                # An ambiguous sign has no influence on ordinal probabilities.
                sign = -1 if cosine < -1e-8 else 1
                for row in records:
                    pca_rows.append(dict(**base, mode=mode, **dict(row, weight=row["weight"] * sign),
                                         ambiguous_orientation=abs(cosine) <= 1e-8))
                m3["pc1"] = sign * scores
                held["pc1"] = sign * scores_test
                terms.append("pc1")
            model = state["up"]["06"]
            y, design, dropped = model.build_design(m3, outcome, terms)
            if not y.index.equals(m3.index) or ("mean_sdc" in terms and "mean_sdc" not in design):
                raise ValueError("Invalid paired training rows or mean SDC dropped from model")
            if mode != "base" and ("pc1" not in design or not np.allclose(
                    design.pc1, (m3.pc1-m3.pc1.mean()) / m3.pc1.std(ddof=1))):
                raise ValueError("Expanded model PC1 was not standardized per one training SD")
            fit, warns = state["ordinal"](y, design)
            aic = float(2*len(fit.params)-2*fit.llf)
            diag["aic"] = aic
            if mode == "base":
                baseline_aic = aic
            else:
                diag["delta_aic"] = aic - baseline_aic
                if abs(cosine) > 1e-8:
                    diag["or_per_train_sd"] = float(np.exp(fit.params["pc1"]))
            x_test, bad = state["cv"]._test_design(m3, held, terms, design.columns, model)
            prob = pd.DataFrame(np.nan,index=test.index,columns=range(7))
            valid_ids = bad.index[bad.eq("")]
            if len(valid_ids):
                levels = sorted(y.unique().astype(int))
                probs = np.asarray(fit.model.predict(fit.params, exog=x_test.loc[valid_ids]))
                if probs.shape != (len(valid_ids),len(levels)):
                    raise ValueError("Unexpected held-out ordinal probability dimensions")
                valid = ((probs >= 0).all(axis=1) & (probs <= 1).all(axis=1)
                         & np.isclose(probs.sum(axis=1),1.,rtol=0,atol=1e-8))
                bad.loc[valid_ids[~valid]] = "Invalid ordinal probabilities"
                prob.loc[valid_ids[valid],:] = 0.
                prob.loc[valid_ids[valid],levels] = probs[valid]
            unseen = ~held[outcome].isin(train[outcome].unique())
            bad.loc[unseen] = "Observed mRS absent from training categories"
            ok = bad.eq("").to_numpy()
            actual = prob.to_numpy()[np.arange(len(test)), y_test]
            losses.loc[ok,"loss_" + mode] = -np.log(np.maximum(actual[ok], np.finfo(float).eps))
            diag.update(n_predicted=int(ok.sum()), warnings=warns, dropped=";".join(dropped),
                        status="ok" if ok.all() else ("incomplete" if ok.any() else "failed"),
                        reason="; ".join(f"{msg} ({n})" for msg,n in bad.loc[~ok].value_counts().items()))
        except state["cv"].FIT_ERRORS as exc:
            diag["reason"] = str(exc)
        diag_rows.append(diag)

    losses["paired_ok"] = losses.notna().all(axis=1)
    losses["id"] = test.index
    losses["y"] = y_test
    count = int(losses.paired_ok.sum())
    for row in diag_rows:
        row["n_paired_predicted"] = count
    return losses.assign(**base).reset_index(drop=True), diag_rows, pca_rows


def run_paired_cv(frames, assignments, cov_by_adj, features, jobs=30):
    """Compare fixed-nine scores and a shared baseline on one common test roster per fold."""
    if (len(set(features)) != 9 or len(features) != 9 or jobs < 1
            or assignments.duplicated(["id","repeat"]).any()):
        raise ValueError("Require nine unique features, positive jobs and unique patient/repeat folds")
    split = assignments.pivot(index="id", columns="repeat", values="fold")
    if split.empty or split.isna().any().any():
        raise ValueError("Missing archived fold assignments")
    for repeat in split:
        if set(split[repeat]) != set(range(1, 6)):
            raise ValueError(f"Repeat {repeat} does not contain all five folds")
    for (adj, t), data in frames.items():
        cov = cov_by_adj[adj]
        if "mean_fdc" in cov or "pc1" in cov or len(set(cov)) != len(cov):
            raise ValueError(f"Invalid common baseline in {adj}")
        required = [t+"_mrs", *cov, *(m+"__"+f for m in ("ABS","SIGNED","SDC") for f in features)]
        valid_y = data[t+"_mrs"].isin(range(7))
        if (not data.index.is_unique or not data.index.isin(split.index).all() or not valid_y.all()
                or data[required].replace([np.inf,-np.inf],np.nan).isna().any().any()):
            raise ValueError(f"Expected a unique, complete matched input frame for {adj}/{t}")
    args = (frames, split, cov_by_adj, features)
    tasks = [(adj,t,r,k) for r in sorted(split) for k in range(1,6) for adj,t in frames]
    if not tasks:
        raise ValueError("No comparison tasks")
    preds, diag, loadings = [], [], []
    def collect(results):
        for i, (frame, records, weights) in enumerate(results, start=1):
            preds.append(frame)
            diag.extend(records)
            loadings.extend(weights)
            if i % 15 == 0 or i == len(tasks):
                print(f"Paired CV: {i}/{len(tasks)} folds", flush=True)
    if jobs == 1:
        _paired_init(*args)
        collect(map(_paired_one, tasks))
    else:
        with ProcessPoolExecutor(max_workers=min(jobs,len(tasks)), initializer=_paired_init, initargs=args) as pool:
            collect(pool.map(_paired_one,tasks))
    return pd.concat(preds,ignore_index=True), pd.DataFrame(diag), pd.DataFrame(loadings)

def fit_full_sdc(frames, cov_by_version, upstream, out):
    """Freeze one outcome-independent SDC PC1, then fit six paired ordinal models."""
    import importlib
    from pathlib import Path
    import numpy as np
    import pandas as pd

    previous = importlib.import_module("11_fold_effects_freeze9")
    original_models = importlib.import_module("cv_models")
    core = importlib.import_module("08_run_repeated_cv")
    model_with_sdc = importlib.import_module("09_cv_mean_sdc").get_upstream()["06"]
    tags = ("m3", "m6", "m12")
    names = list(previous.FREEZE_NINE_FEATURES)
    columns = ["SDC__" + name for name in names]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_tag = {tag: frames[tag][columns].set_axis(names, axis=1) for tag in tags}
    _, pooled = previous._freeze_matrices(by_tag, names, "SDC", tags)
    pooled = pooled.sort_index()
    clean = pooled.dropna()
    if len(clean) < 2 or (clean.nunique() < 2).any():
        raise ValueError("Full SDC PCA needs complete patients and nine varying SDC features.")
    _, raw, records = original_models._project_pc(clean, pooled, names, upstream["05"])
    params = pd.DataFrame(records).set_index("feature").loc[names]
    sign, cosine = previous.pc_anchor_direction(params.weight, names)
    if sign == 0:
        raise ValueError("Full SDC PC1 is orthogonal to the nine-map orientation reference.")
    raw = raw * sign
    weight = params.weight * sign
    center, scale = float(raw.mean()), float(raw.std(ddof=1))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid full SDC PC1 standard deviation.")
    score = ((raw - center) / scale).rename("pc1")
    raw_weight = weight / params.scale
    raw_intercept = -float((weight * (params["mean"] / params.scale + params.pca_center)).sum())
    unit_weight = raw_weight / scale
    unit_intercept = (raw_intercept - center) / scale
    if (not np.allclose(clean @ raw_weight + raw_intercept, raw.loc[clean.index], rtol=1e-8, atol=1e-9)
            or not np.allclose(clean @ unit_weight + unit_intercept, score.loc[clean.index], rtol=1e-8, atol=1e-9)):
        raise ValueError("Frozen SDC formula disagrees with PCA-projected discovery scores.")

    formula_id = "SDC_pooled_fixed9"
    formula = pd.DataFrame(dict(feature=names, feature_order=np.arange(1, len(names)+1),
        mode="SDC", formula_id=formula_id, formula_scope="pooled",
        fisher_z_mean=params["mean"].values, fisher_z_scale_ddof0=params.scale.values,
        pca_center_z=params.pca_center.values, oriented_pc1_weight=weight.values,
        raw_fisher_z_weight=raw_weight.values, raw_pc1_intercept=raw_intercept,
        raw_pc1_mean=center, raw_pc1_sd_ddof1=scale,
        unit_pc1_fisher_z_weight=unit_weight.values, unit_pc1_intercept=unit_intercept))
    summary = pd.DataFrame([dict(formula_id=formula_id, mode="SDC", formula_scope="pooled",
        n_roster=len(pooled), n_pca=len(clean), n_missing_any9=len(pooled)-len(clean),
        explained_ratio=float(params.pc1_explained_variance.iloc[0]), raw_pc1_mean=center,
        raw_pc1_sd_ddof1=scale, orientation_multiplier=sign,
        oriented_cosine_equal_positive9=abs(cosine))])
    patient_scores = pd.DataFrame(dict(id=pooled.index, formula_id=formula_id,
        complete_nine=score.notna().to_numpy(), pc1=raw.to_numpy(), pc1_in_frozen_sd=score.to_numpy()))
    core.write_csv(out/"sdc_frozen9_formula.csv", formula)
    core.write_csv(out/"sdc_frozen9_status.csv", summary)
    core.write_csv(out/"sdc_frozen9_scores.csv", patient_scores)

    rows = []
    for tag in tags:
        frame = frames[tag]
        outcome = tag + "_mrs"
        for n, cov in cov_by_version.items():
            model = model_with_sdc if "mean_sdc" in cov else upstream["06"]
            valid_y = model.valid_mrs(frame[outcome]).notna()
            row = dict(timepoint=tag, mode="SDC", formula_id=formula_id,
                       base_terms=n, extended_terms=n+1, n_roster=len(frame), n_valid_mrs=int(valid_y.sum()),
                       n_score_and_mrs=int((valid_y & score.reindex(frame.index).notna()).sum()))
            try:
                effect = previous.fit_score_effect(frame, outcome, cov, score, model)
                row.update(effect)
                ci = [effect[k] for k in ("or_per_input_unit", "or_per_input_unit_wald_low",
                                          "or_per_input_unit_wald_high")]
                if not np.isfinite(ci).all():
                    raise ValueError("Nonfinite OR or 95% Wald interval.")
                row.update(status="ok", reason="")
            except (ValueError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
                row.update(status="failed", reason=str(exc))
            rows.append(row)
    models = pd.DataFrame(rows)
    core.write_csv(out/"sdc_discovery_frozen9_models.csv", models)
    return models, summary

def comparison_samples(frames, cov_by_version, features, upstream):
    common, counts = {}, []
    for tag, frame in frames.items():
        y = tag + "_mrs"
        target = upstream["06"].valid_mrs(frame[y])
        blocks = {mode:[mode+"__"+f for f in features] for mode in ("ABS", "SIGNED", "SDC")}
        has = {mode:np.isfinite(frame[cols].to_numpy(dtype=float)).all(axis=1) for mode,cols in blocks.items()}
        for n, cov in cov_by_version.items():
            eligible = target.notna() & frame[cov].replace([np.inf,-np.inf],np.nan).notna().all(axis=1)
            paired = eligible & has["ABS"] & has["SIGNED"] & has["SDC"]
            use = [y, *cov, *[v for cols in blocks.values() for v in cols]]
            common[n,tag] = frame.loc[paired,use].assign(**{y:target.loc[paired].astype(int)})
            counts.append(dict(timepoint=tag, adjustment=n, n_roster=len(frame), n_clinical_outcome=int(eligible.sum()),
                               n_ABS=int((eligible & has["ABS"]).sum()), n_SIGNED=int((eligible & has["SIGNED"]).sum()),
                               n_SDC=int((eligible & has["SDC"]).sum()), n_paired=int(paired.sum())))
    return common, pd.DataFrame(counts)


def summarize_paired(oof, common, assignments):
    # Equal patient weight: average losses over repeats within each patient first.
    # The interval conditions on the fitted OOF predictions, without refitting folds.
    loss_cols = ["loss_base", "loss_ABS", "loss_SIGNED", "loss_SDC"]
    repeats = sorted(assignments["repeat"].unique())
    rows, by_repeat = [], []
    rng = np.random.default_rng(20261206)
    for (n,tag), roster in common.items():
        sub = oof.loc[(oof.adjustment==n) & (oof.timepoint==tag)]
        ids = set(roster.index)
        if (sub.duplicated(["id","repeat"]).any() or len(sub)!=len(ids)*len(repeats)
                or set(sub["repeat"])!=set(repeats) or not all(set(g.id)==ids for _,g in sub.groupby("repeat"))):
            raise ValueError(f"OOF predictions and the intended patient roster differ: {n}/{tag}")
        good = sub.loc[sub.paired_ok & np.isfinite(sub[loss_cols]).all(axis=1)].copy()
        good["SDC_minus_ABS"] = good.loss_SDC-good.loss_ABS
        good["SDC_minus_SIGNED"] = good.loss_SDC-good.loss_SIGNED
        for r in repeats:
            g=good.loc[good["repeat"]==r]
            by_repeat.append(dict(adjustment=n,timepoint=tag,repeat=r,n_paired=len(g),n_planned=len(ids),
                                  **g[loss_cols+["SDC_minus_ABS","SDC_minus_SIGNED"]].mean().to_dict()))
        complete = len(good)==len(sub)
        row=dict(adjustment=n,timepoint=tag,n_patients=len(ids),n_repeats=len(repeats),
                 n_valid_oof=len(good),n_planned_oof=len(sub),complete=complete)
        for col in loss_cols:
            row[col]=good[col].mean() if complete else np.nan
        for m in ("ABS","SIGNED","SDC"):
            row["gain_"+m]=row["loss_base"]-row["loss_"+m]
        for m in ("ABS","SIGNED"):
            row["SDC_minus_"+m]=row["loss_SDC"]-row["loss_"+m]
            row[m+"_ci_low"]=row[m+"_ci_high"]=np.nan
        if complete and len(ids)>1:
            diff=good.groupby("id",sort=True)[["SDC_minus_ABS","SDC_minus_SIGNED"]].mean().to_numpy()
            boot=np.empty((2000,2))
            for start in range(0,len(boot),32):
                size=min(32,len(boot)-start)
                idx=rng.integers(0,len(diff),size=(size,len(diff)))
                boot[start:start+size]=diff[idx].mean(axis=1)
            for j,m in enumerate(("ABS","SIGNED")):
                row[m+"_ci_low"],row[m+"_ci_high"]=np.quantile(boot[:,j],[.025,.975])
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(by_repeat)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_sdc12_args(parser)
    base_dir=Path(__file__).resolve().parent.parent
    parser.add_argument("--jobs",type=int,default=30)
    parser.add_argument("--repeats",type=int,default=20)
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--output-root",type=Path,default=base_dir/"results_sdc_vs_fdc9")
    a=parser.parse_args()
    if a.jobs<1 or not 1<=a.repeats<=20:
        parser.error("Require positive jobs and 1..20 repeats")
    frames,folds,nine,cov,up,qc=load_sdc12_inputs(a)
    assignments=folds.loc[folds["repeat"].le(a.repeats)].copy()
    if set(assignments["repeat"])!=set(range(1,a.repeats+1)) or any(set(g.fold)!=set(range(1,6)) for _,g in assignments.groupby("repeat")):
        raise ValueError("The archived assignments do not contain all requested five-fold repeats.")
    common,counts=comparison_samples(frames,cov,nine,up)
    print("SDC Fisher Z:",a.sdc_nt_csv,flush=True)
    for n,cols in cov.items(): print("Baseline",n,cols,flush=True)
    print(counts.to_string(index=False),flush=True)
    if a.check_only: return 0 if counts.n_paired.gt(0).all() else 2
    core=importlib.import_module("08_run_repeated_cv")
    out=a.output_root/("sdc_vs_fdc9_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True,exist_ok=False)
    meta=dict(status="started",sdc_csv=str(a.sdc_nt_csv),signed_run=str(a.run_dir),features=list(nine),
              covariates={str(n):c for n,c in cov.items()},repeats=a.repeats,folds=5,
              source_sha256=core.sha256(Path(__file__)),input_qc=qc,
              estimand="mean per-patient held-out ordinal log loss; SDC minus FDC, positive favors FDC",
              interval="percentile bootstrap of patient mean paired held-out differences, 2000 draws, seed 20261206; conditional on existing fits and fixed nine-map panel")
    core.write_json(out/"run_manifest.json",meta)
    core.write_csv(out/"sample_counts.csv",counts)
    print("Output:",out.resolve(),flush=True)
    issues=[]
    try:
        models,_=fit_full_sdc(frames,cov,up,out)
        print("Full SDC models:")
        print(models.reindex(columns=["timepoint","base_terms","n_model","or_per_input_unit","or_per_input_unit_wald_low","or_per_input_unit_wald_high","delta_aic","status"]).to_string(index=False))
        if not models.status.eq("ok").all(): issues.append("Inspect sdc_discovery_frozen9_models.csv for nonestimable full fits.")
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as exc:
        issues.append("Full SDC PCA/fit: "+str(exc))
    if counts.n_paired.eq(0).any():
        issues.append("No common patients in at least one group: inspect sample_counts.csv.")
    else:
        oof,diagnostics,weights=run_paired_cv(common,assignments,cov,nine,jobs=a.jobs)
        core.write_csv(out/"paired_oof.csv",oof)
        core.write_csv(out/"fold_diagnostics.csv",diagnostics)
        expanded=diagnostics.loc[diagnostics.model.ne("base")]
        interval=[]
        for (n,t,mode),g in expanded.groupby(["adjustment","timepoint","model"], sort=False):
            row=dict(adjustment=n,timepoint=t,mode=mode,n_planned=len(g))
            for field in ("or_per_train_sd","delta_aic"):
                v=g[field].replace([np.inf,-np.inf],np.nan).dropna()
                row[field+"_n"]=len(v)
                for name,quantile in (("median",.5),("p025",.025),("p975",.975)):
                    row[field+"_"+name]=v.quantile(quantile) if len(v) else np.nan
            interval.append(row)
        core.write_csv(out/"fold_effect_intervals.csv",pd.DataFrame(interval))
        core.write_csv(out/"fold_weights.csv",weights)
        summary,rr=summarize_paired(oof,common,assignments)
        core.write_csv(out/"paired_by_repeat.csv",rr)
        core.write_csv(out/"paired_comparison.csv",summary)
        print("\nPaired OOF: positive SDC_minus_FDC favors FDC")
        print(summary[["timepoint","adjustment","n_patients","complete","gain_SDC","gain_ABS","gain_SIGNED","SDC_minus_ABS","ABS_ci_low","ABS_ci_high","SDC_minus_SIGNED","SIGNED_ci_low","SIGNED_ci_high"]].to_string(index=False,float_format=lambda x:f"{x:.6f}"))
        if not summary.complete.all(): issues.append("Incomplete paired coverage: see fold_diagnostics.csv and paired_by_repeat.csv.")
    meta.update(status="finished_with_diagnostics" if issues else "completed",issues=issues)
    core.write_json(out/"run_manifest.json",meta)
    for issue in issues: print("CHECK:",issue)
    print("Results:",out.resolve(),flush=True)
    return 2 if issues else 0

if __name__=="__main__":
    sys.exit(main())
