"""Describe conditional FDC/SDC PC1 associations on matched cases within each visit."""
from __future__ import annotations

from math import erfc, exp, sqrt
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def _complete_sample(frame, outcome, covariates, paired, model):
    sample = frame[[outcome, *covariates, *paired]].copy()
    sample[outcome] = model.valid_mrs(sample[outcome])
    for term in [*covariates, *paired]:
        raw = sample[term]
        if term in model.known_categorical_covariates:
            sample[term] = raw.where(~raw.isin([np.inf, -np.inf, ""]))
        else:
            sample[term] = pd.to_numeric(raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
    return sample.dropna()


def _fit_scores(engine, sample, features, pca, rows):
    for modality, term in engine.SCORES.items():
        matrix = sample[[f"{modality}__{feature}" for feature in features]].set_axis(features, axis=1)
        if len(matrix) < 20 or matrix.nunique().lt(2).any():
            raise ValueError(f"{modality} PCA: fewer than 20 paired cases or a constant map.")
        score, _, weights = engine.cv._project_pc(matrix, matrix, features, pca)
        loadings = pd.Series({record["feature"]: record["weight"] for record in weights})
        sign, cosine = engine.EFFECTS.pc_anchor_direction(loadings, features)
        sample[term] = score * (sign or 1)
        rows[modality]["anchor_cosine"] = cosine
        rows[modality]["orientation_defined"] = bool(sign)
        rows[modality]["pc1_explained_variance"] = float(weights[0]["pc1_explained_variance"])


def _wald_values(fit, term):
    beta = float(fit.params[term])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        se = float(fit.bse[term])
    if not np.isfinite([beta, se]).all() or se <= 0:
        raise ValueError("The joint model has no positive finite Wald standard error.")
    z95 = 1.959963984540054
    odds, lower, upper = (exp(value) for value in (beta, beta - z95 * se, beta + z95 * se))
    if lower <= 0:
        raise ValueError("The joint model odds ratio confidence limits are numerically unstable.")
    return dict(beta_per_pc1_sd=beta, se_per_pc1_sd=se, or_higher_mrs=odds, or_ci95_low=lower,
                or_ci95_high=upper, p_wald=erfc(abs(beta / se) / sqrt(2)))


def write_conditional_associations(engine, data, features, covariates, out):
    """Save in-sample nested ordinal effects for the two fixed PCs and their joint model.

    Separate StandardScaler/PCA fits use the same complete patients at each visit.
    Predictive gain is evaluated separately in the held-out analysis.
    """
    features, covariates = list(features), list(covariates)
    if len(set(features)) != len(features) or len(features) < 2:
        raise ValueError("At least two distinct maps are needed for the conditional PC1 analysis.")
    score_terms = list(engine.SCORES.values())
    if len(set(covariates)) != len(covariates) or set(score_terms) & set(covariates):
        raise ValueError("Conditional baseline covariates must be distinct from the two PC1 terms.")
    paired = engine.paired_features(features)
    if set(data) != set(engine.TAGS):
        raise ValueError("The three C3 visit frames are required for conditional associations.")
    upstream = engine.CORE.get_upstream()
    model = upstream["06"]
    model.known_continuous_covariates.update([*score_terms, "mean_fdc", "mean_sdc"])
    fit_errors = engine.cv.FIT_ERRORS
    results = []
    numeric_fields = ("anchor_cosine", "pc1_explained_variance", "beta_per_pc1_sd", "se_per_pc1_sd",
                      "or_higher_mrs", "or_ci95_low", "or_ci95_high", "p_wald", "llf_reduced",
                      "llf_joint", "lrt_chi2", "p_lrt", "aic_reduced", "aic_joint", "delta_aic")

    for tag in engine.TAGS:
        outcome = f"{tag}_mrs"
        frame = data[tag]
        if not frame.index.is_unique or not frame.columns.is_unique:
            raise ValueError(f"{tag}: conditional associations require unique IDs and column names.")
        sample = _complete_sample(frame, outcome, covariates, paired, model)
        rows = {}
        for modality, conditional_on in (("FDC", "SDC"), ("SDC", "FDC")):
            rows[modality] = dict(
                timepoint=tag, n_maps=len(features), n_visit=len(frame), n_matched=len(sample),
                n_mrs_levels=int(sample[outcome].nunique()), added_modality=modality,
                reduced_model=conditional_on, extended_model="JOINT", pca_scope="paired cases within visit",
                or_unit="one paired visit PC1 SD", orientation_defined=False,
                status="failed", reason="", dropped_terms="", reduced_warnings="", joint_warnings="",
                **dict.fromkeys(numeric_fields, np.nan),
            )
        results.extend(rows.values())

        try:
            _fit_scores(engine, sample, features, upstream["05"], rows)
            outcome_values, design, dropped = model.build_design(sample, outcome, [*covariates, *score_terms])
            if not outcome_values.index.equals(sample.index) or not set(score_terms) <= set(design):
                raise ValueError("The joint model changed the paired sample or omitted a PC1 term.")
            requested_means = {"mean_fdc", "mean_sdc"} & set(covariates)
            if not requested_means <= set(design):
                raise ValueError("A requested global disconnection mean is not estimable.")
            for row in rows.values():
                row["dropped_terms"] = ";".join(dropped)
            joint, joint_warnings = engine.EFFECTS._effect_ordinal(outcome_values, design)
        except fit_errors as exc:
            for row in rows.values():
                row["reason"] = str(exc)
            continue

        for modality, term in engine.SCORES.items():
            row = rows[modality]
            row["joint_warnings"] = joint_warnings
            row["llf_joint"] = float(joint.llf)
            row["aic_joint"] = 2 * (len(joint.params) - joint.llf)
            reasons = []
            try:
                reduced, reduced_warnings = engine.EFFECTS._effect_ordinal(outcome_values, design.drop(columns=term))
                row["reduced_warnings"] = reduced_warnings
                if len(joint.params) != len(reduced.params) + 1 or joint.llf < reduced.llf - 1e-4:
                    raise ValueError("Nested models failed the parameter count or likelihood check.")
                lr = max(0.0, 2 * (joint.llf - reduced.llf))
                aic_reduced = 2 * (len(reduced.params) - reduced.llf)
                row.update(llf_reduced=float(reduced.llf), lrt_chi2=lr, p_lrt=erfc(sqrt(lr / 2)),
                           aic_reduced=aic_reduced, delta_aic=row["aic_joint"] - aic_reduced)
            except fit_errors as exc:
                reasons.append(str(exc))
            try:
                if not row["orientation_defined"]:
                    raise ValueError("The equal-positive PC1 anchor does not define an OR direction.")
                row.update(_wald_values(joint, term))
            except fit_errors as exc:
                reasons.append(str(exc))
            row["reason"] = " | ".join(reasons)
            n_estimates = sum(np.isfinite(row[key]) for key in ("p_wald", "p_lrt"))
            row["status"] = ("failed", "partial", "ok")[n_estimates]

    table = pd.DataFrame(results)
    for field in ("p_lrt", "p_wald"):
        p = table[field]
        adjusted = multipletests(p.fillna(1.0), method="holm")[1]
        table[f"{field}_holm_6"] = pd.Series(adjusted, index=p.index).where(p.notna())
    engine.CORE.write_csv(Path(out) / "conditional_associations.csv", table)
    return table
