"""Audit covariates for the exact C3 comparison cohorts without fitting models."""
from __future__ import annotations

import pandas as pd


REPORTS = ("covariate_cohort_counts.csv", "covariate_missingness.csv", "covariate_descriptives.csv")


def write_covariate_report(out, cohorts, covariates, categorical):
    counts, missingness, descriptive = [], [], []
    for analysis, stratum, tag, frame, common_ids, samples, joint_ids in cohorts:
        outcome = f"{tag}_mrs"
        observed = frame.loc[frame[outcome].notna(), covariates]
        common = observed.loc[observed.index.isin(common_ids)]
        included = samples[covariates]
        if not included.index.is_unique or not included.index.isin(common.index).all():
            raise ValueError(f"{analysis}/{stratum}/{tag}: model patients fall outside the eligible roster.")
        complete = observed.notna().all(axis=1)
        complete_common = common.notna().all(axis=1)
        joint_complete = complete if joint_ids is None else complete & observed.index.isin(joint_ids)
        expected = common.index[joint_complete.reindex(common.index)]
        if len(expected) != len(included) or not included.index.isin(expected).all():
            raise ValueError(f"{analysis}/{stratum}/{tag}: the covariate audit does not reproduce the sample.")
        complete_included = included.notna().all(axis=1)
        prefix = dict(analysis=analysis, stratum=stratum, timepoint=tag)
        n_included = len(included)
        counts.append(dict(
            **prefix, n_roster=len(frame), n_valid_mrs=len(observed), n_covariates=len(covariates),
            n_valid_mrs_complete_covariates=int(complete.sum()),
            n_valid_mrs_missing_any_covariate=int((~complete).sum()),
            n_valid_mrs_complete_covariates_all_models=int(joint_complete.sum()),
            n_valid_mrs_common_features=len(common),
            n_common_features_complete_covariates=int(complete_common.sum()),
            n_common_features_complete_covariates_all_models=len(expected),
            n_included=n_included, n_included_missing_any_covariate=int((~complete_included).sum()),
            all_included_covariates_present=bool(complete_included.all()) if n_included else None,
        ))
        for covariate in covariates:
            for population, data in (("valid_mrs", observed), ("common_features", common), ("included", included)):
                n_missing = int(data[covariate].isna().sum())
                missingness.append(dict(**prefix, covariate=covariate, population=population,
                                        n_total=len(data), n_available=len(data)-n_missing,
                                        n_missing=n_missing, missing_pct=100*n_missing/len(data) if len(data) else None))
            values = included[covariate].dropna()
            base = dict(**prefix, covariate=covariate, n_included=n_included, n_available=len(values))
            if covariate in categorical:
                if values.empty:
                    descriptive.append(dict(**base, kind="categorical"))
                for level, count in values.value_counts().items():
                    descriptive.append(dict(**base, kind="categorical", level=level, n_level=int(count),
                                            level_pct=100*count/len(values)))
            else:
                descriptive.append(dict(**base, kind="continuous", mean=values.mean(), sd=values.std(ddof=1),
                                        median=values.median(), q1=values.quantile(0.25), q3=values.quantile(0.75)))
    for name, rows in zip(REPORTS, (counts, missingness, descriptive)):
        pd.DataFrame(rows).to_csv(out / name, index=False, encoding="utf-8-sig")


def shared_covariate_report(out, analysis, reference, pca_ids, models, covariates, model):
    cohorts = [(analysis, "shared", tag, frame, pca_ids, models[tag], None) for tag, frame in reference.items()]
    write_covariate_report(out, cohorts, covariates, model.known_categorical_covariates)
