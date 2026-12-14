"""Voxel incidence comparisons for two independent lesion groups."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import chi2


def _nonnegative_integers(values, name):
    values = np.asarray(values)
    if values.dtype.kind not in 'iuf' or np.any(values < 0):
        raise ValueError(f'{name} must contain nonnegative integers.')
    if values.dtype.kind == 'f' and (not np.isfinite(values).all() or np.any(values != np.floor(values))):
        raise ValueError(f'{name} must contain nonnegative integers.')
    return values


def fisher_exact_voxels(counts, ns):
    """Two-sided probability-order Fisher exact P values for (group, voxel) counts.

    Under fixed margins the group-2 count follows a hypergeometric law. All
    voxels with the same pooled lesion count use the same exact distribution.
    """
    counts = _nonnegative_integers(counts, 'Lesion counts')
    ns = _nonnegative_integers(ns, 'Group sizes')
    if ns.shape != (2,) or counts.ndim != 2 or counts.shape[0] != 2 or np.any(ns == 0):
        raise ValueError('Fisher testing requires counts of shape (2, V) and two positive group sizes.')
    if np.any(counts > ns[:, None]):
        raise ValueError('Voxel lesion counts exceed their group sizes.')
    p = np.empty(counts.shape[1], dtype=float)
    if not p.size:
        return p
    n1, n2 = map(int, ns)
    total = counts[0].astype(np.int64) + counts[1].astype(np.int64)
    order = np.argsort(total, kind='stable')
    boundaries = np.r_[0, np.flatnonzero(np.diff(total[order])) + 1, len(order)]
    log_factorial = gammaln(np.arange(n1 + n2 + 1, dtype=float) + 1.0)

    def choose(n, x):
        return log_factorial[n] - log_factorial[x] - log_factorial[n - x]

    for left, right in zip(boundaries[:-1], boundaries[1:]):
        indices = order[left:right]
        margin = int(total[indices[0]])
        lo, hi = max(0, margin - n1), min(n2, margin)
        support = np.arange(lo, hi + 1)
        log_mass = choose(n2, support) + choose(n1, margin - support) - choose(n1 + n2, margin)
        ranked = np.sort(log_mass)
        log_tail = np.logaddexp.accumulate(ranked)
        observed = log_mass[counts[1, indices].astype(np.int64) - lo]
        # Symmetric outcomes may differ by rounding in the log-factorial calculation.
        pos = np.searchsorted(ranked, observed + 1e-10, side='right') - 1
        p[indices] = np.exp(log_tail[pos] - log_tail[-1])
    return p


def adjust_pvalues(p):
    """Correct the finite family with BH FDR and Holm FWER, leaving NaNs as NaNs."""
    p = np.asarray(p, dtype=float)
    valid = ~np.isnan(p)
    values = p[valid]
    if np.any((values < 0) | (values > 1)):
        raise ValueError('P values must be in [0, 1] or NaN.')
    order = np.argsort(values, kind='stable')
    sorted_p = values[order]
    n = len(sorted_p)
    ranks = np.arange(1, n + 1, dtype=float)
    bh = np.minimum.accumulate((sorted_p * n / ranks)[::-1])[::-1]
    holm = np.maximum.accumulate(sorted_p * (n + 1 - ranks))
    adjusted = {}
    for name, ranked in (('q_bh', bh), ('p_holm', holm)):
        aligned = np.empty(n, dtype=float)
        aligned[order] = np.minimum(ranked, 1.0)
        result = np.full(p.shape, np.nan)
        result[valid] = aligned
        adjusted[name] = result
    return adjusted


def volume_strata(qc_valid, bins, *, volume_column='lesion_volume_ml'):
    """Define pooled-quantile volume strata, preserving ties and patient indexing."""
    if not isinstance(bins, (int, np.integer)) or bins < 1:
        raise ValueError('The number of volume bins must be a positive integer.')
    if qc_valid.empty or not qc_valid.index.is_unique or qc_valid.index.hasnans:
        raise ValueError('Volume stratification requires a nonempty table with unique patient IDs.')
    volume = pd.to_numeric(qc_valid[volume_column], errors='raise').to_numpy(dtype=float)
    group = qc_valid['cluster'].to_numpy()
    if not np.isfinite(volume).all() or np.any(volume <= 0) or not np.isin(group, (1, 2)).all():
        raise ValueError('Volume stratification requires positive lesion volumes and group labels 1 or 2.')

    edges = np.unique(np.quantile(volume, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    _, codes = np.unique(np.searchsorted(edges, volume, side='left'), return_inverse=True)
    strata = pd.Series(codes, index=qc_valid.index, name='volume_stratum')
    rows = []
    for code in np.unique(codes):
        inside = codes == code
        n1 = int(np.count_nonzero(inside & (group == 1)))
        n2 = int(np.count_nonzero(inside & (group == 2)))
        rows.append(dict(volume_stratum=int(code), n_group1=n1, n_group2=n2, n_total=n1 + n2,
                         overlap=bool(n1 and n2), volume_min_ml=float(volume[inside].min()),
                         volume_median_ml=float(np.median(volume[inside])), volume_max_ml=float(volume[inside].max())))
    return strata, pd.DataFrame(rows)


def cmh_volume(counts_by_stratum, ns_by_stratum):
    """CMH association and standardized prevalence difference (group 2 minus 1).

    The standardized difference weights the two rates in each overlapping
    stratum using its share of the pooled overlapping cohort. The asymptotic
    test requires positive variance and >=5 summed expected subjects in each
    pooled cell, using strata with both event states at the voxel.
    """
    counts = _nonnegative_integers(counts_by_stratum, 'Stratum lesion counts')
    ns = _nonnegative_integers(ns_by_stratum, 'Stratum group sizes')
    if counts.ndim != 3 or counts.shape[1] != 2 or ns.shape != counts.shape[:2]:
        raise ValueError('CMH requires stratum counts of shape (S, 2, V) and group sizes (S, 2).')
    if any(np.any(counts[i] > ns[i, :, None]) for i in range(len(ns))):
        raise ValueError('Voxel lesion counts exceed their stratum group sizes.')
    n_voxels = counts.shape[2]
    result = {'p': np.full(n_voxels, np.nan), 'difference_pp': np.full(n_voxels, np.nan),
              'or_mh': np.full(n_voxels, np.nan), 'test_eligible': np.zeros(n_voxels, dtype=bool)}
    overlap = np.flatnonzero((ns > 0).all(axis=1))
    if not overlap.size:
        return result
    pooled_n = float(ns[overlap].sum())
    for start in range(0, n_voxels, 100_000):
        chunk = slice(start, start + 100_000)
        width = min(100_000, n_voxels - start)
        score, variance, difference, numerator, denominator = np.zeros((5, width))
        expected = np.zeros((4, width))
        for i in overlap:
            n1, n2 = map(float, ns[i])
            group1, group2 = counts[i, :, chunk].astype(float)
            n = n1 + n2
            cases = group1 + group2
            controls = n - cases
            informative = (cases > 0) & (controls > 0)
            rate = cases / n
            score += group2 - n2 * rate
            variance += n1 * n2 * rate * (1 - rate) / (n - 1)
            expected[0] += n1 * rate * informative
            expected[1] += n2 * rate * informative
            expected[2] += n1 * (1 - rate) * informative
            expected[3] += n2 * (1 - rate) * informative
            difference += (n / pooled_n) * (group2 / n2 - group1 / n1)
            numerator += group2 * (n1 - group1) / n
            denominator += (n2 - group2) * group1 / n

        eligible = (variance > 0) & (expected >= 5 - 1e-10).all(axis=0)
        p_chunk = np.full(width, np.nan)
        p_chunk[eligible] = chi2.sf(score[eligible] ** 2 / variance[eligible], df=1)
        odds = np.divide(numerator, denominator, out=np.full(width, np.nan), where=denominator > 0)
        odds[(denominator == 0) & (numerator > 0)] = np.inf
        result['test_eligible'][chunk] = eligible
        result['p'][chunk] = p_chunk
        result['or_mh'][chunk] = odds
        result['difference_pp'][chunk] = 100 * difference
    return result
