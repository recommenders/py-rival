"""Statistical comparison of systems on per-query metric values.

Paired procedures align two systems on the queries both were evaluated on and
report how many queries that alignment dropped. Differences and effect sizes
are signed: positive means system ``b`` scored higher than system ``a``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TypeAlias

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from .evaluate import Result

TESTS = ("t", "wilcoxon", "sign", "randomization", "welch")
EFFECT_SIZES = ("dz", "d")
CORRECTIONS = ("holm", "bonferroni", "bh", "none")

Values: TypeAlias = "pd.Series | Sequence[float] | np.ndarray"


def _series(x: Values) -> pd.Series:
    return x if isinstance(x, pd.Series) else pd.Series(np.asarray(x, dtype=float))


def align(a: Values, b: Values) -> tuple[np.ndarray, np.ndarray, int]:
    """Align two per-query series on their shared, non-missing queries.

    Returns
    -------
    tuple
        The values of ``a``, the values of ``b`` and the number of queries
        dropped because one of the two had no value.
    """
    joined = pd.concat([_series(a).rename("a"), _series(b).rename("b")], axis=1, join="outer")
    ok = joined.notna().all(axis=1)
    return (
        joined.loc[ok, "a"].to_numpy(float),
        joined.loc[ok, "b"].to_numpy(float),
        int((~ok).sum()),
    )


def significance(
    a: Values,
    b: Values,
    test: str = "t",
    *,
    alternative: str = "two-sided",
    n_resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Return the p-value for the difference between systems ``a`` and ``b``.

    Parameters
    ----------
    a, b:
        Per-query values; Series are aligned on their index.
    test:
        ``"t"``: paired t-test. ``"wilcoxon"``: Wilcoxon signed-rank test
        (zero differences dropped). ``"sign"``: sign test.
        ``"randomization"``: paired randomization (sign-flip permutation) test
        on the mean difference (Smucker et al., CIKM 2007). ``"welch"``:
        unpaired Welch t-test on all values.
    alternative:
        ``"two-sided"``, ``"greater"`` (b > a) or ``"less"``.
    n_resamples, seed:
        Settings of the randomization test.
    """
    if test not in TESTS:
        raise ValueError(f"test must be one of {TESTS}")
    if test == "welch":
        x, y = _series(a).dropna().to_numpy(float), _series(b).dropna().to_numpy(float)
        return float(scipy_stats.ttest_ind(y, x, equal_var=False, alternative=alternative).pvalue)
    x, y, _ = align(a, b)
    d = y - x
    if len(d) < 2:
        return float("nan")
    if test == "t":
        if np.allclose(d, d[0]):  # constant differences: the t statistic is undefined
            return 1.0 if d[0] == 0 else 0.0
        return float(scipy_stats.ttest_rel(y, x, alternative=alternative).pvalue)
    if test == "wilcoxon":
        if np.all(d == 0):
            return 1.0
        return float(
            scipy_stats.wilcoxon(y, x, zero_method="wilcox", alternative=alternative).pvalue
        )
    if test == "sign":
        pos, neg = int((d > 0).sum()), int((d < 0).sum())
        if pos + neg == 0:
            return 1.0
        return float(scipy_stats.binomtest(pos, pos + neg, 0.5, alternative=alternative).pvalue)
    return _randomization_test(d, alternative, n_resamples, seed)


def _randomization_test(d: np.ndarray, alternative: str, n_resamples: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    observed = d.mean()
    signs = rng.choice((-1.0, 1.0), size=(n_resamples, len(d)))
    null = (signs * d).mean(axis=1)
    eps = 1e-12  # treat floating-point equality as "at least as extreme"
    if alternative == "two-sided":
        extreme = np.abs(null) >= abs(observed) - eps
    elif alternative == "greater":
        extreme = null >= observed - eps
    else:
        extreme = null <= observed + eps
    return float((extreme.sum() + 1) / (n_resamples + 1))


def effect_size(a: Values, b: Values, kind: str = "dz") -> float:
    """Return the standardised effect size of ``b - a``.

    Parameters
    ----------
    kind:
        ``"dz"``: mean paired difference divided by its standard deviation.
        ``"d"``: Cohen's d with the pooled standard deviation
        (``n1 + n2 - 2`` degrees of freedom).
    """
    if kind not in EFFECT_SIZES:
        raise ValueError(f"kind must be one of {EFFECT_SIZES}")
    if kind == "dz":
        x, y, _ = align(a, b)
        d = y - x
        sd = d.std(ddof=1) if len(d) > 1 else np.nan
        return float(d.mean() / sd) if sd and np.isfinite(sd) else float("nan")
    x, y = _series(a).dropna().to_numpy(float), _series(b).dropna().to_numpy(float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = np.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    return float((y.mean() - x.mean()) / pooled) if pooled > 0 else float("nan")


def confidence_interval(
    values: Values,
    level: float = 0.95,
    method: str = "t",
    *,
    n_resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Return a two-sided confidence interval for the mean of ``values``.

    For an interval on a paired difference, pass ``b - a`` (as :func:`compare`
    does).

    Parameters
    ----------
    method:
        ``"t"`` (Student's t) or ``"bootstrap"`` (percentile bootstrap).
    """
    v = _series(values).dropna().to_numpy(float)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    if method == "t":
        half = scipy_stats.t.ppf(0.5 + level / 2, df=len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        return (float(v.mean() - half), float(v.mean() + half))
    if method == "bootstrap":
        rng = np.random.default_rng(seed)
        means = v[rng.integers(0, len(v), size=(n_resamples, len(v)))].mean(axis=1)
        lo, hi = np.quantile(means, [(1 - level) / 2, (1 + level) / 2])
        return (float(lo), float(hi))
    raise ValueError("method must be 't' or 'bootstrap'")


def standard_error(values: Values) -> float:
    """Return the standard error of the mean of ``values``."""
    v = _series(values).dropna().to_numpy(float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else float("nan")


def adjust_pvalues(p: Sequence[float] | np.ndarray, method: str = "holm") -> np.ndarray:
    """Correct p-values for multiple comparisons.

    Parameters
    ----------
    method:
        ``"holm"``, ``"bonferroni"``, ``"bh"`` (Benjamini-Hochberg) or ``"none"``.
    """
    if method not in CORRECTIONS:
        raise ValueError(f"method must be one of {CORRECTIONS}")
    pvals = np.asarray(p, dtype=float)
    m = len(pvals)
    if method == "none" or m == 0:
        return pvals
    if method == "bonferroni":
        return np.minimum(pvals * m, 1.0)
    order = np.argsort(pvals)
    ranked = pvals[order]
    if method == "holm":
        adjusted = np.maximum.accumulate((m - np.arange(m)) * ranked)
    else:
        adjusted = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def anova_ci(matrix: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Return per-system confidence intervals from a two-way ANOVA without replication.

    Follows Sakai (SIGIR Forum, 2014): the margin of error is
    ``t(phi_E; 1 - alpha/2) * sqrt(V_E / n)`` with ``phi_E = (m - 1)(n - 1)``.

    Parameters
    ----------
    matrix:
        One row per query and one column per system. Only queries with a
        value for every system are used.
    level:
        Confidence level.
    """
    x = matrix.dropna().to_numpy(float)
    n, m = x.shape
    if n < 2 or m < 2:
        raise ValueError("need at least two systems and two complete queries")
    grand = x.mean()
    system_means = x.mean(axis=0)
    query_means = x.mean(axis=1)
    ss_total = ((x - grand) ** 2).sum()
    ss_systems = n * ((system_means - grand) ** 2).sum()
    ss_queries = m * ((query_means - grand) ** 2).sum()
    phi_e = (m - 1) * (n - 1)
    v_e = (ss_total - ss_systems - ss_queries) / phi_e
    margin = scipy_stats.t.ppf(0.5 + level / 2, df=phi_e) * np.sqrt(v_e / n)
    return pd.DataFrame(
        {"mean": system_means, "lower": system_means - margin, "upper": system_means + margin},
        index=matrix.columns,
    )


def _named_values(results, metric: str) -> list[tuple[str, pd.Series]]:
    items = (
        list(results.items()) if isinstance(results, Mapping) else [(r.name, r) for r in results]
    )
    return [(name, r.values(metric) if isinstance(r, Result) else _series(r)) for name, r in items]


def compare(
    results: Mapping[str, Result | Values] | Sequence[Result],
    metric: str,
    *,
    baseline: str | None = None,
    test: str = "t",
    correction: str = "holm",
    level: float = 0.95,
    effect: str = "dz",
    seed: int = 0,
) -> pd.DataFrame:
    """Return a pairwise comparison table for one metric.

    Parameters
    ----------
    results:
        A list or dict of :class:`~rival.evaluate.Result`, or a dict of
        per-query Series.
    metric:
        Metric label, e.g. ``"ndcg@10"``.
    baseline:
        If given, compare every system with this one; otherwise compare all
        pairs.
    test, correction, level, effect, seed:
        Significance test, multiple-comparison correction (applied across the
        rows of the table), confidence level and effect size.

    Returns
    -------
    pandas.DataFrame
        One row per pair with the means, the mean difference and its
        confidence interval, the effect size, and raw and adjusted p-values.
    """
    pool = results.values() if isinstance(results, Mapping) else results
    fingerprints = {r.fingerprint for r in pool if isinstance(r, Result)}
    if len(fingerprints) > 1:
        raise ValueError("results were produced under different protocols; compare like with like")
    systems = _named_values(results, metric)
    by_name = dict(systems)
    if baseline is not None:
        if baseline not in by_name:
            raise ValueError(f"unknown baseline {baseline!r}")
        pairs = [((baseline, by_name[baseline]), s) for s in systems if s[0] != baseline]
    else:
        pairs = list(combinations(systems, 2))

    rows = []
    for (name_a, a), (name_b, b) in pairs:
        x, y, dropped = align(a, b)
        diff = y - x
        lo, hi = confidence_interval(diff, level)
        rows.append(
            {
                "a": name_a,
                "b": name_b,
                "n": len(diff),
                "dropped": dropped,
                "mean_a": x.mean() if len(x) else np.nan,
                "mean_b": y.mean() if len(y) else np.nan,
                "diff": diff.mean() if len(diff) else np.nan,
                "ci_lower": lo,
                "ci_upper": hi,
                "effect": effect_size(a, b, effect),
                "p": significance(a, b, test, seed=seed),
            }
        )
    table = pd.DataFrame(rows)
    if len(table):
        table["p_adj"] = adjust_pvalues(table["p"].to_numpy(), correction)
    table.attrs.update(
        {"metric": metric, "test": test, "correction": correction, "effect": effect, "level": level}
    )
    return table
