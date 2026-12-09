"""Tools for measuring how much evaluation choices matter.

* :func:`variants` enumerates the named variants of a metric family.
* :func:`variant_sensitivity` evaluates the same systems under every variant.
* :func:`protocol_sensitivity` evaluates the same systems under several
  candidate strategies.
* :func:`identify_variant` checks a third-party metric implementation against
  every variant on random cases and reports which definition it computes.

The sensitivity tables store the system ordering per column in
``table.attrs["orderings"]`` and the number of distinct orderings in
``table.attrs["distinct_orderings"]``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .candidates import CandidateStrategy, NoFilter, get_strategy
from .evaluate import Evaluator
from .metrics import MAP, MRR, NDCG, HitRate, Metric, Precision, RankingMetric, Recall

_GRID: dict[str, tuple[type[RankingMetric], dict[str, tuple[str, ...]]]] = {
    "ndcg": (
        NDCG,
        {
            "gain": ("binary", "linear", "exp"),
            "discount": ("log2", "jarvelin"),
            "ideal": ("all_relevant", "ranked"),
        },
    ),
    "map": (MAP, {"normalization": ("relevant", "min_k_relevant", "retrieved_relevant")}),
    "recall": (Recall, {"denominator": ("relevant", "min_k_relevant")}),
    "precision": (Precision, {"short_lists": ("pad", "truncate")}),
    "mrr": (MRR, {}),
    "hitrate": (HitRate, {}),
}

DEFAULT_STRATEGIES = ("trainitems", "testitems", "allitems", "usertest", "relplusn:n=100")


def variants(family: str, k: int | None = 10) -> list[Metric]:
    """Return all variants of a metric family at cutoff ``k``."""
    if family not in _GRID:
        raise ValueError(f"unknown family {family!r}; choose from {sorted(_GRID)}")
    cls, grid = _GRID[family]
    keys = list(grid)
    combos = product(*(grid[key] for key in keys))
    return [cls(k=k, **dict(zip(keys, combo, strict=True))) for combo in combos]


def _with_orderings(table: pd.DataFrame) -> pd.DataFrame:
    orderings = table.apply(
        lambda col: " > ".join(col.sort_values(ascending=False).index.astype(str))
    )
    table.attrs["orderings"] = orderings
    table.attrs["distinct_orderings"] = int(orderings.nunique())
    return table


def variant_sensitivity(
    train: pd.DataFrame,
    test: pd.DataFrame,
    systems: Mapping[str, pd.DataFrame],
    family: str = "ndcg",
    k: int | None = 10,
    **evaluator_kwargs: Any,
) -> pd.DataFrame:
    """Return a systems × variants table of one metric family.

    ``evaluator_kwargs`` are passed to :class:`~rival.Evaluator`.
    """
    ev = Evaluator(train, test, metrics=variants(family, k), **evaluator_kwargs)
    table = pd.DataFrame({name: ev.evaluate(r, name).summary for name, r in systems.items()}).T
    return _with_orderings(table)


def protocol_sensitivity(
    train: pd.DataFrame,
    test: pd.DataFrame,
    systems: Mapping[str, pd.DataFrame],
    metric: str = "ndcg@10",
    strategies: Iterable[str | CandidateStrategy] = DEFAULT_STRATEGIES,
    **evaluator_kwargs: Any,
) -> pd.DataFrame:
    """Return a systems × candidate strategies table for one metric.

    ``evaluator_kwargs`` are passed to :class:`~rival.Evaluator`.
    """
    columns = {}
    for spec in strategies:
        strategy = get_strategy(spec)
        ev = Evaluator(train, test, metrics=[metric], strategy=strategy, **evaluator_kwargs)
        columns[repr(strategy)] = {
            name: ev.evaluate(recs, name).summary.iloc[0] for name, recs in systems.items()
        }
    return _with_orderings(pd.DataFrame(columns))


# ---------------------------------------------------------------------------
# Conformance of external implementations
# ---------------------------------------------------------------------------
def random_cases(
    n_cases: int = 300,
    *,
    n_items: int = 30,
    max_len: int = 20,
    graded: bool = True,
    seed: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return random recommendations and test data, one query per case.

    Scores are distinct within each list, so tie-breaking cannot affect the
    results.
    """
    rng = np.random.default_rng(seed)
    recs, test = [], []
    for user in range(n_cases):
        n_rel = int(rng.integers(1, 8))
        rel_items = rng.choice(n_items, size=n_rel, replace=False)
        grades = rng.integers(1, 4, size=n_rel) if graded else np.ones(n_rel, dtype=int)
        test += [(user, int(i), float(g)) for i, g in zip(rel_items, grades, strict=True)]
        n_list = int(rng.integers(1, max_len + 1))
        listed = rng.choice(n_items, size=n_list, replace=False)
        scores = np.sort(rng.random(n_list))[::-1]
        recs += [(user, int(i), float(s)) for i, s in zip(listed, scores, strict=True)]
    return (
        pd.DataFrame(recs, columns=["user", "item", "score"]),
        pd.DataFrame(test, columns=["user", "item", "rating"]),
    )


def identify_variant(
    fn: Callable[[list, dict, int], float],
    family: str,
    k: int = 10,
    *,
    n_cases: int = 300,
    graded: bool = True,
    tol: float = 1e-9,
    seed: int = 0,
) -> pd.DataFrame:
    """Compare an external metric implementation with every variant of a family.

    Parameters
    ----------
    fn:
        ``fn(ranked_items, relevance, k)`` receives one query's ranked item ids
        (best first), a dict mapping the query's relevant items to their
        relevance values, and the cutoff, and returns the metric value.
    family:
        Metric family, e.g. ``"ndcg"`` (see :func:`variants`).
    k:
        Cutoff.
    n_cases, graded, seed:
        Settings of the random cases (see :func:`random_cases`).
    tol:
        Absolute tolerance for agreement.

    Returns
    -------
    pandas.DataFrame
        One row per variant with the share of cases on which ``fn`` agrees and
        the largest absolute difference, best match first.
    """
    recs, test = random_cases(n_cases, graded=graded, seed=seed)
    ranked = (
        recs.sort_values(["user", "score"], ascending=[True, False])
        .groupby("user")["item"]
        .agg(list)
    )
    relevance = {u: dict(zip(g["item"], g["rating"], strict=True)) for u, g in test.groupby("user")}
    theirs = pd.Series({u: float(fn(ranked.get(u, []), rel, k)) for u, rel in relevance.items()})
    ev = Evaluator(
        test.iloc[:0],
        test,
        metrics=variants(family, k),
        strategy=NoFilter(),
        relevance_threshold=1,
    )
    result = ev.evaluate(recs, "reference")
    rows = []
    for label in result.summary.index:
        ours = result.per_query[label].reindex(theirs.index)
        diff = (ours - theirs).abs()
        agree = (diff <= tol) | (ours.isna() & theirs.isna())
        rows.append(
            {
                "variant": label,
                "agreement": float(agree.mean()),
                "max_abs_diff": float(diff.max()) if diff.notna().any() else 0.0,
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values(["agreement", "max_abs_diff"], ascending=[False, True]).reset_index(
        drop=True
    )
