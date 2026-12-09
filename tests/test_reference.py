"""Vectorised metrics against straightforward reference implementations.

The reference functions below compute every metric variant one query at a time
in plain Python, directly from the definitions. Random cases include score ties,
graded relevance, queries without recommendations, queries without relevant
items, and recommendations that the candidate strategy must remove.
"""

import math

import numpy as np
import pandas as pd
import pytest

import rival
from rival.conformance import variants

THRESHOLD = 3.0
CUTOFFS = [None, 1, 3, 5, 10]


# ---------------------------------------------------------------------------
# reference implementations (one query at a time)
# ---------------------------------------------------------------------------
def gain(rel, kind):
    return {"binary": 1.0, "linear": rel, "exp": 2.0**rel - 1.0}[kind]


def discount(rank, kind):
    return 1.0 / math.log2(rank + 1) if kind == "log2" else 1.0 / max(1.0, math.log2(rank))


def reference(metric, ranked, grades):
    """Return the value of ``metric`` for one ranked list and its test grades."""
    relevant = {i for i, g in grades.items() if g >= THRESHOLD}
    k = metric.k if metric.k is not None else len(ranked)
    top = ranked[:k]
    hits = [i in relevant for i in top]
    n_hits = sum(hits)
    name = metric.name
    if name == "precision":
        if metric.k is None:
            return n_hits / len(ranked) if ranked else 0.0
        den = metric.k if metric.short_lists == "pad" else min(metric.k, len(ranked))
        return n_hits / den if den else 0.0
    if name == "recall":
        if not relevant:
            return math.nan
        den = len(relevant)
        if metric.denominator == "min_k_relevant" and metric.k is not None:
            den = min(metric.k, den)
        return n_hits / den
    if name == "hitrate":
        return float(n_hits > 0)
    if name == "mrr":
        return next((1.0 / r for r, h in enumerate(hits, start=1) if h), 0.0)
    if name == "map":
        if not relevant:
            return math.nan
        total, seen = 0.0, 0
        for r, h in enumerate(hits, start=1):
            if h:
                seen += 1
                total += seen / r
        if metric.normalization == "retrieved_relevant":
            return total / n_hits if n_hits else 0.0
        den = len(relevant)
        if metric.normalization == "min_k_relevant" and metric.k is not None:
            den = min(metric.k, den)
        return total / den
    if name == "ndcg":
        if not relevant:
            return math.nan
        dcg = sum(
            gain(grades[i], metric.gain) * discount(r, metric.discount)
            for r, i in enumerate(top, start=1)
            if i in relevant
        )
        pool = relevant if metric.ideal == "all_relevant" else relevant & set(ranked)
        ideal = sorted((gain(grades[i], metric.gain) for i in pool), reverse=True)[:k]
        if metric.k is None:
            ideal = sorted((gain(grades[i], metric.gain) for i in pool), reverse=True)
        idcg = sum(g * discount(r, metric.discount) for r, g in enumerate(ideal, start=1))
        return dcg / idcg if idcg else 0.0
    raise AssertionError(name)


# ---------------------------------------------------------------------------
# random cases
# ---------------------------------------------------------------------------
def make_case(seed, n_users=25, n_items=40):
    rng = np.random.default_rng(seed)
    train, test, recs = [], [], []
    for u in range(n_users):
        items = rng.permutation(n_items)
        n_test, n_train = int(rng.integers(1, 8)), int(rng.integers(0, 8))
        test += [(u, int(i), float(rng.integers(1, 6))) for i in items[:n_test]]
        train += [(u, int(i), 5.0) for i in items[n_test : n_test + n_train]]
        if rng.random() < 0.15:  # no recommendations for this user
            continue
        listed = rng.choice(n_items + 5, size=int(rng.integers(1, 25)), replace=False)
        # few distinct scores, so there are many ties; ids >= n_items are unknown items
        recs += [(u, int(i), float(rng.integers(1, 5))) for i in listed]
    cols = ["user", "item", "rating"]
    return (
        pd.DataFrame(train, columns=cols),
        pd.DataFrame(test, columns=cols),
        pd.DataFrame(recs, columns=["user", "item", "score"]),
    )


def reference_lists(train, test, recs, strategy):
    """Candidate filtering and item_asc tie-breaking, done by hand."""
    seen = set(zip(train.user, train.item, strict=True))
    if strategy == "allitems":
        pool = set(train.item) | set(test.item)
        recs = recs[
            [i in pool and (u, i) not in seen for u, i in zip(recs.user, recs.item, strict=True)]
        ]
    ordered = recs.sort_values(["user", "score", "item"], ascending=[True, False, True])
    lists = ordered.groupby("user")["item"].agg(list).to_dict()
    grades = {u: dict(zip(g.item, g.rating, strict=True)) for u, g in test.groupby("user")}
    return lists, grades


ALL_METRICS = [
    m
    for family in ("precision", "recall", "hitrate", "mrr", "map", "ndcg")
    for k in CUTOFFS
    for m in variants(family, k)
]


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("strategy", ["nofilter", "allitems"])
@pytest.mark.parametrize("no_relevant", ["exclude", "keep"])
def test_matches_reference(seed, strategy, no_relevant):
    train, test, recs = make_case(seed)
    ev = rival.Evaluator(
        train,
        test,
        metrics=ALL_METRICS,
        strategy=strategy,
        relevance_threshold=THRESHOLD,
        tie_break="item_asc",
        no_relevant=no_relevant,
    )
    result = ev.evaluate(recs)
    lists, grades = reference_lists(train, test, recs, strategy)
    users = sorted(grades)
    if no_relevant == "exclude":
        users = [u for u in users if any(g >= THRESHOLD for g in grades[u].values())]
    assert sorted(result.per_query.index) == users
    for metric in ALL_METRICS:
        expected = np.array([reference(metric, lists.get(u, []), grades[u]) for u in users])
        got = result.per_query.loc[users, metric.label].to_numpy()
        np.testing.assert_allclose(got, expected, atol=1e-12, equal_nan=True, err_msg=metric.label)
        mean = np.nanmean(expected) if not np.all(np.isnan(expected)) else np.nan
        assert result.summary[metric.label] == pytest.approx(mean, abs=1e-12, nan_ok=True)


@pytest.mark.parametrize("seed", range(4))
def test_psrecall_matches_reference(seed):
    train, test, recs = make_case(seed)
    ev = rival.Evaluator(
        train,
        test,
        metrics=["psrecall@5", "psrecall@5(gamma=0.5)"],
        strategy="nofilter",
        relevance_threshold=THRESHOLD,
        tie_break="item_asc",
    )
    result = ev.evaluate(recs)
    lists, grades = reference_lists(train, test, recs, "nofilter")
    pop = train[train.rating >= THRESHOLD].groupby("item").size()
    for gamma, label in [(1.0, "psrecall@5"), (0.5, "psrecall@5(gamma=0.5)")]:

        def weight(i, gamma=gamma):
            return pop[i] ** (-gamma / (gamma + 1)) if i in pop.index else 0.0

        num = den = 0.0
        for u, g in grades.items():
            relevant = {i for i, r in g.items() if r >= THRESHOLD}
            den += sum(weight(i) for i in relevant)
            num += sum(weight(i) for i in lists.get(u, [])[:5] if i in relevant)
        assert result.summary[label] == pytest.approx(num / den, abs=1e-12)
