"""identify_variant recognises textbook implementations of each definition."""

import math

import rival
from rival.conformance import identify_variant, variants


def ndcg_sklearn_style(ranked, rel, k):
    """Linear gain, log2 discount, ideal over the scored items only (like sklearn ndcg_score)."""
    gains = [rel.get(i, 0.0) for i in ranked]
    dcg = sum(g / math.log2(r + 2) for r, g in enumerate(gains[:k]))
    ideal = sorted(gains, reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def ndcg_binary_textbook(ranked, rel, k):
    dcg = sum(1 / math.log2(r + 2) for r, i in enumerate(ranked[:k]) if i in rel)
    idcg = sum(1 / math.log2(r + 2) for r in range(min(k, len(rel))))
    return dcg / idcg


def map_capped(ranked, rel, k):
    hits, s = 0, 0.0
    for r, i in enumerate(ranked[:k], start=1):
        if i in rel:
            hits += 1
            s += hits / r
    return s / min(k, len(rel))


def test_identifies_ndcg_variants():
    top = identify_variant(ndcg_binary_textbook, "ndcg", k=10)
    assert top.loc[0, "variant"] == "ndcg@10" and top.loc[0, "agreement"] == 1.0
    top = identify_variant(ndcg_sklearn_style, "ndcg", k=10)
    assert top.loc[0, "variant"] == "ndcg@10(gain=linear,ideal=ranked)"
    assert top.loc[0, "agreement"] == 1.0
    # the default definition disagrees with it on a large share of cases
    default = top.set_index("variant").loc["ndcg@10", "agreement"]
    assert default < 0.5


def test_identifies_map_variant():
    top = identify_variant(map_capped, "map", k=5)
    assert top.loc[0, "variant"] == "map@5(normalization=min_k_relevant)"
    assert top.loc[0, "agreement"] == 1.0


def test_variant_grid():
    assert len(variants("ndcg", 10)) == 12
    assert len(variants("map", 10)) == 3


def test_sensitivity_tables():
    data = rival.datasets.synthetic(60, 150, seed=4)
    sp = rival.split.random_split(data, 0.2, per_user=True, seed=4)
    import numpy as np
    import pandas as pd

    pop = sp.train.groupby("item").size().astype(float)
    users = sp.test.user.unique()
    base = pd.DataFrame(
        [(u, i, s) for u in users for i, s in pop.items()], columns=["user", "item", "score"]
    )
    systems = {"pop": base, "rand": base.assign(score=np.random.default_rng(0).random(len(base)))}
    t = rival.conformance.variant_sensitivity(
        sp.train, sp.test, systems, "ndcg", 10, relevance_threshold=4
    )
    assert t.shape == (2, 12)
    s = rival.conformance.protocol_sensitivity(
        sp.train,
        sp.test,
        systems,
        "ndcg@10",
        strategies=["allitems", "usertest"],
        relevance_threshold=4,
    )
    assert s.shape == (2, 2)
    assert s.attrs["distinct_orderings"] >= 1
