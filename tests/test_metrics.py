"""Metric values checked against hand computations."""

import math

import numpy as np
import pandas as pd
import pytest

import rival


def one_user(ranked, relevance, **kw):
    """Evaluate a single ranked list. ``relevance`` maps item -> grade."""
    recs = pd.DataFrame(
        {"user": 1, "item": ranked, "score": np.arange(len(ranked), 0, -1, dtype=float)}
    )
    test = pd.DataFrame({"user": 1, "item": list(relevance), "rating": list(relevance.values())})
    kw.setdefault("strategy", "nofilter")
    kw.setdefault("relevance_threshold", 1)
    return recs, test, kw


def value(metric, ranked, relevance, **kw):
    recs, test, kw = one_user(ranked, relevance, **kw)
    ev = rival.Evaluator(test.iloc[:0], test, metrics=[metric], **kw)
    return ev.evaluate(recs).summary.iloc[0]


# ranked list: a b c d e ; relevant: a (2), c (1), x (3, never ranked)
RANKED = ["a", "b", "c", "d", "e"]
REL = {"a": 2.0, "c": 1.0, "x": 3.0}


def test_precision_recall():
    assert value("precision@2", RANKED, REL) == pytest.approx(1 / 2)
    assert value("precision@5", RANKED, REL) == pytest.approx(2 / 5)
    # padding: a list of 5 evaluated at 10
    assert value("precision@10", RANKED, REL) == pytest.approx(2 / 10)
    assert value("precision@10(short_lists=truncate)", RANKED, REL) == pytest.approx(2 / 5)
    assert value("recall@3", RANKED, REL) == pytest.approx(2 / 3)
    assert value("recall@1(denominator=min_k_relevant)", RANKED, REL) == pytest.approx(1.0)


def test_mrr_hitrate():
    assert value("mrr@5", ["b", "c", "a"], REL) == pytest.approx(1 / 2)
    assert value("mrr@1", ["b", "c", "a"], REL) == 0.0
    assert value("hitrate@1", ["b", "c"], REL) == 0.0
    assert value("hitrate@2", ["b", "c"], REL) == 1.0


def test_map_variants():
    # relevant at ranks 1 and 3: precisions 1 and 2/3
    num = 1 + 2 / 3
    assert value("map@5", RANKED, REL) == pytest.approx(num / 3)
    assert value("map@2", RANKED, REL) == pytest.approx(1 / 3)
    assert value("map@2(normalization=min_k_relevant)", RANKED, REL) == pytest.approx(1 / 2)
    assert value("map@5(normalization=retrieved_relevant)", RANKED, REL) == pytest.approx(num / 2)


def log2(x):
    return math.log(x, 2)


def test_ndcg_binary():
    dcg = 1 / log2(2) + 1 / log2(4)
    idcg = 1 / log2(2) + 1 / log2(3) + 1 / log2(4)
    assert value("ndcg@5", RANKED, REL) == pytest.approx(dcg / idcg)
    # cutoff truncates the ideal as well
    assert value("ndcg@1", RANKED, REL) == pytest.approx(1.0)


def test_ndcg_graded_and_discounts():
    # exp gain: a=2 -> 3, c=1 -> 1, x=3 -> 7
    dcg = 3 / log2(2) + 1 / log2(4)
    idcg = 7 / log2(2) + 3 / log2(3) + 1 / log2(4)
    assert value("ndcg@5(gain=exp)", RANKED, REL) == pytest.approx(dcg / idcg)
    # linear gain, Jarvelin discount: ranks 1 and 2 undiscounted
    dcg = 2 + 1 / log2(3)
    idcg = 3 + 2 + 1 / log2(3)
    assert value("ndcg@5(gain=linear,discount=jarvelin)", RANKED, REL) == pytest.approx(dcg / idcg)


def test_ndcg_ideal_ranked_only_sees_retrieved_items():
    # x is never ranked: the "ranked" ideal ignores it and inflates NDCG
    dcg = 1 / log2(2) + 1 / log2(4)
    idcg = 1 / log2(2) + 1 / log2(3)
    assert value("ndcg@5(ideal=ranked)", RANKED, REL) == pytest.approx(dcg / idcg)
    assert value("ndcg@5(ideal=ranked)", RANKED, REL) > value("ndcg@5", RANKED, REL)
    # nothing relevant ranked: a miss scores 0, not undefined
    assert value("ndcg@5(ideal=ranked)", ["b", "d"], REL) == 0.0


def test_threshold_defines_relevance():
    # with threshold 2 only a (2) and x (3) are relevant
    assert value("recall@5", RANKED, REL, relevance_threshold=2) == pytest.approx(1 / 2)


def test_psrecall_weights():
    train = pd.DataFrame(
        {"user": [9, 9, 8, 7], "item": ["a", "c", "a", "a"], "rating": [5, 5, 5, 5]}
    )
    recs, test, kw = one_user(RANKED, REL)
    ev = rival.Evaluator(train, test, metrics=["psrecall@1", "psrecall@5"], **kw)
    s = ev.evaluate(recs).summary
    # pop(a)=3, pop(c)=1, pop(x)=0 -> weight 0; gamma=1 -> pop^-0.5
    wa, wc = 3**-0.5, 1.0
    assert s["psrecall@1"] == pytest.approx(wa / (wa + wc))
    assert s["psrecall@5"] == pytest.approx(1.0)


def test_rmse_mae():
    test = pd.DataFrame({"user": [1, 1, 2], "item": [1, 2, 1], "rating": [4.0, 2.0, 5.0]})
    preds = pd.DataFrame({"user": [1, 1], "item": [1, 2], "score": [3.0, 2.0]})
    ev = rival.Evaluator(
        test.iloc[:0],
        test,
        metrics=["rmse", "mae", "rmse(missing=3)"],
        strategy="nofilter",
        relevance_threshold=4,
    )
    s = ev.evaluate(preds).summary
    assert s["rmse"] == pytest.approx(math.sqrt(1 / 2))
    assert s["mae"] == pytest.approx(1 / 2)
    assert s["rmse(missing=3)"] == pytest.approx(math.sqrt((1 + 0 + 4) / 3))


def test_labels_encode_variants():
    m = rival.metrics.parse_metric("ndcg@10(gain=exp)")
    assert m.label == "ndcg@10(gain=exp)"
    assert rival.metrics.parse_metric("ndcg@10(gain=binary)").label == "ndcg@10"
    with pytest.raises(ValueError):
        rival.metrics.parse_metric("ndcg@10(gian=exp)")
    with pytest.raises(ValueError):
        rival.metrics.parse_metric("rmse@10")
    with pytest.raises(ValueError):
        rival.metrics.parse_metric("ndcg@10(gain=cubic)")


def test_metric_objects_and_aliases():
    assert rival.metrics.parse_metric("p@5") == rival.Precision(k=5)
    assert rival.metrics.parse_metric(rival.NDCG(k=3)).label == "ndcg@3"
