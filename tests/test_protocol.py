"""Protocol choices: missing users, ties, strategies, cards."""

import numpy as np
import pandas as pd
import pytest

import rival


@pytest.fixture
def toy():
    train = pd.DataFrame({"user": [1, 1, 2, 2, 3], "item": [10, 11, 10, 12, 13], "rating": 5.0})
    test = pd.DataFrame(
        {"user": [1, 1, 2, 3, 4], "item": [12, 13, 11, 10, 99], "rating": [5.0, 2.0, 4.0, 5.0, 5.0]}
    )
    recs = pd.DataFrame(
        {
            "user": [1, 1, 1, 2, 2, 2],
            "item": [10, 12, 13, 11, 13, 14],
            "score": [0.9, 0.8, 0.7, 0.5, 0.5, 0.1],
        }
    )
    return train, test, recs


def ev(train, test, **kw):
    kw.setdefault("relevance_threshold", 4)
    kw.setdefault("metrics", ["recall@1", "hitrate@2", "ndcg@3"])
    return rival.Evaluator(train, test, **kw)


def test_requires_threshold_for_graded_data(toy):
    train, test, _ = toy
    with pytest.raises(ValueError, match="relevance_threshold"):
        rival.Evaluator(train, test, metrics=["ndcg@10"])


def test_candidate_filter_drops_training_items(toy):
    train, test, recs = toy
    r = ev(train, test).evaluate(recs)
    # item 10 is in user 1's training data, so 12 moves to rank 1
    assert r.per_query.loc[1, "recall@1"] == 1.0
    assert (
        r.diagnostics["candidates"]["pairs_kept_as_candidates"] == 4
    )  # (1,10) is training data, item 14 is in neither set
    # NoFilter keeps item 10 at rank 1
    r2 = ev(train, test, strategy="nofilter").evaluate(recs)
    assert r2.per_query.loc[1, "recall@1"] == 0.0


def test_missing_users_zero_vs_skip(toy):
    train, test, recs = toy
    zero = ev(train, test, missing="zero").evaluate(recs)
    skip = ev(train, test, missing="skip").evaluate(recs)
    # users 3 and 4 have relevant test items but no recommendations
    assert set(zero.per_query.index) == {1, 2, 3, 4}
    assert set(skip.per_query.index) == {1, 2}
    assert zero.per_query.loc[[3, 4], "ndcg@3"].eq(0).all()
    assert skip.summary["ndcg@3"] > zero.summary["ndcg@3"]
    assert zero.diagnostics["queries"]["without_recommendations"] == 2


def test_unreachable_relevant_items_are_reported(toy):
    train, test, recs = toy
    r = ev(train, test, strategy="trainitems").evaluate(recs)
    # item 99 never appears in training; item 13 is only in user 3's training data
    assert r.diagnostics["candidates"]["relevant_items_not_candidates"] >= 1
    assert any("can never be ranked" in w for w in r.diagnostics["warnings"])


def test_tie_breaking(toy):
    train, test, recs = toy
    # user 2: items 11 (relevant) and 13 tie at 0.5
    kw = dict(strategy="nofilter", metrics=["recall@1"])
    pess = ev(train, test, tie_break="pessimistic", **kw).evaluate(recs)
    opt = ev(train, test, tie_break="optimistic", **kw).evaluate(recs)
    assert pess.per_query.loc[2, "recall@1"] == 0.0
    assert opt.per_query.loc[2, "recall@1"] == 1.0
    asc = ev(train, test, tie_break="item_asc", **kw).evaluate(recs)
    desc = ev(train, test, tie_break="item_desc", **kw).evaluate(recs)
    assert asc.per_query.loc[2, "recall@1"] == 1.0  # 11 < 13
    assert desc.per_query.loc[2, "recall@1"] == 0.0
    assert pess.diagnostics["ranking"]["tied_scores"] == 1


def test_random_tie_break_is_order_independent(toy):
    train, test, recs = toy
    e = ev(train, test, strategy="nofilter", tie_break="random")
    a = e.evaluate(recs).per_query
    b = e.evaluate(recs.sample(frac=1, random_state=3)).per_query
    pd.testing.assert_frame_equal(a.sort_index(), b.sort_index())


def test_duplicates_policy(toy):
    train, test, recs = toy
    dup = pd.concat([recs, recs.iloc[:1]])
    with pytest.raises(ValueError, match="duplicated"):
        ev(train, test).evaluate(dup)
    r = ev(train, test, duplicates="max").evaluate(dup)
    assert r.diagnostics["recommendations"]["duplicates"] == 1


def test_id_type_mismatch_is_caught(toy):
    train, test, recs = toy
    bad = recs.assign(user=recs.user.astype(str))
    with pytest.raises(ValueError, match="id types"):
        ev(train, test).evaluate(bad)


def test_rank_column_accepted(toy):
    train, test, recs = toy
    ranked = recs.drop(columns="score").assign(rank=[1, 2, 3, 1, 2, 3])
    r = ev(train, test, tie_break="item_asc").evaluate(ranked)
    r2 = ev(train, test, tie_break="item_asc").evaluate(recs)
    assert r.summary["recall@1"] == r2.summary["recall@1"]


def test_column_mapping(toy):
    train, test, recs = toy
    m = {"user": "uid", "item": "iid", "rating": "stars"}
    train2 = train.rename(columns={k: v for k, v in m.items()})
    test2 = test.rename(columns={k: v for k, v in m.items()})
    recs2 = recs.rename(columns={"user": "uid", "item": "iid"})
    a = ev(train2, test2, columns=m).evaluate(recs2)
    b = ev(train, test).evaluate(recs)
    pd.testing.assert_series_equal(a.summary, b.summary)


def test_relplusn():
    data = rival.datasets.synthetic(40, 120, seed=3)
    sp = rival.split.random_split(data, 0.2, per_user=True, seed=3)
    strat = rival.RelPlusN(n=20, seed=1)
    e = rival.Evaluator(sp, metrics=["recall@5", "mrr"], strategy=strat, relevance_threshold=4)
    cands = e.candidates()
    qrels = e.bound.qrels
    # one query per relevant test interaction, each with the target + 20 others
    n_rel = int((sp.test.rating >= 4).sum())
    assert cands["query"].nunique() == n_rel == len(qrels)
    sizes = cands.groupby("query").size()
    assert (sizes == 21).all()
    # sampled items are never training items or relevant test items of the user
    tr = set(map(tuple, sp.train[["user", "item"]].to_numpy()))
    rel = set(map(tuple, sp.test.loc[sp.test.rating >= 4, ["user", "item"]].to_numpy()))
    targets = dict(zip(qrels["query"], qrels["item"], strict=True))
    for q, u, i in cands.itertuples(index=False):
        assert (u, i) not in tr
        if i != targets[q]:
            assert (u, i) not in rel
    # a perfect system: score the target highest
    scored = cands.assign(
        score=np.where(cands["item"].to_numpy() == cands["query"].map(targets).to_numpy(), 1.0, 0.0)
    )
    # collapse to (user, item) recommendations: max over queries is fine because targets differ
    recs = scored.groupby(["user", "item"], as_index=False)["score"].max()
    r = e.evaluate(recs)
    assert r.summary["recall@5"] == 1.0
    assert r.summary["mrr"] == pytest.approx(r.per_query["mrr"].mean())
    # the same Evaluator gives every system the same candidates
    assert e.candidates().equals(cands)


def test_average_by_user():
    data = rival.datasets.synthetic(30, 80, seed=2)
    sp = rival.split.random_split(data, 0.3, per_user=True, seed=2)
    pop = sp.train.groupby("item").size()
    users = sp.test.user.unique()
    recs = pd.DataFrame(
        [(u, i, float(s)) for u in users for i, s in pop.items()], columns=["user", "item", "score"]
    )
    kw = dict(metrics=["hitrate@10"], strategy=rival.RelPlusN(n=30), relevance_threshold=4)
    q = rival.Evaluator(sp, **kw).evaluate(recs)
    u = rival.Evaluator(sp, average="user", **kw).evaluate(recs)
    pq = q.per_query
    assert u.summary.iloc[0] == pytest.approx(pq.groupby("user")["hitrate@10"].mean().mean())
    assert q.summary.iloc[0] == pytest.approx(pq["hitrate@10"].mean())


def test_card_and_fingerprint(toy):
    train, test, recs = toy
    e = ev(train, test)
    a, b = e.evaluate(recs, "A"), e.evaluate(recs.assign(score=-recs.score), "B")
    assert a.fingerprint == b.fingerprint
    card = rival.protocol_card([a, b])
    for needle in ("AllItems", "relevance >= 4", "Diagnostics", "| A |", "| B |", a.fingerprint):
        assert needle in card
    other = ev(train, test, missing="skip").evaluate(recs)
    assert other.fingerprint != a.fingerprint
    with pytest.raises(ValueError):
        rival.protocol_card([a, other])
    assert '"protocol_fingerprint"' in a.to_json()
    card.encode("ascii")  # printable on any console, e.g. cp1252 on Windows


def test_split_is_recorded_in_card():
    data = rival.datasets.synthetic(20, 50, seed=1)
    sp = rival.split.temporal_split(data, 0.25, per_user=True)
    e = rival.Evaluator(sp, metrics=["ndcg@5"], relevance_threshold=4)
    users = sp.test.user.unique()
    recs = pd.DataFrame(
        {"user": np.repeat(users, 3), "item": np.tile([0, 1, 2], len(users)), "score": 1.0}
    )
    assert "temporal" in e.evaluate(recs).card()


def test_strategy_specs():
    assert isinstance(rival.candidates.get_strategy("relplusn:n=5,seed=2"), rival.RelPlusN)
    assert rival.candidates.get_strategy("relplusn:n=5").n == 5
    with pytest.raises(ValueError):
        rival.candidates.get_strategy("bogus")


def test_caveats_for_distorting_strategies(toy):
    train, test, recs = toy
    sampled = ev(train, test, strategy="relplusn:n=2").evaluate(recs)
    assert any("sampled metrics" in w for w in sampled.diagnostics["warnings"])
    user_test = ev(train, test, strategy="usertest").evaluate(recs)
    assert any("inflates" in w for w in user_test.diagnostics["warnings"])
    full = ev(train, test).evaluate(recs)
    assert not any("sampled metrics" in w or "inflates" in w for w in full.diagnostics["warnings"])


def test_unknown_setting_is_rejected():
    with pytest.raises(TypeError):
        rival.protocol.resolve(cutoff=10)
