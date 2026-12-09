import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

import rival
import rival.cli
from rival import stats


@pytest.fixture
def data():
    return rival.datasets.synthetic(50, 100, seed=7)


# --- splits -----------------------------------------------------------------
def test_random_split_global(data):
    sp = rival.split.random_split(data, 0.2, seed=1)
    assert len(sp.train) + len(sp.test) == len(data)
    assert len(sp.test) == round(0.2 * len(data))
    again = rival.split.random_split(data, 0.2, seed=1)
    pd.testing.assert_frame_equal(sp.test, again.test)
    assert not sp.test.equals(rival.split.random_split(data, 0.2, seed=2).test)


def test_random_split_per_user_is_exact(data):
    sp = rival.split.random_split(data, 0.2, per_user=True, seed=1)
    n = data.groupby("user").size()
    expected = np.floor(n * 0.2 + 0.5).astype(int)
    got = sp.test.groupby("user").size().reindex(n.index, fill_value=0)
    pd.testing.assert_series_equal(got, expected, check_names=False)
    merged = sp.train.merge(sp.test, on=["user", "item"])
    assert merged.empty


def test_temporal_split(data):
    g = rival.split.temporal_split(data, 0.3)
    assert g.train.timestamp.max() <= g.test.timestamp.min()
    pu = rival.split.temporal_split(data, 0.3, per_user=True)
    last_train = pu.train.groupby("user").timestamp.max()
    first_test = pu.test.groupby("user").timestamp.min()
    assert (last_train.reindex(first_test.index) <= first_test).all()


def test_kfold(data):
    folds = list(rival.split.kfold(data, 4, seed=0))
    assert len(folds) == 4
    tests = pd.concat([f.test for f in folds])
    assert len(tests) == len(data)
    assert not tests.duplicated(["user", "item"]).any()
    per_user = list(rival.split.kfold(data, 3, per_user=True, seed=0))
    for f in per_user:
        assert set(f.test.user) == set(data.user)


def test_leave_one_out(data):
    sp = rival.split.leave_one_out(data, by="last")
    assert (sp.test.groupby("user").size() == 1).all()
    last = data.loc[data.groupby("user").timestamp.idxmax(), ["user", "item"]]
    assert set(map(tuple, last.to_numpy())) == set(map(tuple, sp.test[["user", "item"]].to_numpy()))
    tiny = pd.DataFrame({"user": [1, 2, 2], "item": [1, 1, 2]})
    s = rival.split.leave_one_out(tiny, min_interactions=2)
    assert set(s.test.user) == {2}


# --- statistics -------------------------------------------------------------
@pytest.fixture
def pair():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.random(60))
    b = a + rng.normal(0.05, 0.1, 60)
    return a, b


def test_tests_match_scipy(pair):
    a, b = pair
    assert stats.significance(a, b, "t") == pytest.approx(st.ttest_rel(b, a).pvalue)
    assert stats.significance(a, b, "wilcoxon") == pytest.approx(st.wilcoxon(b, a).pvalue)
    assert stats.significance(a, b, "welch") == pytest.approx(
        st.ttest_ind(b, a, equal_var=False).pvalue
    )
    p_rand = stats.significance(a, b, "randomization", n_resamples=20000)
    assert abs(p_rand - stats.significance(a, b, "t")) < 0.02
    assert 0 < stats.significance(a, b, "sign") <= 1


def test_alignment_drops_unshared_queries(pair):
    a, b = pair
    x, y, dropped = stats.align(a.iloc[:50], b.iloc[10:])
    assert len(x) == 40 and dropped == 20


def test_effect_sizes(pair):
    a, b = pair
    d = b - a
    assert stats.effect_size(a, b, "dz") == pytest.approx(d.mean() / d.std(ddof=1))
    assert stats.effect_size(b, a, "dz") == pytest.approx(-d.mean() / d.std(ddof=1))
    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    assert stats.effect_size(a, b, "d") == pytest.approx((b.mean() - a.mean()) / pooled)


def test_confidence_intervals(pair):
    a, b = pair
    d = (b - a).to_numpy()
    lo, hi = stats.confidence_interval(d, 0.95)
    ref = st.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=st.sem(d))
    assert (lo, hi) == pytest.approx(ref)
    blo, bhi = stats.confidence_interval(d, 0.95, method="bootstrap")
    assert blo < d.mean() < bhi


def test_adjust_pvalues():
    p = [0.01, 0.04, 0.03, 0.2]
    assert stats.adjust_pvalues(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.8])
    assert stats.adjust_pvalues(p, "holm") == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert stats.adjust_pvalues(p, "bh") == pytest.approx([0.04, 0.0533333, 0.0533333, 0.2])


def test_anova_ci():
    rng = np.random.default_rng(1)
    m = pd.DataFrame({"A": rng.random(30), "B": rng.random(30) + 0.2, "C": rng.random(30)})
    ci = stats.anova_ci(m)
    assert (ci["lower"] < ci["mean"]).all() and (ci["upper"] > ci["mean"]).all()
    # equal margins for every system (pooled residual variance)
    width = ci["upper"] - ci["lower"]
    assert width.nunique() == 1 or np.allclose(width, width.iloc[0])


def test_compare_table(data):
    sp = rival.split.random_split(data, 0.2, per_user=True, seed=0)
    e = rival.Evaluator(sp, metrics=["ndcg@10"], relevance_threshold=4)
    pop = sp.train.groupby("item").size().astype(float)
    users = sp.test.user.unique()
    rng = np.random.default_rng(0)
    pop_recs = pd.DataFrame(
        [(u, i, s) for u in users for i, s in pop.items()], columns=["user", "item", "score"]
    )
    rnd_recs = pop_recs.assign(score=rng.random(len(pop_recs)))
    res = e.evaluate_many({"pop": pop_recs, "random": rnd_recs})
    t = stats.compare(res, "ndcg@10", baseline="random")
    assert list(t.columns[:3]) == ["a", "b", "n"]
    assert t.loc[0, "diff"] > 0 and t.loc[0, "p"] < 0.05
    other = rival.Evaluator(sp, metrics=["ndcg@10"], relevance_threshold=3).evaluate(pop_recs, "x")
    with pytest.raises(ValueError, match="different protocols"):
        stats.compare([res["pop"], other], "ndcg@10")


# --- io / cli -----------------------------------------------------------------
def test_trec_roundtrip(tmp_path):
    recs = pd.DataFrame({"user": [1, 1, 2], "item": [5, 6, 5], "score": [0.3, 0.9, 0.1]})
    rival.io.write_trec_run(recs, tmp_path / "run.txt")
    back = rival.io.read_trec_run(tmp_path / "run.txt")
    assert back.sort_values(["user", "rank"]).item.tolist() == [6, 5, 5]
    test = pd.DataFrame({"user": [1], "item": [6], "rating": [4.0]})
    rival.io.write_trec_qrels(test, tmp_path / "qrels.txt")
    assert rival.io.read_trec_qrels(tmp_path / "qrels.txt").rating.tolist() == [4.0]


def test_cli(tmp_path, data, capsys):
    sp = rival.split.random_split(data, 0.2, per_user=True, seed=0)
    rival.io.write_simple(sp.train, tmp_path / "train.tsv", value="rating")
    rival.io.write_simple(sp.test, tmp_path / "test.tsv", value="rating")
    pop = sp.train.groupby("item").size().astype(float)
    users = sp.test.user.unique()
    recs = pd.DataFrame(
        [(u, i, s) for u in users for i, s in pop.items()], columns=["user", "item", "score"]
    )
    rival.io.write_simple(recs, tmp_path / "pop.tsv")
    rival.io.write_trec_run(recs.assign(score=-recs.score), tmp_path / "antipop.run")
    code = rival.cli.main(
        [
            "evaluate",
            "--train",
            str(tmp_path / "train.tsv"),
            "--test",
            str(tmp_path / "test.tsv"),
            "--recs",
            str(tmp_path / "pop.tsv"),
            "--recs",
            str(tmp_path / "antipop.run"),
            "--threshold",
            "4",
            "-m",
            "ndcg@10",
            "-m",
            "recall@10",
            "--card",
            str(tmp_path / "card.md"),
            "--per-query",
            str(tmp_path / "pq.csv"),
            "--compare",
            "ndcg@10",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "pop" in out and "antipop" in out
    assert "AllItems" in (tmp_path / "card.md").read_text()
    assert (
        len(pd.read_csv(tmp_path / "pq.csv"))
        == 2 * sp.test.loc[sp.test.rating >= 4, "user"].nunique()
    )
