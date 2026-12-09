"""The evaluator: one protocol, applied identically to every system."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from . import protocol as _protocol
from ._version import __version__
from .candidates import CandidateStrategy, get_strategy
from .data import (
    ITEM,
    QUERY,
    RATING,
    REL,
    SCORE,
    USER,
    check_id_overlap,
    normalize,
    resolve_duplicates,
)
from .metrics import (
    ErrorMetric,
    Metric,
    RankedLists,
    RankingMetric,
    parse_metric,
    rank_within_groups,
)
from .split import Split


def _hash_frame(df: pd.DataFrame, cols: Sequence[str]) -> str:
    """Order-independent short hash of the given columns of ``df``."""
    cols = [c for c in cols if c in df.columns]
    if df.empty:
        return hashlib.sha256(b"empty").hexdigest()[:12]
    rows = np.sort(pd.util.hash_pandas_object(df[cols].astype(str), index=False).to_numpy())
    return hashlib.sha256(rows.tobytes()).hexdigest()[:12]


def _sort_codes(values: np.ndarray) -> np.ndarray:
    """Return integer codes that follow the natural order of ``values``."""
    try:
        return pd.factorize(values, sort=True)[0]
    except TypeError:  # mixed types: fall back to string order
        return pd.factorize(np.asarray(values).astype(str), sort=True)[0]


@dataclass
class Result:
    """Outcome of evaluating one system under one protocol.

    Attributes
    ----------
    name:
        System name.
    summary:
        One aggregated value per metric label.
    per_query:
        Per-query values of the ranking metrics (index: query; column ``user``
        plus one column per metric).
    protocol:
        The effective protocol settings and metric definitions.
    diagnostics:
        Counts that show how protocol choices affected this evaluation.
    per_user_error:
        Per-user values of the error metrics, if any were computed.
    """

    name: str
    summary: pd.Series
    per_query: pd.DataFrame
    protocol: dict[str, Any]
    diagnostics: dict[str, Any]
    per_user_error: pd.DataFrame | None = None

    @property
    def fingerprint(self) -> str:
        """Short hash of the protocol (not of the data or the results)."""
        blob = json.dumps(self.protocol, sort_keys=True, default=str).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def values(self, metric: str) -> pd.Series:
        """Return per-query values of a ranking metric, or per-user values of an error metric."""
        if metric in self.per_query.columns:
            return self.per_query[metric]
        if self.per_user_error is not None and metric in self.per_user_error.columns:
            return self.per_user_error[metric]
        raise KeyError(f"{metric!r} not computed; available: {list(self.summary.index)}")

    def card(self, title: str | None = None) -> str:
        """Return a markdown protocol card for this result."""
        from .report import protocol_card

        return protocol_card([self], title=title)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the result and its protocol."""
        return {
            "name": self.name,
            "rival_version": __version__,
            "protocol_fingerprint": self.fingerprint,
            "protocol": self.protocol,
            "summary": {k: (None if pd.isna(v) else float(v)) for k, v in self.summary.items()},
            "diagnostics": self.diagnostics,
        }

    def to_json(self, **kwargs: Any) -> str:
        """Return :meth:`to_dict` as a JSON string."""
        return json.dumps(self.to_dict(), indent=2, default=str, **kwargs)

    def __repr__(self) -> str:
        vals = ", ".join(f"{k}={v:.4f}" for k, v in self.summary.items())
        return f"Result({self.name!r}: {vals})"


class Evaluator:
    """Evaluate recommendations from any system under one explicit protocol.

    Parameters
    ----------
    train, test:
        Interaction frames with ``user`` and ``item`` columns, optionally
        ``rating`` (used as relevance) and ``timestamp``. ``train`` may also be
        a :class:`~rival.split.Split`, in which case ``test`` is omitted.
    metrics:
        Metric objects or specs such as ``["ndcg@10", "recall@20",
        "map@10(normalization=min_k_relevant)"]``.
    strategy:
        Candidate item strategy or its name (see :mod:`rival.candidates`).
    relevance_threshold:
        Test interactions with ``rating >= relevance_threshold`` are relevant.
        Required when the test data has graded ratings; defaults to 1 for
        implicit data.
    tie_break, seed, missing, no_relevant, average, duplicates, test_duplicates:
        Protocol choices; unset values take the defaults documented in
        :mod:`rival.protocol`.
    popularity:
        Item popularity used by popularity-stratified recall. Defaults to the
        number of relevant training interactions per item.
    split:
        Optional :class:`~rival.split.Split`, used only to document the split.
    columns:
        Mapping from canonical column names to the names used in the input
        frames, applied to train, test and recommendations.
    """

    def __init__(
        self,
        train: pd.DataFrame | Split,
        test: pd.DataFrame | None = None,
        *,
        metrics: Iterable[str | Metric],
        strategy: str | CandidateStrategy = "allitems",
        relevance_threshold: float | None = None,
        tie_break: str | None = None,
        seed: int | None = None,
        missing: str | None = None,
        no_relevant: str | None = None,
        average: str | None = None,
        duplicates: str | None = None,
        test_duplicates: str | None = None,
        popularity: pd.Series | None = None,
        split: Split | None = None,
        columns: Mapping[str, str] | None = None,
    ):
        if isinstance(train, Split):
            given = train
            split = split or given
            train, test = given.train, given.test
        if test is None:
            raise ValueError("pass a test frame, or a Split as the first argument")
        self.columns = dict(columns or {})
        self.train = normalize(train, kind="interactions", columns=self.columns)
        self.test = normalize(test, kind="interactions", columns=self.columns)
        self.settings = _protocol.resolve(
            tie_break=tie_break,
            seed=seed,
            missing=missing,
            no_relevant=no_relevant,
            average=average,
            duplicates=duplicates,
            test_duplicates=test_duplicates,
        )
        self.threshold = self._resolve_threshold(relevance_threshold)

        self.metrics: list[Metric] = [parse_metric(m) for m in metrics]
        labels = [m.label for m in self.metrics]
        if len(set(labels)) != len(labels):
            raise ValueError(f"duplicate metrics: {labels}")

        self.strategy = get_strategy(strategy)
        self.split = split
        self.bound = self.strategy.bind(
            self.train, self.test, self.threshold, test_duplicates=self.settings["test_duplicates"]
        )
        self.popularity = popularity if popularity is not None else self._default_popularity()
        self._data_info = {
            "train_interactions": int(len(self.train)),
            "test_interactions": int(len(self.test)),
            "users": int(pd.concat([self.train[USER], self.test[USER]]).nunique()),
            "items": int(pd.concat([self.train[ITEM], self.test[ITEM]]).nunique()),
            "train_fingerprint": _hash_frame(self.train, [USER, ITEM, RATING]),
            "test_fingerprint": _hash_frame(self.test, [USER, ITEM, RATING]),
        }

    def _resolve_threshold(self, threshold: float | None) -> float:
        if threshold is not None:
            return float(threshold)
        if RATING not in self.test.columns:
            return 1.0
        if self.test[RATING].nunique() > 1:
            raise ValueError(
                "the test data has graded ratings: set relevance_threshold explicitly "
                "(e.g. 4 for 1-5 star ratings, or 1 to treat every test rating as relevant)"
            )
        return float(self.test[RATING].min())

    def _default_popularity(self) -> pd.Series:
        tr = self.train
        if RATING in tr.columns:
            tr = tr[tr[RATING] >= self.threshold]
        return tr.groupby(ITEM).size()

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def candidates(self, users: Iterable | None = None) -> pd.DataFrame:
        """Return the ``query``, ``user``, ``item`` candidates a system should score."""
        return self.bound.candidates(users)

    @property
    def protocol(self) -> dict[str, Any]:
        """The effective protocol: every setting plus the metric definitions."""
        s = self.settings
        out = {
            "candidates": {
                "strategy": self.strategy.label,
                "params": self.strategy.params(),
                "description": self.strategy.describe(),
            },
            "relevance_threshold": self.threshold,
            "tie_break": s["tie_break"],
            "seed": s["seed"],
            "missing": s["missing"],
            "no_relevant": s["no_relevant"],
            "average": s["average"],
            "duplicates": s["duplicates"],
            "test_duplicates": s["test_duplicates"],
            "metrics": {m.label: m.definition() for m in self.metrics},
        }
        if self.split is not None:
            out["split"] = self.split.info
        return out

    def evaluate(self, recs: pd.DataFrame, name: str = "system") -> Result:
        """Evaluate one system.

        Parameters
        ----------
        recs:
            Recommendations with ``user``, ``item`` and ``score`` (or ``rank``)
            columns.
        name:
            System name used in reports.
        """
        diag: dict[str, Any] = {"data": dict(self._data_info)}
        recs = normalize(recs, kind="recommendations", columns=self.columns)
        n_nan = int(recs[SCORE].isna().sum())
        recs = recs[recs[SCORE].notna()]
        recs, n_dup = resolve_duplicates(recs, self.settings["duplicates"])
        check_id_overlap(recs, self.test)
        diag["recommendations"] = {
            "rows": int(len(recs) + n_nan),
            "nan_scores_dropped": n_nan,
            "duplicates": n_dup,
        }

        ranking = [m for m in self.metrics if isinstance(m, RankingMetric)]
        errors = [m for m in self.metrics if isinstance(m, ErrorMetric)]
        summary: dict[str, float] = {}
        per_query = pd.DataFrame()
        per_user_error = None
        if ranking:
            per_query, ranking_summary, ranking_diag = self._evaluate_ranking(recs, ranking)
            summary.update(ranking_summary)
            diag.update(ranking_diag)
        if errors:
            per_user_error, error_summary, error_diag = self._evaluate_errors(recs, errors)
            summary.update(error_summary)
            diag["error_metrics"] = error_diag
        diag["warnings"] = _warnings(diag, self.strategy.label)

        return Result(
            name=name,
            summary=pd.Series({m.label: summary[m.label] for m in self.metrics}, dtype=float),
            per_query=per_query,
            protocol=self.protocol,
            diagnostics=diag,
            per_user_error=per_user_error,
        )

    def evaluate_many(self, systems: Mapping[str, pd.DataFrame]) -> dict[str, Result]:
        """Evaluate several systems; ``systems`` maps names to recommendation frames."""
        return {name: self.evaluate(recs, name=name) for name, recs in systems.items()}

    # ------------------------------------------------------------------
    # ranking metrics
    # ------------------------------------------------------------------
    def _evaluate_ranking(self, recs: pd.DataFrame, metrics: list[RankingMetric]):
        filtered = self.bound.filter(recs)
        universe, counts = self._query_universe(filtered)
        qindex = pd.Index(universe[QUERY])
        lists, ranked, order, ground_truth = self._ranked_lists(filtered, qindex)

        users = universe[USER].to_numpy()
        columns: dict[str, np.ndarray] = {USER: users}
        summary = {}
        for m in metrics:
            if m.aggregation == "ratio":
                num, den = m.parts(lists)
                with np.errstate(invalid="ignore", divide="ignore"):
                    columns[m.label] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
                summary[m.label] = float(num.sum() / den.sum()) if den.sum() > 0 else np.nan
            else:
                columns[m.label] = m.compute(lists)
                summary[m.label] = self._aggregate(columns[m.label], users)
        per_query = pd.DataFrame(columns, index=qindex)
        per_query.index.name = QUERY

        diag = {
            "queries": counts,
            "candidates": self._candidate_diagnostics(recs, filtered, qindex, lists, ground_truth),
            "ranking": {
                "tie_break": self.settings["tie_break"],
                "tied_scores": _count_ties(ranked, order, lists.q),
            },
        }
        return per_query, summary, diag

    def _query_universe(self, filtered: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Select the queries to evaluate according to ``missing`` and ``no_relevant``."""
        s = self.settings
        queries, qrels = self.bound.queries, self.bound.qrels
        n_rel = qrels[qrels[REL].to_numpy() >= self.threshold].groupby(QUERY).size()
        has_relevant = queries[QUERY].map(n_rel).fillna(0).to_numpy() > 0
        has_recs = queries[QUERY].isin(pd.unique(filtered[QUERY])).to_numpy()
        keep = has_relevant if s["no_relevant"] == "exclude" else np.ones(len(queries), bool)
        n_missing = int((keep & ~has_recs).sum())
        if s["missing"] == "skip":
            keep = keep & has_recs
        counts = {
            "in_test": int(len(queries)),
            "evaluated": int(keep.sum()),
            "without_relevant": int((~has_relevant).sum()),
            "without_relevant_handling": s["no_relevant"],
            "without_recommendations": n_missing,
            "without_recommendations_handling": s["missing"],
        }
        return queries[keep].reset_index(drop=True), counts

    def _ranked_lists(self, filtered: pd.DataFrame, qindex: pd.Index):
        """Join relevance onto the candidate recommendations and rank them."""
        qrels = self.bound.qrels
        ranked = filtered[filtered[QUERY].isin(qindex)].merge(qrels, on=[QUERY, ITEM], how="left")
        in_ground_truth = ranked[REL].notna().to_numpy()
        rel = ranked[REL].fillna(0.0).to_numpy(dtype=float)
        relevant = in_ground_truth & (rel >= self.threshold)
        qcode = qindex.get_indexer(pd.Index(ranked[QUERY]))
        order = self._order(ranked, qcode, relevant)
        qcode, rel, relevant = qcode[order], rel[order], relevant[order]
        items = ranked[ITEM].to_numpy()[order]

        is_relevant = qrels[REL].to_numpy() >= self.threshold
        ground_truth = qrels[is_relevant & qrels[QUERY].isin(qindex).to_numpy()]
        gt_q = qindex.get_indexer(pd.Index(ground_truth[QUERY]))
        gt_items = ground_truth[ITEM].to_numpy()
        ranked_pairs = pd.MultiIndex.from_arrays([qcode, items])
        lists = RankedLists(
            n_queries=len(qindex),
            q=qcode,
            rank=rank_within_groups(qcode),
            rel=rel,
            relevant=relevant,
            item=items,
            list_len=np.bincount(qcode, minlength=len(qindex)),
            n_relevant=np.bincount(gt_q, minlength=len(qindex)),
            gt_q=gt_q,
            gt_item=gt_items,
            gt_rel=ground_truth[REL].to_numpy(dtype=float),
            gt_in_list=np.asarray(pd.MultiIndex.from_arrays([gt_q, gt_items]).isin(ranked_pairs)),
            popularity=self.popularity,
        )
        return lists, ranked, order, ground_truth

    def _order(self, ranked: pd.DataFrame, qcode: np.ndarray, relevant: np.ndarray) -> np.ndarray:
        """Sort order: query, then descending score, then the tie-break keys."""
        tie_break = self.settings["tie_break"]
        score = ranked[SCORE].to_numpy(dtype=float)
        item_codes = _sort_codes(ranked[ITEM].to_numpy()) if len(ranked) else np.zeros(0, int)
        if tie_break == "random":
            hash_key = f"rival{int(self.settings['seed']) % 10**11:011d}"  # must be 16 characters
            tie = pd.util.hash_pandas_object(
                ranked[[QUERY, ITEM]].astype(str), index=False, hash_key=hash_key
            ).to_numpy()
            keys: tuple[np.ndarray, ...] = (item_codes, tie)
        elif tie_break == "item_asc":
            keys = (item_codes,)
        elif tie_break == "item_desc":
            keys = (-item_codes,)
        elif tie_break == "pessimistic":
            keys = (item_codes, relevant.astype(int))
        elif tie_break == "optimistic":
            keys = (item_codes, -relevant.astype(int))
        else:  # "input": keep the order of the input rows
            keys = (np.arange(len(ranked)),)
        # np.lexsort sorts by the last key first
        return np.lexsort((*keys, -score, qcode))

    def _aggregate(self, values: np.ndarray, users: np.ndarray) -> float:
        col = pd.Series(values)
        if self.settings["average"] == "user":
            col = col.groupby(users).mean()
        return float(np.nanmean(col.to_numpy())) if col.notna().any() else np.nan

    def _candidate_diagnostics(self, recs, filtered, qindex, lists, ground_truth):
        bound = self.bound
        user_of = bound.queries.set_index(QUERY)[USER]
        reachable = bound.is_candidate(
            ground_truth[QUERY].map(user_of).to_numpy(), ground_truth[ITEM].to_numpy()
        )
        n_candidates = bound.n_candidates()
        mean_candidates = share_ranked = None
        if n_candidates is not None:
            nc = n_candidates.reindex(qindex).to_numpy(dtype=float)
            mean_candidates = float(np.mean(nc)) if len(nc) else None
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(nc > 0, lists.list_len / np.where(nc > 0, nc, 1), np.nan)
            if len(share) and not np.all(np.isnan(share)):
                share_ranked = float(np.nanmean(share))
        return {
            "recommended_pairs": int(recs[[USER, ITEM]].drop_duplicates().shape[0]),
            "pairs_kept_as_candidates": int(filtered[[USER, ITEM]].drop_duplicates().shape[0]),
            "mean_candidates_per_query": mean_candidates,
            "mean_share_of_candidates_ranked": share_ranked,
            "relevant_items": int(len(ground_truth)),
            "relevant_items_not_candidates": int((~reachable).sum()),
        }

    # ------------------------------------------------------------------
    # error metrics
    # ------------------------------------------------------------------
    def _evaluate_errors(self, recs: pd.DataFrame, metrics: list[ErrorMetric]):
        if RATING not in self.test.columns:
            raise ValueError("error metrics need a 'rating' column in the test data")
        test = self.test.groupby([USER, ITEM], as_index=False)[RATING].agg(
            self.settings["test_duplicates"]
        )
        merged = test.merge(recs[[USER, ITEM, SCORE]], on=[USER, ITEM], how="left")
        per_user = pd.DataFrame(index=pd.Index(pd.unique(merged[USER]), name=USER))
        summary = {}
        for m in metrics:
            pred = merged[SCORE]
            if m.missing != "skip":
                pred = pred.fillna(float(m.missing))
            err = merged[RATING] - pred
            ok = err.notna()
            values = pd.Series(
                m.per_rating(err[ok].to_numpy()), index=merged.loc[ok, USER].to_numpy()
            )
            by_user = values.groupby(level=0).mean().apply(m.finish)
            per_user[m.label] = by_user.reindex(per_user.index)
            if m.average == "global":
                summary[m.label] = float(m.finish(values.mean())) if len(values) else np.nan
            else:
                summary[m.label] = float(by_user.mean()) if len(by_user) else np.nan
        diag = {
            "test_ratings": int(len(test)),
            "without_prediction": int(merged[SCORE].isna().sum()),
        }
        return per_user, summary, diag


def _count_ties(ranked: pd.DataFrame, order: np.ndarray, qcode: np.ndarray) -> int:
    """Count ranked rows whose score equals the score of the row above in the same query."""
    if len(order) < 2:
        return 0
    score = ranked[SCORE].to_numpy()[order]
    return int(((score[1:] == score[:-1]) & (qcode[1:] == qcode[:-1])).sum())


_CAVEATS = {
    "RelPlusN": (
        "RelPlusN computes sampled metrics, which can order systems differently from "
        "full-ranking evaluation; report them alongside AllItems results"
    ),
    "UserTest": (
        "UserTest ranks only each user's own test items, which reveals the test set through "
        "the candidates and inflates all metrics; use it for diagnosis, not for comparison"
    ),
}


def _warnings(diag: dict[str, Any], strategy: str) -> list[str]:
    """Turn diagnostics into human-readable warnings."""
    out = []
    q = diag.get("queries")
    c = diag.get("candidates")
    r = diag.get("recommendations", {})
    if q:
        if q["without_recommendations"]:
            how = "scored 0" if q["without_recommendations_handling"] == "zero" else "left out"
            out.append(
                f"{q['without_recommendations']} of {q['in_test']} test queries had no "
                f"candidate recommendations ({how})"
            )
        if q["without_relevant"]:
            how = "excluded" if q["without_relevant_handling"] == "exclude" else "kept"
            out.append(f"{q['without_relevant']} test queries had no relevant items ({how})")
    if c:
        if c["recommended_pairs"] and c["pairs_kept_as_candidates"] < c["recommended_pairs"]:
            dropped = c["recommended_pairs"] - c["pairs_kept_as_candidates"]
            share = dropped / c["recommended_pairs"]
            out.append(
                f"{dropped} recommended (user, item) pairs ({share:.1%}) were not "
                f"{strategy} candidates and were dropped"
            )
        if c["relevant_items_not_candidates"]:
            share = c["relevant_items_not_candidates"] / max(c["relevant_items"], 1)
            out.append(
                f"{c['relevant_items_not_candidates']} relevant test items ({share:.1%}) can "
                f"never be ranked under {strategy} (e.g. items absent from the candidate pool), "
                "capping recall below 1"
            )
        share_ranked = c.get("mean_share_of_candidates_ranked")
        if (
            share_ranked is not None
            and share_ranked < 0.999
            and strategy in ("UserTest", "RelPlusN")
        ):
            out.append(f"on average only {share_ranked:.1%} of the candidates were scored")
        if strategy in _CAVEATS:
            out.append(_CAVEATS[strategy])
    if r.get("nan_scores_dropped"):
        out.append(f"{r['nan_scores_dropped']} recommendations with NaN scores were dropped")
    if r.get("duplicates"):
        out.append(f"{r['duplicates']} duplicated recommendations were resolved")
    ties = diag.get("ranking", {}).get("tied_scores")
    if ties:
        out.append(
            f"{ties} ranked items tie with the item above them; "
            f"order set by tie_break={diag['ranking']['tie_break']!r}"
        )
    return out
