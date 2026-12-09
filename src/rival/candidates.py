"""Candidate item strategies.

A candidate strategy decides *which items are ranked for whom*. It is often
the evaluation choice that moves results the most, and the one most often left
unreported.

Available strategies:

==============  ==============================================================
``TrainItems``  items seen in training, minus the user's own training items
``TestItems``   items seen in test, minus the user's own training items
``AllItems``    items seen in training or test, minus the user's training items
``UserTest``    only the user's own test items
``RelPlusN``    each relevant test item ranked against N sampled items
``NoFilter``    whatever the system returned (no candidate restriction)
==============  ==============================================================

``AllItems`` (full ranking) is the default and the recommended choice for
comparing systems. ``RelPlusN`` yields *sampled* metrics, which are cheaper but
can order systems differently from full ranking (Krichene & Rendle, KDD 2020).
``UserTest`` reveals the test set through the candidates and is mainly useful
for diagnosis.

A strategy is *bound* once to a train/test pair with
:meth:`CandidateStrategy.bind`. Every system evaluated by the same
:class:`~rival.Evaluator` is therefore ranked against exactly the same
candidates, which matters for ``RelPlusN`` because its sampled items must be
shared between systems.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .data import ITEM, QUERY, RATING, REL, SCORE, USER

TARGET = "target"


def _pairs(user: Iterable, item: Iterable) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([np.asarray(user), np.asarray(item)])


def _frame_pairs(df: pd.DataFrame) -> pd.MultiIndex:
    return _pairs(df[USER].to_numpy(), df[ITEM].to_numpy())


def _relevance(test: pd.DataFrame, duplicates: str) -> pd.DataFrame:
    """Collapse test interactions into one relevance value per (user, item)."""
    if duplicates not in ("max", "sum", "first"):
        raise ValueError("test_duplicates must be 'max', 'sum' or 'first'")
    t = test[[USER, ITEM]].copy()
    t[REL] = test[RATING].to_numpy(dtype=float) if RATING in test.columns else 1.0
    return t.groupby([USER, ITEM], as_index=False, sort=False).agg({REL: duplicates})


def _sortable(values: np.ndarray) -> bool:
    try:
        np.sort(np.asarray(values))
    except TypeError:
        return False
    return True


# ---------------------------------------------------------------------------
# Bound strategies: a strategy applied to one train/test pair
# ---------------------------------------------------------------------------
class BoundStrategy(ABC):
    """A candidate strategy applied to a concrete train/test pair.

    Attributes
    ----------
    strategy:
        The strategy that produced this object.
    queries:
        One row per query with columns ``query`` and ``user`` (and ``target``
        for :class:`RelPlusN`).
    qrels:
        Ground truth with columns ``query``, ``item`` and ``rel``.
    """

    def __init__(self, strategy: CandidateStrategy, queries: pd.DataFrame, qrels: pd.DataFrame):
        self.strategy = strategy
        self.queries = queries
        self.qrels = qrels

    @abstractmethod
    def is_candidate(self, user: np.ndarray, item: np.ndarray) -> np.ndarray:
        """Return whether each (user, item) pair is a candidate for that user."""

    @abstractmethod
    def n_candidates(self) -> pd.Series | None:
        """Return the number of candidate items per query (``None`` if unbounded)."""

    @abstractmethod
    def candidates(self, users: Iterable | None = None) -> pd.DataFrame:
        """Materialise the candidate ``query``, ``user``, ``item`` triples.

        Use this to ask a recommender to score exactly the candidate set. For
        pool-based strategies the result has about ``n_users * n_items`` rows,
        so pass ``users`` to work in batches.
        """

    def filter(self, recs: pd.DataFrame) -> pd.DataFrame:
        """Restrict recommendations to candidates.

        Returns a frame with columns ``query``, ``user``, ``item`` and ``score``.
        """
        keep = recs[USER].isin(self.queries[USER]).to_numpy() & self.is_candidate(
            recs[USER].to_numpy(), recs[ITEM].to_numpy()
        )
        out = recs.loc[keep, [USER, ITEM, SCORE]].copy()
        out.insert(0, QUERY, out[USER].to_numpy())
        return out.reset_index(drop=True)

    def _selected_queries(self, users: Iterable | None) -> pd.DataFrame:
        if users is None:
            return self.queries
        return self.queries[self.queries[USER].isin(np.asarray(list(users)))]

    def _per_query(self, per_user: pd.Series) -> pd.Series:
        q = self.queries.set_index(QUERY)[USER]
        return q.map(per_user).fillna(0).astype(int)


class _PoolBound(BoundStrategy):
    """Candidates are an item pool minus the user's training items."""

    def __init__(self, strategy, queries, qrels, pool: pd.Index, train_pairs: pd.MultiIndex):
        super().__init__(strategy, queries, qrels)
        self.pool = pool
        self.train_pairs = train_pairs

    def is_candidate(self, user, item):
        return pd.Index(item).isin(self.pool) & ~_pairs(user, item).isin(self.train_pairs)

    def n_candidates(self):
        tr = self.train_pairs.to_frame(index=False, name=[USER, ITEM])
        tr = tr[tr[ITEM].isin(self.pool)].drop_duplicates()
        excluded = self._per_query(tr.groupby(USER).size())
        return (len(self.pool) - excluded).astype(int)

    def candidates(self, users=None):
        q = self._selected_queries(users)
        grid = q[[QUERY, USER]].merge(pd.DataFrame({ITEM: self.pool}), how="cross")
        return grid[~_frame_pairs(grid).isin(self.train_pairs)].reset_index(drop=True)


class _UserTestBound(BoundStrategy):
    """Candidates are the user's own test items."""

    def __init__(self, strategy, queries, qrels, test_pairs: pd.MultiIndex):
        super().__init__(strategy, queries, qrels)
        self.test_pairs = test_pairs

    def is_candidate(self, user, item):
        return _pairs(user, item).isin(self.test_pairs)

    def n_candidates(self):
        tp = self.test_pairs.to_frame(index=False, name=[USER, ITEM])
        return self._per_query(tp.groupby(USER).size())

    def candidates(self, users=None):
        q = self._selected_queries(users)
        tp = self.test_pairs.to_frame(index=False, name=[USER, ITEM])
        return q[[QUERY, USER]].merge(tp, on=USER).reset_index(drop=True)


class _NoFilterBound(BoundStrategy):
    """Every recommended item is a candidate."""

    def is_candidate(self, user, item):
        return np.ones(len(user), dtype=bool)

    def n_candidates(self):
        return None

    def candidates(self, users=None):
        raise ValueError("NoFilter has no candidate set: the system decides what to rank")


class _ExplicitBound(BoundStrategy):
    """Candidates are listed explicitly per query (used by RelPlusN)."""

    def __init__(self, strategy, queries, qrels, query_items: pd.DataFrame):
        super().__init__(strategy, queries, qrels)
        self.query_items = query_items
        self._candidate_pairs = _frame_pairs(query_items)

    def is_candidate(self, user, item):
        return _pairs(user, item).isin(self._candidate_pairs)

    def filter(self, recs):
        # one recommendation may serve several queries of the same user
        out = recs[[USER, ITEM, SCORE]].merge(self.query_items, on=[USER, ITEM], how="inner")
        return out[[QUERY, USER, ITEM, SCORE]]

    def n_candidates(self):
        sizes = self.query_items.groupby(QUERY).size()
        return sizes.reindex(self.queries[QUERY], fill_value=0)

    def candidates(self, users=None):
        q = self._selected_queries(users)
        qi = self.query_items
        return qi[qi[QUERY].isin(q[QUERY])].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------
class CandidateStrategy(ABC):
    """Base class for candidate item strategies."""

    #: Short name used in protocol cards.
    label: str = "base"

    def params(self) -> dict[str, Any]:
        """Return the parameters that identify this strategy."""
        return {}

    def describe(self) -> str:
        """Return a one-line, human-readable description."""
        doc = (self.__doc__ or self.label).strip()
        return doc.splitlines()[0]

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params().items())
        return f"{type(self).__name__}({args})"

    def bind(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        threshold: float,
        *,
        test_duplicates: str = "max",
    ) -> BoundStrategy:
        """Apply the strategy to a train/test pair.

        Parameters
        ----------
        train, test:
            Interaction frames with canonical column names.
        threshold:
            Test interactions with relevance ``>= threshold`` are relevant.
        test_duplicates:
            How repeated (user, item) test interactions are combined:
            ``"max"``, ``"sum"`` or ``"first"``.
        """
        rel = _relevance(test, test_duplicates)
        users = pd.unique(rel[USER])
        queries = pd.DataFrame({QUERY: users, USER: users})
        qrels = rel.rename(columns={USER: QUERY})[[QUERY, ITEM, REL]]
        return self._bind(train, test, rel, queries, qrels, threshold)

    @abstractmethod
    def _bind(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        rel: pd.DataFrame,
        queries: pd.DataFrame,
        qrels: pd.DataFrame,
        threshold: float,
    ) -> BoundStrategy:
        """Build the bound strategy from the collapsed test relevance ``rel``."""


class _PoolStrategy(CandidateStrategy):
    def _bind(self, train, test, rel, queries, qrels, threshold):
        return _PoolBound(self, queries, qrels, self._pool(train, test), _frame_pairs(train))

    @abstractmethod
    def _pool(self, train: pd.DataFrame, test: pd.DataFrame) -> pd.Index: ...


class TrainItems(_PoolStrategy):
    """Items in the training set, minus the user's own training items."""

    label = "TrainItems"

    def _pool(self, train, test):
        return pd.Index(pd.unique(train[ITEM]))


class TestItems(_PoolStrategy):
    """Items in the test set (any user), minus the user's own training items."""

    __test__ = False  # not a pytest test class
    label = "TestItems"

    def _pool(self, train, test):
        return pd.Index(pd.unique(test[ITEM]))


class AllItems(_PoolStrategy):
    """Items in the training or test set, minus the user's own training items."""

    label = "AllItems"

    def _pool(self, train, test):
        items = np.concatenate([train[ITEM].to_numpy(), test[ITEM].to_numpy()])
        return pd.Index(pd.unique(items))


class UserTest(CandidateStrategy):
    """Only the user's own test items (relevant and non-relevant).

    Because the candidates are exactly the test items, the candidate set itself
    reveals the test data; metrics are inflated and systems can be ordered
    differently than under full ranking.
    """

    label = "UserTest"

    def _bind(self, train, test, rel, queries, qrels, threshold):
        return _UserTestBound(self, queries, qrels, _frame_pairs(rel))


class NoFilter(CandidateStrategy):
    """No candidate restriction: whatever the system returned is ranked."""

    label = "NoFilter"

    def _bind(self, train, test, rel, queries, qrels, threshold):
        return _NoFilterBound(self, queries, qrels)


@dataclass(repr=False)
class RelPlusN(CandidateStrategy):
    """Each relevant test item ranked against N sampled non-relevant items.

    One query is created per (user, relevant test item). Its candidates are
    the target item plus ``n`` items sampled once per user from the items in
    training or test, excluding the user's training items and relevant test
    items. Only the target counts as relevant in its query. This is the
    protocol of Koren (KDD 2008) and Cremonesi et al. (RecSys 2010).

    Sampled metrics are not consistent with full-ranking metrics: they can
    order systems differently (Krichene & Rendle, KDD 2020). Prefer
    :class:`AllItems` for comparisons, and report sampled results alongside it.

    Parameters
    ----------
    n:
        Number of sampled items per user.
    seed:
        Seed for the sampler.
    """

    n: int = 100
    seed: int = 0

    label = "RelPlusN"

    def __post_init__(self):
        if self.n < 0:
            raise ValueError("n must be non-negative")

    def params(self):
        return {"n": self.n, "seed": self.seed}

    def describe(self) -> str:
        return (
            f"each relevant test item ranked against {self.n} items sampled per user "
            f"(seed {self.seed}) from items that are neither training items nor relevant "
            "test items of the user"
        )

    def _bind(self, train, test, rel, queries, qrels, threshold):
        relevant = rel[rel[REL] >= threshold]
        all_items = pd.unique(np.concatenate([train[ITEM].to_numpy(), test[ITEM].to_numpy()]))
        catalog = pd.Index(np.sort(all_items) if _sortable(all_items) else all_items)
        train_codes = (
            pd.Series(catalog.get_indexer(train[ITEM]))
            .groupby(train[USER].to_numpy(), sort=False)
            .agg(list)
        )
        groups = dict(tuple(relevant.groupby(USER, sort=False)))
        users = pd.Index(list(groups))
        # iterate users in a fixed order so that the sample depends only on the seed
        if _sortable(users.to_numpy()):
            users = users.sort_values()
        rng = np.random.default_rng(self.seed)

        query_rows, item_rows, qrel_rows = [], [], []
        for user in users:
            g = groups[user]
            blocked = np.zeros(len(catalog), dtype=bool)
            blocked[train_codes.get(user, [])] = True
            blocked[catalog.get_indexer(g[ITEM])] = True
            pool = np.flatnonzero(~blocked)
            size = min(self.n, len(pool))
            sampled = pool[rng.choice(len(pool), size=size, replace=False)] if size else pool[:0]
            sampled_items = catalog[np.sort(sampled)].tolist()
            for target, value in zip(g[ITEM].tolist(), g[REL].tolist(), strict=True):
                qid = f"{user}|{target}"
                query_rows.append((qid, user, target))
                qrel_rows.append((qid, target, value))
                item_rows.append((qid, user, target))
                item_rows.extend((qid, user, i) for i in sampled_items)

        return _ExplicitBound(
            self,
            pd.DataFrame(query_rows, columns=[QUERY, USER, TARGET]),
            pd.DataFrame(qrel_rows, columns=[QUERY, ITEM, REL]),
            pd.DataFrame(item_rows, columns=[QUERY, USER, ITEM]),
        )


_BY_NAME: dict[str, type[CandidateStrategy]] = {
    "trainitems": TrainItems,
    "testitems": TestItems,
    "allitems": AllItems,
    "usertest": UserTest,
    "nofilter": NoFilter,
    "relplusn": RelPlusN,
}


def get_strategy(spec: str | CandidateStrategy) -> CandidateStrategy:
    """Build a strategy from a spec such as ``"allitems"`` or ``"relplusn:n=100,seed=1"``."""
    if isinstance(spec, CandidateStrategy):
        return spec
    name, _, args = str(spec).partition(":")
    key = name.strip().lower().replace("_", "").replace("-", "")
    cls = _BY_NAME.get(key)
    if cls is None:
        raise ValueError(f"unknown candidate strategy {spec!r}; choose from {sorted(_BY_NAME)}")
    kwargs: dict[str, Any] = {}
    for part in filter(None, (a.strip() for a in args.split(","))):
        k, _, v = part.partition("=")
        v = v.strip()
        kwargs[k.strip()] = int(v) if v.lstrip("-").isdigit() else v
    return cls(**kwargs)
