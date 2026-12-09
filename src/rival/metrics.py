"""Metrics with explicit, named variants.

Every metric is a small frozen dataclass. Parameters that change the value a
metric reports (gain, discount, normalisation, treatment of short lists) are
named fields. A non-default variant is part of the metric's label, e.g.
``ndcg@10(gain=exp)``, so results computed with different variants cannot be
confused.

Ranking metrics are computed per *query*. For most candidate strategies a query
is a user; with :class:`~rival.candidates.RelPlusN` it is a (user, target item)
pair.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Ranked lists: the shared, vectorised representation all metrics read from
# ---------------------------------------------------------------------------
@dataclass
class RankedLists:
    """Ranked recommendations joined with relevance, one row per ranked item.

    Rows are sorted by query, then rank. Query codes run from 0 to
    ``n_queries - 1``.

    Attributes
    ----------
    n_queries:
        Number of evaluated queries.
    q, rank, rel, relevant, item:
        Per ranked row: query code, 1-based rank, relevance value from the test
        data (0 if absent), whether the item is relevant, and the item id.
    list_len, n_relevant:
        Per query: length of the ranked list and number of relevant items in
        the ground truth.
    gt_q, gt_item, gt_rel, gt_in_list:
        Per relevant ground-truth item: query code, item id, relevance value,
        and whether the item was ranked at all.
    popularity:
        Item popularity (used by popularity-stratified recall).
    """

    n_queries: int
    q: np.ndarray
    rank: np.ndarray
    rel: np.ndarray
    relevant: np.ndarray
    item: np.ndarray
    list_len: np.ndarray
    n_relevant: np.ndarray
    gt_q: np.ndarray
    gt_item: np.ndarray
    gt_rel: np.ndarray
    gt_in_list: np.ndarray
    popularity: pd.Series | None = None

    def top(self, k: int | None) -> np.ndarray:
        """Return a mask of relevant rows within the top ``k`` (all ranks if ``None``)."""
        return self.relevant if k is None else self.relevant & (self.rank <= k)

    def hits_at(self, k: int | None) -> np.ndarray:
        """Return the number of relevant items in the top ``k`` per query."""
        return np.bincount(self.q[self.top(k)], minlength=self.n_queries).astype(float)


def rank_within_groups(q: np.ndarray) -> np.ndarray:
    """Return the 1-based position of each element within runs of equal values of a sorted array."""
    if len(q) == 0:
        return np.zeros(0, dtype=np.int64)
    idx = np.arange(len(q))
    is_start = np.r_[True, q[1:] != q[:-1]]
    return idx - np.maximum.accumulate(np.where(is_start, idx, 0)) + 1


def _safe_div(num: np.ndarray, den: np.ndarray, zero_den: float = np.nan) -> np.ndarray:
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    out = np.full(num.shape, zero_den, dtype=float)
    ok = den != 0
    out[ok] = num[ok] / den[ok]
    return out


def _check_choice(name: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Metric:
    """Base class for all metrics."""

    #: Name used in metric specs and labels.
    name: ClassVar[str] = "metric"
    #: How per-query values are aggregated: ``"mean"`` or ``"ratio"``
    #: (sum of numerators over sum of denominators).
    aggregation: ClassVar[str] = "mean"

    @property
    def label(self) -> str:
        """Unique label, e.g. ``ndcg@10`` or ``map@10(normalization=min_k_relevant)``."""
        k = getattr(self, "k", None)
        base = self.name + (f"@{k}" if k is not None else "")
        variants = [
            f"{f.name}={getattr(self, f.name)}"
            for f in fields(self)
            if f.name != "k" and getattr(self, f.name) != f.default
        ]
        return base + (f"({','.join(variants)})" if variants else "")

    def definition(self) -> str:
        """Return a plain-language definition for protocol cards."""
        return self.label

    def __str__(self) -> str:
        return self.label


@dataclass(frozen=True)
class RankingMetric(Metric):
    """Base class for metrics computed on ranked lists."""

    k: int | None

    def __post_init__(self):
        if self.k is not None and self.k < 1:
            raise ValueError("cutoff k must be a positive integer")

    def compute(self, lists: RankedLists) -> np.ndarray:
        """Return one value per query."""
        raise NotImplementedError

    def parts(self, lists: RankedLists) -> tuple[np.ndarray, np.ndarray]:
        """Return per-query numerators and denominators (``aggregation == "ratio"`` only)."""
        raise NotImplementedError

    def _cut(self) -> str:
        return "the full ranked list" if self.k is None else f"the top {self.k}"


@dataclass(frozen=True)
class ErrorMetric(Metric):
    """Base class for rating-prediction error metrics."""

    average: str
    missing: Any

    def __post_init__(self):
        _check_choice("average", self.average, ("global", "user"))
        if self.missing != "skip" and not isinstance(self.missing, (int, float)):
            raise ValueError("missing must be 'skip' or a number")

    def per_rating(self, err: np.ndarray) -> np.ndarray:
        """Return the per-rating loss for prediction errors ``err``."""
        raise NotImplementedError

    def finish(self, value):
        """Transform a mean loss into the reported value."""
        return value


# ---------------------------------------------------------------------------
# Ranking metrics
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Precision(RankingMetric):
    """Fraction of the top-k that is relevant.

    Parameters
    ----------
    k:
        Cutoff; ``None`` evaluates the full list.
    short_lists:
        ``"pad"`` divides by k even when a list has fewer than k items
        (missing positions count as non-relevant, as in trec_eval);
        ``"truncate"`` divides by the list length.
    """

    k: int | None = None
    short_lists: str = "pad"
    name: ClassVar[str] = "precision"

    def __post_init__(self):
        super().__post_init__()
        _check_choice("short_lists", self.short_lists, ("pad", "truncate"))

    def compute(self, lists):
        hits = lists.hits_at(self.k)
        if self.k is None:
            den = lists.list_len
        elif self.short_lists == "pad":
            den = np.full(lists.n_queries, self.k)
        else:
            den = np.minimum(lists.list_len, self.k)
        return _safe_div(hits, den, zero_den=0.0)

    def definition(self):
        if self.k is None:
            return "relevant items retrieved / length of the ranked list"
        den = "k" if self.short_lists == "pad" else "min(k, list length)"
        return f"relevant items in {self._cut()} / {den}"


@dataclass(frozen=True)
class Recall(RankingMetric):
    """Fraction of the relevant test items found in the top-k.

    Parameters
    ----------
    k:
        Cutoff; ``None`` evaluates the full list.
    denominator:
        ``"relevant"`` divides by all relevant items; ``"min_k_relevant"``
        divides by ``min(k, #relevant)``, so a perfect top-k always scores 1
        (sometimes called capped or normalised recall).
    """

    k: int | None = None
    denominator: str = "relevant"
    name: ClassVar[str] = "recall"

    def __post_init__(self):
        super().__post_init__()
        _check_choice("denominator", self.denominator, ("relevant", "min_k_relevant"))

    def compute(self, lists):
        den = lists.n_relevant.astype(float)
        if self.denominator == "min_k_relevant" and self.k is not None:
            den = np.minimum(den, self.k)
        return _safe_div(lists.hits_at(self.k), den)

    def definition(self):
        den = "#relevant" if self.denominator == "relevant" else "min(k, #relevant)"
        return f"relevant items in {self._cut()} / {den}"


@dataclass(frozen=True)
class HitRate(RankingMetric):
    """1 if at least one relevant item is in the top-k, else 0."""

    k: int | None = None
    name: ClassVar[str] = "hitrate"

    def compute(self, lists):
        return (lists.hits_at(self.k) > 0).astype(float)

    def definition(self):
        return f"1 if any relevant item is in {self._cut()}, else 0"


@dataclass(frozen=True)
class MRR(RankingMetric):
    """Reciprocal rank of the first relevant item (0 if there is none in the top-k)."""

    k: int | None = None
    name: ClassVar[str] = "mrr"

    def compute(self, lists):
        mask = lists.top(self.k)
        first = np.full(lists.n_queries, np.inf)
        np.minimum.at(first, lists.q[mask], lists.rank[mask].astype(float))
        return np.where(np.isinf(first), 0.0, 1.0 / first)

    def definition(self):
        return f"1 / rank of the first relevant item in {self._cut()} (0 if none)"


@dataclass(frozen=True)
class MAP(RankingMetric):
    """Average precision: the sum of precision@r over the ranks r of relevant items, normalised.

    Parameters
    ----------
    k:
        Cutoff; ``None`` evaluates the full list.
    normalization:
        The denominator. ``"relevant"``: all relevant test items (as in
        trec_eval). ``"min_k_relevant"``: ``min(k, #relevant)``.
        ``"retrieved_relevant"``: the relevant items retrieved in the top-k.
    """

    k: int | None = None
    normalization: str = "relevant"
    name: ClassVar[str] = "map"

    def __post_init__(self):
        super().__post_init__()
        _check_choice(
            "normalization",
            self.normalization,
            ("relevant", "min_k_relevant", "retrieved_relevant"),
        )

    def compute(self, lists):
        rel = lists.relevant.astype(float)
        # running count of relevant items within each query (rows are sorted by query, then rank)
        hits_so_far = np.cumsum(rel)
        if len(rel):
            idx = np.arange(len(rel))
            is_start = np.r_[True, lists.q[1:] != lists.q[:-1]]
            start = np.maximum.accumulate(np.where(is_start, idx, 0))
            hits_so_far = hits_so_far - (np.cumsum(rel) - rel)[start]
        precision_at_rank = hits_so_far / np.maximum(lists.rank, 1)
        mask = lists.top(self.k)
        num = np.bincount(lists.q[mask], weights=precision_at_rank[mask], minlength=lists.n_queries)
        if self.normalization == "retrieved_relevant":
            out = _safe_div(num, lists.hits_at(self.k), zero_den=0.0)
            out[lists.n_relevant == 0] = np.nan
            return out
        den = lists.n_relevant.astype(float)
        if self.normalization == "min_k_relevant" and self.k is not None:
            den = np.minimum(den, self.k)
        return _safe_div(num, den)

    def definition(self):
        den = {
            "relevant": "#relevant",
            "min_k_relevant": "min(k, #relevant)",
            "retrieved_relevant": "relevant items retrieved",
        }[self.normalization]
        return (
            f"sum of precision@r over relevant items at ranks r in {self._cut()}, divided by {den}"
        )


_GAINS = ("binary", "linear", "exp")
_DISCOUNTS = ("log2", "jarvelin")
_IDEALS = ("all_relevant", "ranked")


@dataclass(frozen=True)
class NDCG(RankingMetric):
    """Normalised discounted cumulative gain.

    Only relevant items (relevance at or above the threshold) contribute gain.

    Parameters
    ----------
    k:
        Cutoff; ``None`` evaluates the full list.
    gain:
        ``"binary"`` (1), ``"linear"`` (the relevance value, e.g. the rating)
        or ``"exp"`` (2^rel - 1, Burges et al., ICML 2005).
    discount:
        ``"log2"`` (1 / log2(r + 1)) or ``"jarvelin"`` (1 / max(1, log2 r),
        Järvelin & Kekäläinen, TOIS 2002, with b = 2).
    ideal:
        ``"all_relevant"`` builds the ideal ranking from all relevant test
        items of the query. ``"ranked"`` uses only the relevant items that were
        ranked at all, as libraries that only see the scored items do (e.g.
        scikit-learn's ``ndcg_score``); this can only inflate NDCG.
    """

    k: int | None = None
    gain: str = "binary"
    discount: str = "log2"
    ideal: str = "all_relevant"
    name: ClassVar[str] = "ndcg"

    def __post_init__(self):
        super().__post_init__()
        _check_choice("gain", self.gain, _GAINS)
        _check_choice("discount", self.discount, _DISCOUNTS)
        _check_choice("ideal", self.ideal, _IDEALS)

    def _gain(self, rel: np.ndarray) -> np.ndarray:
        if self.gain == "binary":
            return np.ones_like(rel, dtype=float)
        if self.gain == "linear":
            return rel.astype(float)
        return np.power(2.0, rel) - 1.0

    def _discount(self, rank: np.ndarray) -> np.ndarray:
        rank = rank.astype(float)
        if self.discount == "log2":
            return 1.0 / np.log2(rank + 1.0)
        return 1.0 / np.maximum(1.0, np.log2(rank))

    def compute(self, lists):
        mask = lists.top(self.k)
        contrib = self._gain(lists.rel[mask]) * self._discount(lists.rank[mask])
        dcg = np.bincount(lists.q[mask], weights=contrib, minlength=lists.n_queries)

        keep = lists.gt_in_list if self.ideal == "ranked" else np.ones(len(lists.gt_q), bool)
        gq, gain = lists.gt_q[keep], self._gain(lists.gt_rel[keep])
        order = np.lexsort((-gain, gq))
        gq, gain = gq[order], gain[order]
        ideal_rank = rank_within_groups(gq)
        in_cut = np.ones(len(gq), dtype=bool) if self.k is None else ideal_rank <= self.k
        idcg = np.bincount(
            gq[in_cut],
            weights=gain[in_cut] * self._discount(ideal_rank[in_cut]),
            minlength=lists.n_queries,
        )
        out = _safe_div(dcg, idcg)
        if self.ideal == "ranked":
            # no relevant item ranked: the ideal is empty, but the query is a miss, not undefined
            out[(idcg == 0) & (lists.n_relevant > 0)] = 0.0
        return out

    def definition(self):
        gain = {"binary": "1", "linear": "rel", "exp": "2^rel - 1"}[self.gain]
        discount = {"log2": "log2(r + 1)", "jarvelin": "max(1, log2 r)"}[self.discount]
        ideal = (
            "all relevant test items of the query"
            if self.ideal == "all_relevant"
            else "the relevant items that were ranked"
        )
        return (
            f"DCG over {self._cut()} with gain {gain} and discount 1/{discount}, "
            f"normalised by the ideal DCG of {ideal}"
        )


@dataclass(frozen=True)
class PopularityStratifiedRecall(RankingMetric):
    """Popularity-stratified recall (Steck, RecSys 2011).

    Each relevant item is weighted by ``pop(i) ** (-gamma / (gamma + 1))``,
    where ``pop(i)`` is its number of relevant training interactions. Items
    unseen in training get weight 0. The summary value is the sum of weighted
    hits divided by the sum of weighted relevant items, pooled over all queries.

    Parameters
    ----------
    k:
        Cutoff; ``None`` evaluates the full list.
    gamma:
        Strength of the popularity correction (0 gives plain pooled recall).
    """

    k: int | None = None
    gamma: float = 1.0
    name: ClassVar[str] = "psrecall"
    aggregation: ClassVar[str] = "ratio"

    def weights(self, items: np.ndarray, popularity: pd.Series) -> np.ndarray:
        """Return the stratification weight of each item."""
        pop = pd.Series(items).map(popularity).fillna(0).to_numpy(dtype=float)
        w = np.zeros_like(pop)
        seen = pop > 0
        w[seen] = np.power(pop[seen], -self.gamma / (self.gamma + 1.0))
        return w

    def parts(self, lists: RankedLists) -> tuple[np.ndarray, np.ndarray]:
        """Return per-query numerators (weighted hits) and denominators (weighted relevant)."""
        if lists.popularity is None:
            raise ValueError("popularity-stratified recall needs item popularity")
        mask = lists.top(self.k)
        num = np.bincount(
            lists.q[mask],
            weights=self.weights(lists.item[mask], lists.popularity),
            minlength=lists.n_queries,
        )
        den = np.bincount(
            lists.gt_q,
            weights=self.weights(lists.gt_item, lists.popularity),
            minlength=lists.n_queries,
        )
        return num, den

    def compute(self, lists):
        num, den = self.parts(lists)
        return _safe_div(num, den)

    def definition(self):
        return (
            f"weighted relevant items in {self._cut()} / weighted relevant items, "
            f"weight pop^(-{self.gamma}/({self.gamma}+1)), pooled over queries"
        )


# ---------------------------------------------------------------------------
# Error metrics (rating prediction)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RMSE(ErrorMetric):
    """Root mean squared error between predicted scores and test ratings.

    Parameters
    ----------
    average:
        ``"global"`` pools all test ratings; ``"user"`` averages per-user RMSE.
    missing:
        ``"skip"`` ignores test ratings without a prediction; a number fills
        them with that value.
    """

    average: str = "global"
    missing: Any = "skip"
    name: ClassVar[str] = "rmse"

    def per_rating(self, err):
        return err**2

    def finish(self, value):
        return np.sqrt(value)

    def definition(self):
        return (
            f"square root of the mean squared error, averaged {self.average}ly; "
            f"missing predictions: {self.missing}"
        )


@dataclass(frozen=True)
class MAE(ErrorMetric):
    """Mean absolute error between predicted scores and test ratings.

    Parameters
    ----------
    average:
        ``"global"`` pools all test ratings; ``"user"`` averages per-user MAE.
    missing:
        ``"skip"`` ignores test ratings without a prediction; a number fills
        them with that value.
    """

    average: str = "global"
    missing: Any = "skip"
    name: ClassVar[str] = "mae"

    def per_rating(self, err):
        return np.abs(err)

    def definition(self):
        return (
            f"mean absolute error, averaged {self.average}ly; missing predictions: {self.missing}"
        )


# ---------------------------------------------------------------------------
# Parsing metric specs
# ---------------------------------------------------------------------------
METRICS: dict[str, type[Metric]] = {
    cls.name: cls
    for cls in (
        Precision,
        Recall,
        HitRate,
        MRR,
        MAP,
        NDCG,
        PopularityStratifiedRecall,
        RMSE,
        MAE,
    )
}
_ALIASES = {
    "p": "precision",
    "r": "recall",
    "hr": "hitrate",
    "hit": "hitrate",
    "ap": "map",
    "psr": "psrecall",
}
_SPEC = re.compile(r"^\s*(?P<name>[a-zA-Z_]+)\s*(?:@\s*(?P<k>\d+))?\s*(?:\((?P<args>[^)]*)\))?\s*$")


def _coerce(value: str) -> Any:
    v = value.strip()
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return v


def parse_metric(spec: str | Metric) -> Metric:
    """Parse a metric spec such as ``"ndcg@10"`` or ``"map@20(normalization=min_k_relevant)"``.

    Parameters
    ----------
    spec:
        A spec string, or a :class:`Metric`, which is returned unchanged.
    """
    if isinstance(spec, Metric):
        return spec
    match = _SPEC.match(spec)
    if not match:
        raise ValueError(f"cannot parse metric spec {spec!r}")
    name = _ALIASES.get(match["name"].lower(), match["name"].lower())
    if name not in METRICS:
        raise ValueError(f"unknown metric {match['name']!r}; known: {sorted(METRICS)}")
    cls = METRICS[name]
    kwargs: dict[str, Any] = {}
    if match["k"] is not None:
        if issubclass(cls, ErrorMetric):
            raise ValueError(f"{name} does not take a cutoff")
        kwargs["k"] = int(match["k"])
    for part in filter(None, (p.strip() for p in (match["args"] or "").split(","))):
        key, sep, val = part.partition("=")
        if not sep:
            raise ValueError(f"metric argument {part!r} must look like key=value")
        kwargs[key.strip()] = _coerce(val)
    valid = {f.name for f in fields(cls)}
    unknown = set(kwargs) - valid
    if unknown:
        raise ValueError(f"{name} has no parameter(s) {sorted(unknown)}; valid: {sorted(valid)}")
    return cls(**kwargs)
