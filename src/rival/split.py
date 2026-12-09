"""Train/test splitting.

Every splitter is seeded, keeps all extra columns, and returns :class:`Split`
objects that record how they were made, so the split can be reported in the
protocol card.

Splitting is deliberately minimal: data loading, filtering (k-cores and the
like) and dataset versioning are better handled by dedicated tools.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .data import ITEM, TIMESTAMP, USER


@dataclass
class Split:
    """A train/test pair plus the parameters that produced it.

    Unpacks like a tuple: ``train, test = split``.
    """

    train: pd.DataFrame
    test: pd.DataFrame
    info: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        """Return a short description such as ``random(test_size=0.2, per_user=True, seed=1)``."""
        params = ", ".join(f"{k}={v}" for k, v in self.info.items() if k != "method")
        return f"{self.info.get('method', 'custom')}({params})"

    def __iter__(self):
        yield self.train
        yield self.test


def _check(data: pd.DataFrame, need_time: bool = False) -> pd.DataFrame:
    required = (USER, ITEM, TIMESTAMP) if need_time else (USER, ITEM)
    for col in required:
        if col not in data.columns:
            raise ValueError(f"data needs a '{col}' column")
    return data.reset_index(drop=True)


def _check_fraction(test_size: float) -> None:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be in (0, 1)")


def _round_half_up(x: np.ndarray | float) -> np.ndarray:
    return np.floor(np.asarray(x) + 0.5).astype(np.int64)


def _position_within_user(data: pd.DataFrame, *keys: np.ndarray) -> np.ndarray:
    """Return the 0-based position of each row within its user, ordered by ``keys``.

    The first key is the primary sort key.
    """
    order = np.lexsort((*reversed(keys), pd.factorize(data[USER])[0]))
    users_sorted = data[USER].to_numpy()[order]
    positions = np.empty(len(data), dtype=np.int64)
    positions[order] = (
        pd.Series(users_sorted).groupby(users_sorted, sort=False).cumcount().to_numpy()
    )
    return positions


def _user_sizes(data: pd.DataFrame) -> np.ndarray:
    return data.groupby(USER, sort=False)[USER].transform("size").to_numpy()


def _make(data: pd.DataFrame, is_test: np.ndarray, info: dict[str, Any]) -> Split:
    return Split(
        data[~is_test].reset_index(drop=True),
        data[is_test].reset_index(drop=True),
        info,
    )


def random_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
    *,
    per_user: bool = False,
    seed: int = 0,
) -> Split:
    """Random hold-out split.

    Parameters
    ----------
    data:
        Interactions with ``user`` and ``item`` columns.
    test_size:
        Fraction of interactions to hold out, rounded half up.
    per_user:
        If false, hold out ``round(test_size * n)`` interactions chosen
        uniformly at random. If true, hold out ``round(test_size * n_u)``
        interactions of every user ``u``.
    seed:
        Random seed.
    """
    _check_fraction(test_size)
    data = _check(data)
    rng = np.random.default_rng(seed)
    if per_user:
        sizes = _user_sizes(data)
        position = _position_within_user(data, rng.random(len(data)))
        is_test = position >= sizes - _round_half_up(sizes * test_size)
    else:
        is_test = np.zeros(len(data), dtype=bool)
        is_test[rng.permutation(len(data))[: _round_half_up(len(data) * test_size)]] = True
    info = {"method": "random", "test_size": test_size, "per_user": per_user, "seed": seed}
    return _make(data, is_test, info)


def temporal_split(
    data: pd.DataFrame,
    test_size: float = 0.2,
    *,
    per_user: bool = False,
) -> Split:
    """Temporal hold-out: the most recent fraction of interactions becomes the test set.

    Parameters
    ----------
    data:
        Interactions with ``user``, ``item`` and ``timestamp`` columns.
    test_size:
        Fraction of interactions to hold out, rounded half up.
    per_user:
        If false, use one global cut-off time (train on the past, test on the
        future). If true, hold out the latest ``round(test_size * n_u)``
        interactions of each user, which leaks future information across
        users.

    Notes
    -----
    Rows with equal timestamps keep their input order, so ties at the cut-off
    may end up on both sides.
    """
    _check_fraction(test_size)
    data = _check(data, need_time=True)
    timestamps = data[TIMESTAMP].to_numpy()
    row = np.arange(len(data))
    if per_user:
        sizes = _user_sizes(data)
        position = _position_within_user(data, timestamps, row)
        is_test = position >= sizes - _round_half_up(sizes * test_size)
    else:
        n_test = int(_round_half_up(len(data) * test_size))
        is_test = np.zeros(len(data), dtype=bool)
        if n_test:
            is_test[np.lexsort((row, timestamps))[-n_test:]] = True
    info = {"method": "temporal", "test_size": test_size, "per_user": per_user}
    return _make(data, is_test, info)


def kfold(
    data: pd.DataFrame,
    k: int = 5,
    *,
    per_user: bool = False,
    seed: int = 0,
) -> Iterator[Split]:
    """K-fold cross-validation over interactions.

    Parameters
    ----------
    data:
        Interactions with ``user`` and ``item`` columns.
    k:
        Number of folds.
    per_user:
        If true, spread every user's interactions over the folds, so each user
        with at least ``k`` interactions appears in every test fold.
    seed:
        Random seed.

    Yields
    ------
    Split
        One split per fold.
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    data = _check(data)
    rng = np.random.default_rng(seed)
    if per_user:
        fold = _position_within_user(data, rng.random(len(data))) % k
    else:
        fold = np.empty(len(data), dtype=np.int64)
        fold[rng.permutation(len(data))] = np.arange(len(data)) % k
    for f in range(k):
        info = {"method": "kfold", "k": k, "fold": f, "per_user": per_user, "seed": seed}
        yield _make(data, fold == f, info)


def leave_one_out(
    data: pd.DataFrame,
    *,
    by: str = "random",
    min_interactions: int = 2,
    seed: int = 0,
) -> Split:
    """Hold out one interaction per user.

    Parameters
    ----------
    data:
        Interactions with ``user`` and ``item`` columns (and ``timestamp`` for
        ``by="last"``).
    by:
        ``"last"`` holds out the most recent interaction, ``"random"`` a random
        one.
    min_interactions:
        Users with fewer interactions stay entirely in the training set.
    seed:
        Random seed (only used with ``by="random"``).
    """
    if by not in ("random", "last"):
        raise ValueError("by must be 'random' or 'last'")
    data = _check(data, need_time=(by == "last"))
    key: np.ndarray
    if by == "last":
        # newest first; among equal timestamps the later row wins
        key = -(data[TIMESTAMP].rank(method="first").to_numpy())
    else:
        key = np.random.default_rng(seed).random(len(data))
    is_test = (_position_within_user(data, key) == 0) & (_user_sizes(data) >= min_interactions)
    info: dict[str, Any] = {
        "method": "leave_one_out",
        "by": by,
        "min_interactions": min_interactions,
    }
    if by == "random":
        info["seed"] = seed
    return _make(data, is_test, info)
