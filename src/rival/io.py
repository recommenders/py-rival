"""Reading and writing plain-text interaction and ranking files.

Supported formats:

* simple: ``user<TAB>item<TAB>value[<TAB>timestamp]``
* TREC run: ``query Q0 item rank score tag``
* TREC qrels: ``query iteration item relevance``

These let the library sit between any recommender (in any language) and
trec_eval-style tools.
"""

from __future__ import annotations

import os
from typing import TypeAlias

import pandas as pd

from .data import ITEM, RANK, RATING, SCORE, TIMESTAMP, USER

PathLike: TypeAlias = "str | os.PathLike[str]"


def read_simple(
    path: PathLike, value: str = SCORE, sep: str = "\t", header: bool = False
) -> pd.DataFrame:
    """Read ``user, item, value[, timestamp]`` rows.

    Parameters
    ----------
    path:
        File to read.
    value:
        Name to give the third column, e.g. ``"score"`` or ``"rating"``.
    sep:
        Field separator.
    header:
        Whether the file has a header row (which is then ignored).
    """
    df = pd.read_csv(path, sep=sep, header=0 if header else None)
    names = [USER, ITEM, value, TIMESTAMP][: df.shape[1]]
    names += [f"col{i}" for i in range(len(names), df.shape[1])]
    df.columns = names
    return df


def write_simple(df: pd.DataFrame, path: PathLike, value: str = SCORE, sep: str = "\t") -> None:
    """Write ``user, item, value`` rows without a header."""
    df[[USER, ITEM, value]].to_csv(path, sep=sep, header=False, index=False)


def read_trec_run(path: PathLike) -> pd.DataFrame:
    """Read a TREC run file into ``user``, ``item``, ``rank`` and ``score`` columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] < 5:
        raise ValueError("a TREC run needs at least 5 columns: query Q0 item rank score [tag]")
    return pd.DataFrame(
        {USER: df[0], ITEM: df[2], RANK: df[3].astype(int), SCORE: df[4].astype(float)}
    )


def write_trec_run(recs: pd.DataFrame, path: PathLike, tag: str = "rival") -> None:
    """Write recommendations as a TREC run, ranked by descending score per user."""
    ranked = recs.sort_values([USER, SCORE], ascending=[True, False]).copy()
    ranked[RANK] = ranked.groupby(USER).cumcount() + 1
    with open(path, "w", encoding="utf-8") as fh:
        for user, item, rank, score in zip(
            ranked[USER], ranked[ITEM], ranked[RANK], ranked[SCORE], strict=True
        ):
            fh.write(f"{user}\tQ0\t{item}\t{rank}\t{score}\t{tag}\n")


def read_trec_qrels(path: PathLike) -> pd.DataFrame:
    """Read TREC qrels into ``user``, ``item`` and ``rating`` columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] < 4:
        raise ValueError("TREC qrels need 4 columns: query iteration item relevance")
    return pd.DataFrame({USER: df[0], ITEM: df[2], RATING: df[3].astype(float)})


def write_trec_qrels(test: pd.DataFrame, path: PathLike) -> None:
    """Write test interactions as TREC qrels (relevance 1 if there is no rating column)."""
    rel = test[RATING] if RATING in test.columns else pd.Series(1, index=test.index)
    with open(path, "w", encoding="utf-8") as fh:
        for user, item, value in zip(test[USER], test[ITEM], rel, strict=True):
            fh.write(f"{user}\t0\t{item}\t{value:g}\n")
