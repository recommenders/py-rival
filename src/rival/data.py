"""Column conventions and input validation.

The library works on plain pandas DataFrames so that it can sit on top of any
recommendation library. Internally every frame uses the canonical column names
below; :func:`normalize` maps user-supplied names onto them.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .protocol import DUPLICATES

USER = "user"
ITEM = "item"
RATING = "rating"
SCORE = "score"
RANK = "rank"
TIMESTAMP = "timestamp"
QUERY = "query"
REL = "rel"


def normalize(
    df: pd.DataFrame,
    *,
    kind: str,
    columns: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` that uses the canonical column names.

    Parameters
    ----------
    df:
        Input frame.
    kind:
        ``"interactions"`` (user, item, optional rating and timestamp) or
        ``"recommendations"`` (user, item, and score or rank).
    columns:
        Optional mapping from canonical name to the name used in ``df``,
        e.g. ``{"user": "userId", "item": "movieId"}``.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected a pandas DataFrame, got {type(df).__name__}")
    if kind not in ("interactions", "recommendations"):
        raise ValueError(f"unknown kind {kind!r}")
    rename = {src: dst for dst, src in (columns or {}).items() if src in df.columns and src != dst}
    out = df.rename(columns=rename).copy()
    for col in (USER, ITEM):
        if col not in out.columns:
            raise ValueError(
                f"{kind} frame has no '{col}' column (columns: {list(df.columns)}); "
                f"pass columns={{'{col}': '<your column>'}}"
            )
    if kind == "recommendations":
        if SCORE not in out.columns:
            if RANK not in out.columns:
                raise ValueError("recommendations need a 'score' or a 'rank' column")
            # rank 1 is the best item: turn ranks into descending scores
            out[SCORE] = -out[RANK].astype(float)
        out[SCORE] = out[SCORE].astype(float)
    elif RATING in out.columns:
        out[RATING] = out[RATING].astype(float)
    return out.reset_index(drop=True)


def resolve_duplicates(recs: pd.DataFrame, policy: str) -> tuple[pd.DataFrame, int]:
    """Handle repeated (user, item) pairs in a recommendation frame.

    Parameters
    ----------
    recs:
        Normalised recommendations.
    policy:
        ``"error"`` raises, ``"first"`` keeps the first row, ``"max"`` keeps
        the highest score and ``"sum"`` adds the scores up.

    Returns
    -------
    tuple
        The cleaned frame and the number of duplicated rows found.
    """
    if policy not in DUPLICATES:
        raise ValueError(f"duplicates must be one of {DUPLICATES}, got {policy!r}")
    n_dup = int(recs.duplicated([USER, ITEM]).sum())
    if n_dup == 0:
        return recs, 0
    if policy == "error":
        dup_mask = recs.duplicated([USER, ITEM], keep=False)
        example = recs.loc[dup_mask, [USER, ITEM]].head(3).to_dict("records")
        raise ValueError(
            f"{n_dup} duplicated (user, item) recommendations, e.g. {example}; "
            "pass duplicates='first', 'max' or 'sum' to resolve them explicitly"
        )
    if policy == "first":
        return recs.drop_duplicates([USER, ITEM], keep="first").reset_index(drop=True), n_dup
    out = recs.groupby([USER, ITEM], as_index=False, sort=False).agg({SCORE: policy})
    return out, n_dup


def check_id_overlap(recs: pd.DataFrame, test: pd.DataFrame) -> None:
    """Fail loudly when recommendations and test data cannot refer to the same ids.

    No shared users almost always means mismatched dtypes (``"42"`` vs ``42``),
    which would otherwise silently produce all-zero metrics.
    """
    if recs.empty or test.empty:
        return
    if not np.isin(recs[USER].unique(), test[USER].unique()).any():
        raise ValueError(
            "no user in the recommendations appears in the test data; check that "
            f"the id types match (recs: {recs[USER].dtype}, test: {test[USER].dtype})"
        )
    shares_items = np.isin(recs[ITEM].unique(), test[ITEM].unique()).any()
    if not shares_items and recs[ITEM].dtype != test[ITEM].dtype:
        raise ValueError(
            "no recommended item appears in the test data and the item id types differ "
            f"(recs: {recs[ITEM].dtype}, test: {test[ITEM].dtype})"
        )
