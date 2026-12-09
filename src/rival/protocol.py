"""Protocol settings: defaults, allowed values and plain-language descriptions.

Every evaluation choice that can change a reported number is a named setting
of :class:`~rival.Evaluator`. The defaults follow current recommendations for
offline evaluation of top-N recommendation:

* queries without recommendations score 0, so a system cannot improve its
  average by failing on hard users;
* queries without relevant test items are excluded, because ranking metrics
  are undefined for them;
* score ties are broken pseudo-randomly but reproducibly, so neither the
  input order nor item ids can favour a system;
* duplicated recommendations are an error rather than being merged silently.

Whatever the values, the protocol card reports them.
"""

from __future__ import annotations

from typing import Any

DEFAULTS: dict[str, Any] = {
    "tie_break": "random",
    "seed": 0,
    "missing": "zero",
    "no_relevant": "exclude",
    "average": "query",
    "duplicates": "error",
    "test_duplicates": "max",
}

TIE_BREAKS = ("random", "item_asc", "item_desc", "pessimistic", "optimistic", "input")
MISSING = ("zero", "skip")
NO_RELEVANT = ("exclude", "keep")
AVERAGES = ("query", "user")
DUPLICATES = ("error", "first", "max", "sum")
TEST_DUPLICATES = ("max", "sum", "first")

_ALLOWED: dict[str, tuple[str, ...]] = {
    "tie_break": TIE_BREAKS,
    "missing": MISSING,
    "no_relevant": NO_RELEVANT,
    "average": AVERAGES,
    "duplicates": DUPLICATES,
    "test_duplicates": TEST_DUPLICATES,
}

DESCRIPTIONS: dict[str, dict[str, str]] = {
    "tie_break": {
        "random": "pseudo-random but reproducible (hash of query, item and seed)",
        "item_asc": "ascending item id",
        "item_desc": "descending item id",
        "pessimistic": "relevant items ranked after non-relevant ones with the same score",
        "optimistic": "relevant items ranked before non-relevant ones with the same score",
        "input": "order of the input rows",
    },
    "missing": {
        "zero": "queries with no recommendations are scored 0",
        "skip": "queries with no recommendations are left out of the average",
    },
    "no_relevant": {
        "exclude": "queries with no relevant test item are left out",
        "keep": (
            "queries with no relevant test item are kept "
            "(metrics that are undefined for them are skipped)"
        ),
    },
    "average": {
        "query": "mean over queries",
        "user": "mean over users of the per-user mean over their queries",
    },
}


def resolve(**settings: Any) -> dict[str, Any]:
    """Merge explicit settings over :data:`DEFAULTS` and validate them.

    Parameters
    ----------
    **settings:
        Settings to apply; ``None`` means "use the default".

    Returns
    -------
    dict
        The effective settings.
    """
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown protocol setting(s): {sorted(unknown)}")
    out = dict(DEFAULTS)
    out.update({k: v for k, v in settings.items() if v is not None})
    for key, allowed in _ALLOWED.items():
        if out[key] not in allowed:
            raise ValueError(f"{key} must be one of {allowed}, got {out[key]!r}")
    return out
