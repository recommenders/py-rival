"""Protocol cards: a human-readable record of every evaluation choice.

A protocol card is meant to be pasted into a paper's appendix or a repository
README. It lists the data, the split, the candidate strategy, the relevance
definition, how ties, missing users and users without relevant items were
handled, the exact definition of every metric, and diagnostics that show how
much those choices could have mattered.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import pandas as pd

from ._version import __version__
from .protocol import DESCRIPTIONS

if TYPE_CHECKING:
    from .evaluate import Result


def _fmt(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "–"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _data_section(protocol: dict, data: dict) -> list[str]:
    lines = ["## Data", ""]
    lines.append(
        f"- Train: {data['train_interactions']:,} interactions; "
        f"test: {data['test_interactions']:,} interactions; "
        f"{data['users']:,} users, {data['items']:,} items"
    )
    lines.append(
        f"- Data fingerprints: train `{data['train_fingerprint']}`, "
        f"test `{data['test_fingerprint']}`"
    )
    if "split" in protocol:
        split = dict(protocol["split"])
        method = split.pop("method", "custom")
        params = ", ".join(f"{k}={v}" for k, v in split.items())
        lines.append(f"- Split: {method} ({params})")
    else:
        lines.append("- Split: not recorded (pass `split=` to the Evaluator to document it)")
    return lines


def _candidate_section(protocol: dict, diagnostics: dict) -> list[str]:
    c = protocol["candidates"]
    params = ", ".join(f"{k}={v}" for k, v in c["params"].items())
    lines = ["## Candidate items", ""]
    lines.append(
        f"- Strategy: **{c['strategy']}**{f' ({params})' if params else ''}: {c['description']}"
    )
    cd = diagnostics.get("candidates")
    if cd:
        if cd.get("mean_candidates_per_query") is not None:
            lines.append(f"- Mean candidates per query: {cd['mean_candidates_per_query']:,.1f}")
        lines.append(
            "- Relevant test items that cannot be ranked under this strategy: "
            f"{cd['relevant_items_not_candidates']:,} of {cd['relevant_items']:,}"
        )
    return lines


def _ranking_section(protocol: dict) -> list[str]:
    ties = DESCRIPTIONS["tie_break"][protocol["tie_break"]]
    if protocol["tie_break"] == "random":
        ties += f", seed {protocol['seed']}"
    return [
        "## Relevance and ranking",
        "",
        f"- Relevant: test interactions with relevance ≥ {protocol['relevance_threshold']:g}",
        f"- Repeated test interactions: {protocol['test_duplicates']}",
        f"- Ties: {ties}",
        f"- Duplicated recommendations: {protocol['duplicates']}",
    ]


def _query_section(protocol: dict, diagnostics: dict) -> list[str]:
    lines = [
        "## Queries",
        "",
        f"- No recommendations: {DESCRIPTIONS['missing'][protocol['missing']]}",
        f"- No relevant items: {DESCRIPTIONS['no_relevant'][protocol['no_relevant']]}",
        f"- Averaging: {DESCRIPTIONS['average'][protocol['average']]}",
    ]
    q = diagnostics.get("queries")
    if q:
        lines.append(f"- Test queries: {q['in_test']:,}; evaluated: {q['evaluated']:,}")
    return lines


def protocol_card(results: Sequence[Result], title: str | None = None) -> str:
    """Return a markdown card for one or more results computed under the same protocol.

    Parameters
    ----------
    results:
        Results that share a protocol fingerprint.
    title:
        Card title.
    """
    results = list(results)
    if not results:
        raise ValueError("no results")
    fingerprints = {r.fingerprint for r in results}
    if len(fingerprints) > 1:
        raise ValueError(
            "results were computed under different protocols; make one card per protocol "
            f"(fingerprints: {sorted(fingerprints)})"
        )
    first = results[0]
    protocol, diagnostics = first.protocol, first.diagnostics

    lines = [
        f"# {title or 'Evaluation protocol card'}",
        "",
        f"Protocol fingerprint `{first.fingerprint}` · RiVal {__version__}",
        "",
    ]
    lines += _data_section(protocol, diagnostics["data"]) + [""]
    lines += _candidate_section(protocol, diagnostics) + [""]
    lines += _ranking_section(protocol) + [""]
    lines += _query_section(protocol, diagnostics) + [""]

    lines += ["## Metrics", "", "| Metric | Definition |", "|---|---|"]
    lines += [f"| `{label}` | {definition} |" for label, definition in protocol["metrics"].items()]

    labels = list(first.summary.index)
    lines += ["", "## Results", ""]
    lines.append("| System | " + " | ".join(f"`{label}`" for label in labels) + " |")
    lines.append("|---|" + "---|" * len(labels))
    for r in results:
        lines.append(f"| {r.name} | " + " | ".join(_fmt(r.summary[lb]) for lb in labels) + " |")

    notes = [
        f"- {r.name}: {w}" if len(results) > 1 else f"- {w}"
        for r in results
        for w in r.diagnostics.get("warnings", [])
    ]
    if notes:
        lines += ["", "## Diagnostics", "", *notes]
    lines.append("")
    return "\n".join(lines)


def summary_table(results: Sequence[Result]) -> pd.DataFrame:
    """Return a systems × metrics table of summary values."""
    return pd.DataFrame({r.name: r.summary for r in results}).T
