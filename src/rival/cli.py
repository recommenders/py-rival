r"""Command-line interface for evaluating recommendation files written by any system.

Examples
--------
Evaluate two systems and write a protocol card::

    rival evaluate --train train.tsv --test test.tsv \\
        --recs bpr.tsv --recs knn.run --threshold 4 \\
        -m ndcg@10 -m recall@20 --card card.md

Keep per-query values for further analysis::

    rival evaluate ... --per-query per_query.csv --compare ndcg@10
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .evaluate import Evaluator
from .io import read_simple, read_trec_run
from .protocol import MISSING, NO_RELEVANT, TIE_BREAKS
from .report import protocol_card, summary_table
from .stats import compare


def _read_recs(path: str) -> pd.DataFrame:
    """Read a simple TSV or a TREC run file, detected from the first line."""
    with open(path, encoding="utf-8") as fh:
        first = fh.readline().split()
    if len(first) >= 5 and first[1] == "Q0":
        return read_trec_run(path)
    return read_simple(path, value="score")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rival", description="Transparent, reproducible recommender evaluation."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    ev = sub.add_parser("evaluate", help="evaluate one or more recommendation files")
    ev.add_argument("--train", required=True, help="user<TAB>item[<TAB>rating[<TAB>timestamp]]")
    ev.add_argument("--test", required=True, help="same format as --train")
    ev.add_argument(
        "--recs", action="append", required=True, help="simple TSV or TREC run; repeatable"
    )
    ev.add_argument("--name", action="append", help="system name per --recs (default: file stem)")
    ev.add_argument(
        "-m",
        "--metric",
        action="append",
        required=True,
        help="metric spec, e.g. ndcg@10 or 'map@10(normalization=min_k_relevant)'; repeatable",
    )
    ev.add_argument(
        "--strategy",
        default="allitems",
        help="trainitems | testitems | allitems | usertest | nofilter | relplusn:n=100,seed=0",
    )
    ev.add_argument("--threshold", type=float, help="relevance threshold on test ratings")
    ev.add_argument("--tie-break", choices=TIE_BREAKS)
    ev.add_argument("--missing", choices=MISSING)
    ev.add_argument("--no-relevant", choices=NO_RELEVANT)
    ev.add_argument("--card", help="write a markdown protocol card to this file")
    ev.add_argument("--per-query", help="write per-query values (CSV) to this file")
    ev.add_argument("--compare", metavar="METRIC", help="run pairwise significance tests")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface and return the exit code."""
    parser = _parser()
    args = parser.parse_args(argv)
    names = args.name or [Path(p).stem for p in args.recs]
    if len(names) != len(args.recs):
        parser.error("give one --name per --recs")

    evaluator = Evaluator(
        read_simple(args.train, value="rating"),
        read_simple(args.test, value="rating"),
        metrics=args.metric,
        strategy=args.strategy,
        relevance_threshold=args.threshold,
        tie_break=args.tie_break,
        missing=args.missing,
        no_relevant=args.no_relevant,
    )
    results = [evaluator.evaluate(_read_recs(p), n) for p, n in zip(args.recs, names, strict=True)]

    print(summary_table(results).to_string(float_format=lambda v: f"{v:.4f}"))
    for r in results:
        for warning in r.diagnostics["warnings"]:
            print(f"[{r.name}] {warning}", file=sys.stderr)
    if args.card:
        Path(args.card).write_text(protocol_card(results), encoding="utf-8")
    if args.per_query:
        pd.concat([r.per_query.assign(system=r.name) for r in results]).to_csv(args.per_query)
    if args.compare:
        table = compare(results, args.compare)
        print()
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
