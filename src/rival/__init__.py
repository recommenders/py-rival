"""RiVal: transparent, reproducible, framework-agnostic evaluation of recommender systems.

The library does not train models. It takes recommendations produced by any
library, applies one explicit evaluation protocol to all of them, and reports
the numbers together with every choice that produced them.

Typical use::

    import rival

    split = rival.split.random_split(ratings, test_size=0.2, per_user=True, seed=1)
    ev = rival.Evaluator(split, metrics=["ndcg@10", "recall@10"],
                         strategy="allitems", relevance_threshold=4)
    a = ev.evaluate(recs_a, "A")
    b = ev.evaluate(recs_b, "B")
    print(rival.protocol_card([a, b]))
    rival.stats.compare([a, b], "ndcg@10")
"""

from . import candidates, conformance, datasets, io, metrics, protocol, split, stats
from ._version import __version__
from .candidates import AllItems, NoFilter, RelPlusN, TestItems, TrainItems, UserTest
from .evaluate import Evaluator, Result
from .metrics import (
    MAE,
    MAP,
    MRR,
    NDCG,
    RMSE,
    HitRate,
    PopularityStratifiedRecall,
    Precision,
    Recall,
)
from .report import protocol_card, summary_table

__all__ = [
    "MAE",
    "MAP",
    "MRR",
    "NDCG",
    "RMSE",
    "AllItems",
    "Evaluator",
    "HitRate",
    "NoFilter",
    "PopularityStratifiedRecall",
    "Precision",
    "Recall",
    "RelPlusN",
    "Result",
    "TestItems",
    "TrainItems",
    "UserTest",
    "__version__",
    "candidates",
    "conformance",
    "datasets",
    "io",
    "metrics",
    "protocol",
    "protocol_card",
    "split",
    "stats",
    "summary_table",
]
