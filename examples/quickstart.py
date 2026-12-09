"""Evaluate three systems under one explicit protocol and print a protocol card.

Usage::

    python examples/quickstart.py                 # synthetic data
    python examples/quickstart.py ~/data/ml-100k  # a local MovieLens copy
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from baselines import item_knn, most_popular, random_recs

import rival

if len(sys.argv) > 1:
    ratings = rival.datasets.load_movielens(sys.argv[1])
else:
    ratings = rival.datasets.synthetic(n_users=500, n_items=800, seed=42)

# 1. split (seeded and recorded)
split = rival.split.random_split(ratings, test_size=0.2, per_user=True, seed=42)

# 2. recommendations from any library: here, three toy baselines
systems = {
    "MostPopular": most_popular(split.train),
    "ItemKNN": item_knn(split.train),
    "Random": random_recs(split.train),
}

# 3. one evaluator = one protocol, shared by every system
evaluator = rival.Evaluator(
    split,
    metrics=["ndcg@10", "recall@10", "precision@10", "map@10", "mrr@10", "psrecall@10"],
    strategy="allitems",
    relevance_threshold=4,
)
results = [evaluator.evaluate(recs, name) for name, recs in systems.items()]

print(rival.protocol_card(results, title="Quickstart"))
print("Pairwise comparison on ndcg@10 (paired t-test, Holm correction):\n")
table = rival.stats.compare(results, "ndcg@10")
print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
