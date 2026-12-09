"""Same recommendations, different protocols, different conclusions.

Re-runs the core experiment behind RiVal on top of any recommendations: how
much do candidate strategies, metric variants and the handling of missing
users move the numbers, and do they change which system wins?

Usage::

    python examples/protocol_sensitivity.py [path/to/movielens]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from baselines import item_knn, most_popular, random_recs

import rival

pd.set_option("display.width", 160)


def fmt(v):
    return f"{v:.4f}"


ratings = (
    rival.datasets.load_movielens(sys.argv[1])
    if len(sys.argv) > 1
    else rival.datasets.synthetic(n_users=500, n_items=800, seed=42)
)
split = rival.split.random_split(ratings, test_size=0.2, per_user=True, seed=42)
n = split.train.item.nunique()  # score every item so every strategy has full candidate lists
systems = {
    "MostPopular": most_popular(split.train, n=n),
    "ItemKNN": item_knn(split.train, n=n),
    "Random": random_recs(split.train, n=n),
}

print("1. Candidate strategies (ndcg@10)\n")
t = rival.conformance.protocol_sensitivity(
    split.train,
    split.test,
    systems,
    "ndcg@10",
    strategies=["trainitems", "testitems", "allitems", "usertest", "relplusn:n=100"],
    relevance_threshold=4,
)
print(t.to_string(float_format=fmt))
print("\nSystem ordering per strategy:")
print(t.attrs["orderings"].to_string())

print("\n2. Twelve NDCG@10 definitions on the same lists (AllItems)\n")
v = rival.conformance.variant_sensitivity(
    split.train, split.test, systems, "ndcg", 10, relevance_threshold=4
)
print(v.T.to_string(float_format=fmt))

print("\n3. Who is counted (AllItems, ndcg@10)\n")
truncated = {k: r.groupby("user").head(10) for k, r in systems.items()}
# drop a third of users from one system, as a crashed batch job would
users = split.test.user.unique()
truncated["ItemKNN"] = truncated["ItemKNN"][~truncated["ItemKNN"].user.isin(users[::3])]
rows = {}
for missing in ("zero", "skip"):
    ev = rival.Evaluator(split, metrics=["ndcg@10"], relevance_threshold=4, missing=missing)
    rows[f"missing={missing}"] = {
        k: ev.evaluate(r, k).summary.iloc[0] for k, r in truncated.items()
    }
print(pd.DataFrame(rows).to_string(float_format=fmt))
print("\nWith missing='skip', a system that fails on hard users looks better than it is.")
