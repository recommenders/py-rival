# RiVal

Transparent, reproducible evaluation of recommender systems in Python.

RiVal does not train models. It evaluates recommendations from any source (LensKit, RecBole, Elliot, RecPack, your own code, or a file written by a system in another language) under one explicit protocol, and reports every choice that produced the numbers: candidate items, relevance threshold, tie-breaking, which users are counted, and metric variants.

It continues the ideas of [RiVal for Java](https://github.com/recommenders/rival) as a new, independent implementation.

> Alpha: the API may change.

## Installation

Requires Python 3.10+. Not yet on a package index; install from source:

```bash
git clone <repository-url> py-rival && cd py-rival
pip install -e .
```

## Usage

```python
import rival

ratings = rival.datasets.load_movielens("~/data/ml-1m")
split = rival.split.random_split(ratings, test_size=0.2, per_user=True, seed=1)

ev = rival.Evaluator(split, metrics=["ndcg@10", "recall@10"], relevance_threshold=4)
a = ev.evaluate(recs_a, "BPR")  # DataFrames with user, item, score (or rank)
b = ev.evaluate(recs_b, "ItemKNN")

print(rival.protocol_card([a, b]))  # every setting, metric definition and warning
rival.stats.compare([a, b], "ndcg@10")
```

Metric variants are part of the metric name, e.g. `ndcg@10(gain=exp)` or `map@10(normalization=min_k_relevant)`. To score a fixed candidate set, such as the sampled items of `RelPlusN`, get it with `ev.candidates()`.

From the command line:

```bash
rival evaluate --train train.tsv --test test.tsv --recs a.tsv --recs b.run \
  --threshold 4 -m ndcg@10 -m recall@20 --card card.md
```

`examples/` contains a quick start and a script showing how candidate strategies and metric variants change results on the same recommendations.

## Protocol settings

| Setting | Default | Options |
|---|---|---|
| `strategy` | `allitems` | `allitems`, `trainitems`, `testitems`, `usertest`, `relplusn:n=100`, `nofilter` |
| `missing` (no recommendations) | `zero` | `zero`, `skip` |
| `no_relevant` (no relevant test items) | `exclude` | `exclude`, `keep` |
| `tie_break` | `random` (seeded) | `random`, `item_asc`, `item_desc`, `pessimistic`, `optimistic`, `input` |
| `duplicates` | `error` | `error`, `first`, `max`, `sum` |
| `average` | `query` | `query`, `user` |

See [DESIGN.md](DESIGN.md) for the reasoning behind each default.

## License

MIT; see [LICENSE](LICENSE).
