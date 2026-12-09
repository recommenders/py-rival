# Design

## Goal

Offline evaluation results depend on choices beyond the metric name: which items are ranked, what counts as relevant, how ties are broken, which users are counted, and which variant of a metric is computed. Frameworks make these choices internally and differently. RiVal trains nothing; it applies one explicit protocol to recommendations from any source and reports that protocol with the results.

## Concepts

- **One evaluator, one protocol.** All choices are `Evaluator` arguments. The candidate strategy is bound once, so every system sees the same candidates, including the same `RelPlusN` samples.
- **Named variants.** Any parameter that changes a metric's value appears in its label, e.g. `map@10(normalization=min_k_relevant)`.
- **Queries.** Metrics are computed per query: a user, or a (user, target item) pair for `RelPlusN`.
- **Fingerprints.** Results carry a hash of the protocol; `compare()` and `protocol_card()` refuse to mix protocols. Train and test data are fingerprinted too.
- **Fail loudly.** Graded ratings without a relevance threshold, duplicated recommendations, and ids that never match the test data (e.g. `"42"` vs `42`) raise errors.
- **Diagnostics.** Each result counts queries without recommendations or relevant items, recommendations dropped by the candidate filter, relevant items that can never be ranked, and tied scores. The protocol card lists them as warnings.

## Defaults

| Choice | Default | Reason |
|---|---|---|
| Candidate items | all items except the user's training items | Sampled metrics (`RelPlusN`) can reverse system orderings (Krichene & Rendle, KDD 2020); `UserTest` reveals the test set through the candidates. Both trigger a warning. |
| Queries without recommendations | scored 0 | Skipping them rewards systems that fail on hard users. |
| Queries without relevant items | excluded | Ranking metrics are undefined for them. |
| Ties | seeded hash of (query, item) | Item ids or input order can favour a system. |
| Duplicated recommendations | error | Silent merging changes rankings. |
| Repeated test interactions | maximum relevance | Counting repeats as higher relevance is a modelling choice; `sum` is available. |
| Relevance threshold | required for graded data | Whether 3 stars is relevant is a decision, not a default. |
| NDCG gain | binary | Most current data is implicit feedback. |
| Precision on short lists | divide by k | Returning fewer items should not help. |
| Significance | paired t-test, Holm correction, effect sizes, CIs | Report differences with intervals, not p-values alone (Sakai, 2014). |
| Temporal split | one global cut-off | Per-user cut-offs leak future data (Ji et al., TOIS 2023). |

## Limitations

- `RelPlusN` materialises every (query, candidate) row, which gets large with many relevant items per user.
- Evaluation is in memory.
- Significance tests treat queries as independent, including `RelPlusN` queries from the same user.

## Roadmap

Beyond-accuracy metrics (coverage, novelty, diversity, exposure), tie-aware metrics, sequential protocols, sampled-metric corrections, and adapters for popular libraries.
