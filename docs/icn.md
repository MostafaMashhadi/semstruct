# Integrated candidate networks

Each Coffman topic is scored by the DistilBERT fold that held it out. A keyword on a primary network receives one relevance probability: a relation or attribute uses its schema text, and a value keyword uses the highest probability among the cells of its stored attribute. The network score is the mean of those probabilities. A relation may occur in two nodes of one network when two keyword groups on it lie in different rows. A joined row is relevant when its set of search ids equals one Coffman answer. The search stops after k distinct answers. Every run is saved in `outputs/<dataset>/icn/<order>-k<k>[-tag]/`: `results.json`, `metrics.json`, `matches.json`, `networks.json`, `trace.json`, `timing.json`, and `run_config.json`.

## Answer retrieval at k = 10

Brackets give the 95% bootstrap interval over the topics (10,000 resamples). Top-1 counts topics whose first answer is relevant, out of 50. Recall is the share of a topic's judged answers that is returned, averaged over topics. CNs is the share of scored networks that were evaluated before the search stopped.

| Database | Order | Top-1 | MRR | Recall | CNs |
| --- | --- | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 34 [27, 40] | 0.750 [0.641, 0.853] | 0.788 [0.688, 0.879] | 20.0% |
| Mondial | Size | 30 [23, 37] | 0.673 [0.557, 0.785] | 0.761 [0.652, 0.861] | 76.9% |
| Wikipedia | Semantic | 30 [23, 37] | 0.661 [0.537, 0.778] | 0.696 [0.573, 0.813] | 29.8% |
| Wikipedia | Size | 22 [15, 29] | 0.528 [0.409, 0.648] | 0.668 [0.546, 0.785] | 12.2% |

## Semantic order against size order at k = 10

Paired bootstrap intervals of the difference (semantic minus size).

| Database | Metric | Difference | 95% interval | Better in | Worse in |
| --- | --- | ---: | --- | ---: | ---: |
| Mondial | top1 | +4 | -3 to +11 | 8 | 4 |
| Mondial | mrr | +0.077 | -0.038 to +0.191 | 10 | 6 |
| Mondial | recall | +0.027 | -0.065 to +0.118 | 6 | 3 |
| Wikipedia | top1 | +8 | +2 to +14 | 9 | 1 |
| Wikipedia | mrr | +0.133 | +0.033 to +0.239 | 13 | 5 |
| Wikipedia | recall | +0.028 | -0.057 to +0.125 | 5 | 8 |

## Answer retrieval at k = 1000

Reaching k counts the topics that have 1,000 answers.

| Database | Order | Top-1 | MRR | CNs | Reaching k |
| --- | --- | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 34 | 0.753 | 97.0% | 1 |
| Mondial | Size | 31 | 0.698 | 96.3% | 1 |
| Wikipedia | Semantic | 30 | 0.667 | 93.4% | 9 |
| Wikipedia | Size | 22 | 0.531 | 89.8% | 9 |

## Time per query at k = 10

Mean ± standard deviation over three runs. Index is the value-index scan, built once per fold in memory and divided by the number of topics in that fold. It is not persisted and is paid by both orders. Model is the forward pass and sigmoid of DistilBERT. Other is the remaining work of scoring and of collecting answers: element texts, tokenizing, padding, device copies, bookkeeping, deduplication, and ranking. SQL is the tuple-set fetches and the join extensions, including the row-id intersection for value keywords. The four parts add up to the total.

| Database | Order | Index | Model | Other | SQL | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 2.3 ms | 34.2 ± 3.0 ms | 3.7 ms | 10.5 ± 0.2 ms | 50.6 ± 2.8 ms |
| Mondial | Size | 2.2 ± 0.1 ms | 0.0 ms | 1.9 ms | 30.5 ± 0.1 ms | 34.6 ± 0.2 ms |
| Wikipedia | Semantic | 2.18 ± 0.01 s | 5.80 ± 0.03 s | 254.6 ± 1.1 ms | 538.9 ± 1.0 ms | 8.76 ± 0.03 s |
| Wikipedia | Size | 2.14 s | 0.0 ms | 0.6 ms | 103.4 ± 0.3 ms | 2.25 s |

## Keyword-element matching

Five-fold cross-validation over the 50 topics. Scoring is the mean time to score the index hits of one held-out topic.

| Database | System | Precision | Recall | F1 | Scoring per topic |
| --- | --- | ---: | ---: | ---: | ---: |
| Mondial | Pre-trained | 0.257 | 0.667 | 0.371 | 92.6 ms |
| Mondial | Fine-tuned | 0.591 | 0.849 | 0.697 | 71.4 ms |
| Wikipedia | Pre-trained | 0.015 | 0.425 | 0.030 | 6.76 s |
| Wikipedia | Fine-tuned | 0.170 | 0.409 | 0.241 | 6.17 s |

## Early termination

Ranking metrics come from the first run of each order. Top-1, MRR, and the evaluated networks were the same in every repeated run. Rows per network counts every scored network of the 50 topics; the count does not depend on the order. Per topic gives the mean over the 50 topics. A network is productive when it adds at least one new answer. Empty before the last answer is the mean number of networks without rows that were evaluated in the topics that reached k.

| Database | Networks | Empty | 1 to 9 rows | 10 to 99 rows | 100 or more rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | 3,823 | 91.5% | 6.0% | 2.2% | 0.3% |
| Wikipedia | 4,635 | 65.4% | 26.9% | 6.3% | 1.4% |

| Database | Order | Evaluated per topic | Without rows per topic | Productive per topic | Topics reaching k | Empty before the last answer |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 15.3 | 13.1 | 2.1 | 28 | 2.8 |
| Mondial | Size | 58.8 | 55.9 | 2.6 | 28 | 79.2 |
| Wikipedia | Semantic | 27.7 | 19.1 | 4.5 | 43 | 14.1 |
| Wikipedia | Size | 11.3 | 8.1 | 2.3 | 43 | 1.4 |

Rows per network by the number of nodes. A network with one node is one keyword tuple set, so it is never empty.

| Database | Nodes | Networks | Empty | 10 rows or more |
| --- | ---: | ---: | ---: | ---: |
| Mondial | 1 | 58 | 0.0% | 5.2% |
| Mondial | 2 | 191 | 83.8% | 2.6% |
| Mondial | 3 | 648 | 92.1% | 2.3% |
| Mondial | 4 | 947 | 92.6% | 2.2% |
| Mondial | 5 | 1,979 | 94.1% | 2.6% |
| Wikipedia | 1 | 108 | 0.0% | 43.5% |
| Wikipedia | 2 | 187 | 58.8% | 1.6% |
| Wikipedia | 3 | 679 | 61.4% | 5.4% |
| Wikipedia | 4 | 1,327 | 64.5% | 5.5% |
| Wikipedia | 5 | 2,334 | 70.5% | 8.6% |

## Training pairs: full, schema only, content only

All three use the semantic order at k = 10. Ranker columns score every held-out keyword pair. Schema F1 and value F1 score the relation and attribute pairs and the value pairs separately.

| Database | Training pairs | Ranker P | Ranker R | Ranker F1 | Schema F1 | Value F1 | Top-1 | MRR | Recall | CNs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mondial | Full | 0.591 | 0.849 | 0.697 | 0.792 | 0.625 | 34 | 0.750 | 0.788 | 20.0% |
| Mondial | Schema only | 0.240 | 0.830 | 0.373 | 0.725 | 0.282 | 31 | 0.695 | 0.713 | 25.6% |
| Mondial | Content only | 0.450 | 0.781 | 0.571 | 0.677 | 0.511 | 34 | 0.743 | 0.768 | 21.1% |
| Wikipedia | Full | 0.170 | 0.409 | 0.241 | 0.595 | 0.161 | 30 | 0.661 | 0.696 | 29.8% |
| Wikipedia | Schema only | 0.046 | 0.351 | 0.082 | 0.494 | 0.057 | 30 | 0.680 | 0.788 | 26.0% |
| Wikipedia | Content only | 0.163 | 0.440 | 0.238 | 0.599 | 0.152 | 30 | 0.655 | 0.668 | 22.6% |

The last table pairs the full run with each variant. A positive difference favors the full run.

| Database | Training pairs | Metric | Full minus variant | 95% interval | Full better in | Full worse in |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Mondial | Schema only | top1 | +3 | -3 to +9 | 6 | 3 |
| Mondial | Schema only | mrr | +0.055 | -0.045 to +0.156 | 9 | 5 |
| Mondial | Schema only | recall | +0.075 | -0.027 to +0.181 | 7 | 2 |
| Mondial | Content only | top1 | +0 | -4 to +4 | 2 | 2 |
| Mondial | Content only | mrr | +0.007 | -0.057 to +0.076 | 3 | 3 |
| Mondial | Content only | recall | +0.020 | +0.000 to +0.060 | 1 | 0 |
| Wikipedia | Schema only | top1 | +0 | +0 to +0 | 0 | 0 |
| Wikipedia | Schema only | mrr | -0.020 | -0.033 to -0.008 | 0 | 10 |
| Wikipedia | Schema only | recall | -0.092 | -0.168 to -0.032 | 0 | 10 |
| Wikipedia | Content only | top1 | +0 | +0 to +0 | 0 | 0 |
| Wikipedia | Content only | mrr | +0.006 | -0.009 to +0.021 | 4 | 1 |
| Wikipedia | Content only | recall | +0.028 | +0.002 to +0.074 | 4 | 0 |

## Earlier systems

Those four systems were not run here. The numbers are copied from Joel Coffman and Alfred C. Weaver, *Structured Data Retrieval Using Cover Density Ranking*, KEYS 2010, Table 2, which counts top-1 results and reciprocal rank. It is not this program's exact search-id rule.

| Database | System | Top-1 | Reciprocal rank |
| --- | --- | ---: | ---: |
| Mondial | SemStruct | 34 | 0.753 |
| Mondial | Efficient | 21 | 0.514 |
| Mondial | Effective | 22 | 0.495 |
| Mondial | SPARK | 27 | 0.607 |
| Mondial | Cover density | 36 | 0.804 |
| Wikipedia | SemStruct | 30 | 0.667 |
| Wikipedia | Efficient | 16 | 0.485 |
| Wikipedia | Effective | 23 | 0.594 |
| Wikipedia | SPARK | 19 | 0.565 |
| Wikipedia | Cover density | 32 | 0.674 |

## Files

- `networks.json`: every network with its nodes, keywords, join edges, score, rank, and row count.
- `trace.json`: the evaluated networks of each topic in order.
- `matches.json`: every scored keyword-element match with its text and probability.
- `timing.json`: the four time parts of each topic and the index build time of each fold.
- `rows.json`: the row count of every network, shared by all runs of a database.
