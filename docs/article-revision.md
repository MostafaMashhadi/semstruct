# Article revision

Proposed changes to `SemStruct_ICSPIS2026_v3`. Every table and every number below is generated from the saved runs by `scripts/render_icn.py`. The drafted paragraphs are written for a five-page article. They replace the parts of v3 named in each heading.

## 1. What changed since v3

1. A relation may now occur in two nodes of a candidate network. Fifteen Mondial topics and three Wikipedia topics have judged answers that need this. In v3 none of the fifteen Mondial topics returned a relevant answer.
2. A synthetic query is removed from the training pairs of a fold when it shares a word with a keyword of one of that fold's test topics. All models were retrained.
3. The query time is split into four parts: index, model, other, and SQL.
4. An ablation trains on schema pairs only and on value pairs only.
5. Ranking metrics carry 95% bootstrap intervals over the topics.

The v3 numbers come from models without the leakage filter and from networks that could not repeat a relation, so they are not comparable with the new ones.

## 2. Abstract

Replace the last three sentences of the abstract with:

> Fine-tuning raises the F1 of keyword-element matching on both databases. Compared with evaluating the same CNs in order of size, semantic ordering ranks better on Wikipedia (Top-1 30 versus 22 topics, MRR 0.661 versus 0.528) and on Mondial (34 versus 30 topics, MRR 0.750 versus 0.673, a difference whose interval includes zero). Semantic ordering evaluates fewer CNs than size ordering on Mondial (20.0% versus 76.9%) and more on Wikipedia (29.8% versus 12.2%), and scoring dominates the query time.

## 3. Section III-B, Training data (Step A)

v3 says a synthetic query takes keywords from "a cell, an attribute name, or a relation name". The generator takes them from cells only. Replace with:

> A synthetic query takes one or two keywords from a cell of the database, and the cell, the attribute, and the relation that supplied a keyword are its positives.

## 4. Section III-C, Matching and primary CNs (Step C)

Add after the sentence on network size:

> A relation may occur in two nodes of a primary CN. This happens when two keyword groups match different rows of the same relation, for example the two country names of "mongolia china", and the CN is country, borders, country. Each join edge of such a CN names its foreign key.

## 5. Section IV-A, Datasets and protocol

Replace the last sentence of the first paragraph of IV-A with:

> A synthetic query whose normalized text equals a topic query is dropped. A synthetic query is also removed from the training pairs of a fold when a word of one of its keywords equals a keyword of one of that fold's ten test topics, together with all of its pairs. Table A reports the overlap.

Table A. Synthetic queries that share a word with a topic keyword. Removed per fold gives the range over the five folds.

| Database | Topics overlapping | Topic keywords overlapping | Synthetic queries overlapping | Synthetic pairs overlapping | Queries removed per fold | Pairs removed per fold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mondial | 40 of 50 | 50 of 91 | 266 of 984 | 4,158 of 30,000 | 30 to 82 | 912 to 2,761 |
| Wikipedia | 11 of 50 | 13 of 118 | 31 of 171 | 387 of 3,013 | 1 to 20 | 20 to 464 |

## 6. Section IV-B, Implementation

Add one sentence:

> The index is built in memory once per fold and is not persisted.

## 7. Section IV-C, Metrics and compared systems

Replace the sentences on effort and query time with:

> Effort is the number of CNs evaluated before stopping, as a share of the CNs scored. The mean time per query has four parts that add up to the total. Index is the value-index scan, built in memory once per fold and divided by the number of topics in that fold. It is not persisted and both systems pay it. Model is the forward pass of DistilBERT. Other is the remaining work of scoring and of collecting answers, such as element texts, tokenization, device copies, deduplication, and ranking. SQL is the tuple-set fetches and the join extensions. Top-1, MRR, and recall carry 95% bootstrap intervals over the topics (10,000 resamples). Paired intervals of a difference resample the topics once and score both systems on the same resample.

## 8. Table I and the paragraph on matching quality

| Database | System | Precision | Recall | F1 | Scoring per topic |
| --- | --- | ---: | ---: | ---: | ---: |
| Mondial | Pre-trained | 0.257 | 0.667 | 0.371 | 92.6 ms |
| Mondial | Fine-tuned | 0.591 | 0.849 | 0.697 | 71.4 ms |
| Wikipedia | Pre-trained | 0.015 | 0.425 | 0.030 | 6.76 s |
| Wikipedia | Fine-tuned | 0.170 | 0.409 | 0.241 | 6.17 s |

> Fine-tuning raises F1 from 0.371 to 0.697 on Mondial and from 0.030 to 0.241 on Wikipedia (Table I). Recall rises on Mondial (0.667 to 0.849) and is nearly unchanged on Wikipedia (0.409 versus 0.425).

## 9. Table II and the paragraphs on ranking and workload

| Database | Order | Top-1 | MRR | Recall | CNs at k=10 | CNs at k=1000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 34 [27, 40] | 0.750 [0.641, 0.853] | 0.788 [0.688, 0.879] | 20.0% | 97.0% |
| Mondial | Size | 30 [23, 37] | 0.673 [0.557, 0.785] | 0.761 [0.652, 0.861] | 76.9% | 96.3% |
| Wikipedia | Semantic | 30 [23, 37] | 0.661 [0.537, 0.778] | 0.696 [0.573, 0.813] | 29.8% | 93.4% |
| Wikipedia | Size | 22 [15, 29] | 0.528 [0.409, 0.648] | 0.668 [0.546, 0.785] | 12.2% | 89.8% |

> **Ranking.** At k = 10, semantic ordering gives higher Top-1 and MRR than size ordering on Wikipedia (30 versus 22 topics, MRR 0.661 [0.537, 0.778] versus 0.528 [0.409, 0.648]) and on Mondial (34 versus 30 topics, MRR 0.750 [0.641, 0.853] versus 0.673 [0.557, 0.785]). The paired MRR difference is +0.133 on Wikipedia (95% CI +0.033 to +0.239), where semantic ordering ranks better in 13 topics and worse in 5, and +0.077 on Mondial (CI -0.038 to +0.191), which 50 topics cannot distinguish from zero. The intervals of the recall differences include zero on both databases.

> **Workload.** At k = 10, score ordering evaluates 20.0% of the CNs on Mondial and 29.8% on Wikipedia, whereas size ordering evaluates 76.9% and 12.2%. Semantic ordering evaluates fewer CNs on Mondial and more on Wikipedia. At k = 1000 both orders evaluate more than 89% of the CNs, because few topics have 1,000 answers (1 and 9 of 50).

## 10. Early termination (new paragraph, after Workload)

> **Early termination.** Most networks return no rows: 91.5% of the 3,823 Mondial networks and 65.4% of the 4,635 Wikipedia networks. Under size ordering, a topic evaluates 58.8 networks on Mondial, of which 55.9 are empty, against 15.3 and 13.1 under semantic ordering. In the 28 Mondial topics that reach ten answers, 79.2 empty networks precede the last answer under size ordering and 2.8 under semantic ordering. Wikipedia is the opposite: size ordering evaluates 11.3 networks per topic and semantic ordering 27.7, and 1.4 against 14.1 empty networks precede the last answer in the 43 topics that reach ten answers. Network size alone does not explain this. Networks with one node are never empty, but ten or more rows come from only 5.2% of them on Mondial and from 43.5% on Wikipedia. Only 58 of the 3,823 Mondial networks have one node, and most larger networks are empty. On Wikipedia the small networks come first and often deliver ten answers, so size ordering stops early. On Mondial, size ordering passes many empty networks before a productive one, and semantic ordering reaches one sooner.

## 11. Table III and the paragraph on cost

Table III. Mean time per query for top-10 retrieval. Mean ± standard deviation over three runs.

| Database | Order | Index | Model | Other | SQL | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Mondial | Semantic | 2.3 ms | 34.2 ± 3.0 ms | 3.7 ms | 10.5 ± 0.2 ms | 50.6 ± 2.8 ms |
| Mondial | Size | 2.2 ± 0.1 ms | 0.0 ms | 1.9 ms | 30.5 ± 0.1 ms | 34.6 ± 0.2 ms |
| Wikipedia | Semantic | 2.18 ± 0.01 s | 5.80 ± 0.03 s | 254.6 ± 1.1 ms | 538.9 ± 1.0 ms | 8.76 ± 0.03 s |
| Wikipedia | Size | 2.14 s | 0.0 ms | 0.6 ms | 103.4 ± 0.3 ms | 2.25 s |

> **Cost.** On Wikipedia a query takes 8.76 ± 0.03 s with semantic ordering and 2.25 s with size ordering. Of the semantic time, 5.80 ± 0.03 s is the model, 2.18 ± 0.01 s is the index scan that both orders pay, 538.9 ± 1.0 ms is SQL, and the rest is other work. On Mondial the totals are 50.6 ± 2.8 ms and 34.6 ± 0.2 ms. SQL time is 30.5 ± 0.1 ms under size ordering on Mondial, above the 10.5 ± 0.2 ms of semantic ordering, in line with the larger number of networks evaluated.

## 12. Ablation (new table and paragraph)

Table IV. Training pairs. All rows use the semantic order at k = 10.

| Database | Training pairs | Ranker F1 | Schema F1 | Value F1 | Top-1 | MRR | Recall | CNs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mondial | Full | 0.697 | 0.792 | 0.625 | 34 | 0.750 | 0.788 | 20.0% |
| Mondial | Schema only | 0.373 | 0.725 | 0.282 | 31 | 0.695 | 0.713 | 25.6% |
| Mondial | Content only | 0.571 | 0.677 | 0.511 | 34 | 0.743 | 0.768 | 21.1% |
| Wikipedia | Full | 0.241 | 0.595 | 0.161 | 30 | 0.661 | 0.696 | 29.8% |
| Wikipedia | Schema only | 0.082 | 0.494 | 0.057 | 30 | 0.680 | 0.788 | 26.0% |
| Wikipedia | Content only | 0.238 | 0.599 | 0.152 | 30 | 0.655 | 0.668 | 22.6% |

> **Training pairs.** Training on schema pairs only lowers the ranker F1 from 0.697 to 0.373 on Mondial and from 0.241 to 0.082 on Wikipedia. Training on value pairs only gives 0.571 and 0.238. Each kind of pair is needed to score its own kind of element: the schema-only model reaches a value F1 of 0.282 on Mondial, and the content-only model a schema F1 of 0.677. For answer ranking the three are close. On Mondial the full model has the highest MRR (0.750 against 0.695 and 0.743), but the paired interval of each difference includes zero. On Wikipedia Top-1 is 30 for all three, and the schema-only model has a higher MRR than the full model by 0.020 (CI 0.008 to 0.033), with a higher recall as well. The combined pairs help keyword-element matching on both databases, but they do not give a better ranking than schema pairs alone on Wikipedia.

## 13. Section IV-E, Discussion and limitations

Replace the paragraph with:

> Semantic guidance trades cost for ranking quality. Its scores are computed for every CN of a query before the first CN is evaluated, so early stopping cannot recover the scoring cost. It evaluates fewer CNs than size ordering on Mondial and more on Wikipedia. The evidence has limits. Each database has only 50 topics, and the Mondial ranking difference is not distinguishable from zero. The size-ordered baseline is not the original ICN [2], and Key2Vec [3] was not re-run under this protocol. A network uses a relation at most twice, and an edge picks one foreign key by a fixed rule unless the choice changes the join. Relevance by exact tuple-set match is strict, and all timings come from one machine. Synthetic queries that share a word with a test topic are removed from the training pairs of that fold. Other overlap between synthetic queries and test topics may remain.

## 14. Conclusion

Replace the second and third sentences with:

> On two benchmark databases, fine-tuning improved keyword-element matching over the pre-trained model. Compared with evaluating the same CNs by size, semantic ordering improved ranking, clearly on Wikipedia and by a smaller, uncertain margin on Mondial. It evaluated fewer CNs on Mondial and more on Wikipedia, and the model dominated the query time.

In the last sentence, remove "ablations with schema-only and content-only training data", because that ablation is now in the article.

## 15. Sentences of v3 to remove

- "We have not verified why size ordering stops earlier; a plausible reason is that small CNs return many rows quickly." It is replaced by the early termination paragraph.
- "subtracting the shared index lookup, about 6.6 s per query is model inference." The measured model time is in Table III.
- "Scoring time includes the value-index lookup, which both systems below pay." It is replaced by the four time parts.
- "so they may contain keywords of test topics." It is replaced by the filter rule and Table A.

## 16. Notes for the authors

- The new numbers differ from v3 for three reasons at once: the repeated relation, the leakage filter, and retraining. They are not separated. One provisional ICN run with the old models and the new networks gave Top-1 35 and MRR 0.768 on Mondial under semantic ordering, so most of the Mondial gain comes from the repeated relation.
- The Mondial ranker F1 rose from 0.576 in v3 to 0.697. The cause was not isolated.
- The new networks are more than the ones the judged answers need. Mondial has 1,125 networks with a repeated relation in 16 topics and Wikipedia has 2,721 in 22 topics. Most of them are empty.
- The repeated relation changes a claim of v3. v3 said semantic ordering did not reduce the number of CNs evaluated. It now does on Mondial.
- The ablation does not support a ranking benefit of the combined pairs on Wikipedia. The text above says so.

## Generated tables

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

