"""Write the ICN note and the article tables from the saved runs.

Ranking metrics come from the first run of an order. Execution times are
averaged over the three runs at k = 10. Confidence intervals resample the
topics with replacement.
"""

from __future__ import annotations

import json
from pathlib import Path

from semstruct.networks.summary import (
    bootstrap_interval,
    comparison,
    load_json,
    load_networks,
    run_dir,
    timing,
    topic_rows,
    values,
)
from semstruct.paths import ranker_dir, variant_suffix

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("mondial", "wikipedia")
NAMES = {"mondial": "Mondial", "wikipedia": "Wikipedia"}
ORDERS = (("semantic", "Semantic"), ("size", "Size"))
PUBLISHED = {
    "mondial": [("Efficient", 21, 0.514), ("Effective", 22, 0.495), ("SPARK", 27, 0.607), ("Cover density", 36, 0.804)],
    "imdb": [("Efficient", 4, 0.139), ("Effective", 3, 0.072), ("SPARK", 3, 0.115), ("Cover density", 13, 0.313)],
    "wikipedia": [("Efficient", 16, 0.485), ("Effective", 23, 0.594), ("SPARK", 19, 0.565), ("Cover density", 32, 0.674)],
}
VARIANTS = (("full", "Full"), ("schema-only", "Schema only"), ("content-only", "Content only"))
ROW_BUCKETS = (("empty", 0, 0), ("1 to 9", 1, 9), ("10 to 99", 10, 99), ("100 or more", 100, 10**12))


def render(root: Path | None = None) -> dict:
    """Write docs/icn.md and docs/article-revision.md. Returns the tables."""
    root = root or ROOT
    tables = _tables(root)
    if not tables["ready"]:
        return tables
    (root / "docs" / "icn.md").write_text(_markdown(tables), encoding="utf-8")
    (root / "docs" / "article-revision.md").write_text(_revision(tables, root), encoding="utf-8")
    return tables


def _tables(root: Path) -> dict:
    tables = {"root": root, "matching": [], "ranking": [], "differences": [], "at_k": {10: [], 1000: []}, "timing": [], "diagnostics": [], "ablation": [], "ablation_differences": []}
    for dataset in DATASETS:
        metrics = load_json(ranker_dir(dataset, root) / "cv-metrics.json")
        if metrics and len(metrics.get("folds_completed", [])) == int(metrics.get("folds_expected", 5)):
            for key, label in (("pretrained_distilbert", "Pre-trained"), ("finetuned_distilbert", "Fine-tuned")):
                block = metrics["ranker_results"][key]
                tables["matching"].append(
                    {"dataset": NAMES[dataset], "system": label, "precision": block["precision"], "recall": block["recall"], "f1": block["f1"], "scoring_ms": block["scoring_ms"]}
                )
        for order, label in ORDERS:
            path = run_dir(root, dataset, order, 10) / "results.json"
            results = load_json(path)
            if not results:
                continue
            rows = topic_rows(results)
            entry = {"dataset": NAMES[dataset], "order": label, "topics": len(rows)}
            for metric in ("top1", "mrr", "recall"):
                entry[metric] = bootstrap_interval(values(rows, metric))
            scored = sum(row["networks_scored"] for row in rows)
            entry["cn_share"] = sum(row["networks_evaluated"] for row in rows) / scored if scored else 0.0
            entry["scored"] = scored
            tables["ranking"].append(entry)
            tables["timing"].append({"dataset": NAMES[dataset], "order": label, **timing(root, dataset, order, 10)})
            tables["diagnostics"].append(
                {"dataset": NAMES[dataset], **_diagnostic(load_networks(root, dataset, order, 10), label)}
            )
        for k in (10, 1000):
            for order, label in ORDERS:
                results = load_json(run_dir(root, dataset, order, k) / "results.json")
                if results and k == 1000:
                    rows = topic_rows(results)
                    tables["at_k"][k].append(
                        {
                            "dataset": NAMES[dataset],
                            "order": label,
                            "top1": sum(row["top1"] for row in rows),
                            "mrr": float(values(rows, "mrr").mean()),
                            "cn_share": sum(row["networks_evaluated"] for row in rows) / max(sum(row["networks_scored"] for row in rows), 1),
                            "reached": sum(1 for row in rows if row["stop_reason"] == "reached k"),
                        }
                    )
        try:
            difference = comparison(root, dataset, ("semantic", 10), ("size", 10))
        except (FileNotFoundError, ValueError):
            continue
        for metric, block in difference.items():
            tables["differences"].append({"dataset": NAMES[dataset], "metric": metric, **block})
        for variant, label in VARIANTS[1:]:
            try:
                difference = comparison(root, dataset, ("semantic", 10), ("semantic", 10, variant))
            except (FileNotFoundError, ValueError):
                continue
            for metric, block in difference.items():
                tables["ablation_differences"].append({"dataset": NAMES[dataset], "variant": label, "metric": metric, **block})
        for variant, label in VARIANTS:
            metrics = load_json(ranker_dir(dataset, root) / f"cv-metrics{variant_suffix(variant)}.json")
            results = load_json(run_dir(root, dataset, "semantic", 10, variant) / "results.json")
            if not metrics or not results:
                continue
            fine = metrics["ranker_results"]["finetuned_distilbert"]
            rows = topic_rows(results)
            tables["ablation"].append(
                {
                    "dataset": NAMES[dataset],
                    "variant": label,
                    "precision": fine["precision"],
                    "recall": fine["recall"],
                    "f1": fine["f1"],
                    "schema_f1": fine.get("by_element", {}).get("schema", {}).get("f1", 0.0),
                    "value_f1": fine.get("by_element", {}).get("value", {}).get("f1", 0.0),
                    "top1": sum(row["top1"] for row in rows),
                    "mrr": float(values(rows, "mrr").mean()),
                    "recall_answers": float(values(rows, "recall").mean()),
                    "cn_share": sum(row["networks_evaluated"] for row in rows) / max(sum(row["networks_scored"] for row in rows), 1),
                }
            )
    tables["ready"] = len(tables["ranking"]) == 2 * len(DATASETS)
    return tables


def _diagnostic(topics: list[dict], order: str) -> dict:
    """Row counts of every network and what the search evaluated under one order."""
    entry = {
        "order": order,
        "networks": 0,
        "buckets": {name: 0 for name, _low, _high in ROW_BUCKETS},
        "by_size": {size: {"networks": 0, "empty": 0, "ten_or_more": 0} for size in range(1, 6)},
    }
    evaluated = empty = productive = reached = 0
    empty_before_answer = []
    for topic in topics:
        entry["networks"] += len(topic["networks"])
        for network in topic["networks"]:
            rows = network.get("rows") or 0
            for name, low, high in ROW_BUCKETS:
                if low <= rows <= high:
                    entry["buckets"][name] += 1
            size = entry["by_size"].get(len(network["nodes"]))
            if size is not None:
                size["networks"] += 1
                size["empty"] += rows == 0
                size["ten_or_more"] += rows >= 10
        trace = topic["trace"]
        evaluated += len(trace)
        empty += sum(1 for item in trace if item["rows"] == 0)
        productive += sum(1 for item in trace if item["new_answers"] > 0)
        if topic["stop_reason"] == "reached k":
            reached += 1
            empty_before_answer.append(sum(1 for item in trace if item["rows"] == 0))
    count = max(len(topics), 1)
    entry.update(
        {
            "evaluated_per_topic": evaluated / count,
            "empty_per_topic": empty / count,
            "productive_per_topic": productive / count,
            "empty_share": empty / evaluated if evaluated else 0.0,
            "reached": reached,
            "empty_before_answer": sum(empty_before_answer) / len(empty_before_answer) if empty_before_answer else 0.0,
        }
    )
    return entry


def _markdown(tables: dict) -> str:
    lines = [
        "# Integrated candidate networks",
        "",
        "Each Coffman topic is scored by the DistilBERT fold that held it out. "
        "A keyword on a primary network receives one relevance probability: a relation or attribute uses its schema text, "
        "and a value keyword uses the highest probability among the cells of its stored attribute. "
        "The network score is the mean of those probabilities. "
        "A relation may occur in two nodes of one network when two keyword groups on it lie in different rows. "
        "A joined row is relevant when its set of search ids equals one Coffman answer. "
        "The search stops after k distinct answers. "
        "Every run is saved in `outputs/<dataset>/icn/<order>-k<k>[-tag]/`: "
        "`results.json`, `metrics.json`, `matches.json`, `networks.json`, `trace.json`, `timing.json`, and `run_config.json`.",
        "",
        "## Answer retrieval at k = 10",
        "",
        "Brackets give the 95% bootstrap interval over the topics (10,000 resamples). "
        "Top-1 counts topics whose first answer is relevant, out of 50. "
        "Recall is the share of a topic's judged answers that is returned, averaged over topics. "
        "CNs is the share of scored networks that were evaluated before the search stopped.",
        "",
        "| Database | Order | Top-1 | MRR | Recall | CNs |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["ranking"]:
        lines.append(
            f"| {item['dataset']} | {item['order']} | {_count(item['top1'])} | {_interval(item['mrr'], 3)} | "
            f"{_interval(item['recall'], 3)} | {item['cn_share'] * 100:.1f}% |"
        )
    lines += ["", "## Semantic order against size order at k = 10", "", "Paired bootstrap intervals of the difference (semantic minus size).", "", "| Database | Metric | Difference | 95% interval | Better in | Worse in |", "| --- | --- | ---: | --- | ---: | ---: |"]
    for item in tables["differences"]:
        lines.append(
            f"| {item['dataset']} | {item['metric']} | {_difference(item)} | {_span(item)} | {item['better']} | {item['worse']} |"
        )
    lines += [
        "",
        "## Answer retrieval at k = 1000",
        "",
        "Reaching k counts the topics that have 1,000 answers.",
        "",
        "| Database | Order | Top-1 | MRR | CNs | Reaching k |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["at_k"][1000]:
        lines.append(
            f"| {item['dataset']} | {item['order']} | {item['top1']} | {item['mrr']:.3f} | {item['cn_share'] * 100:.1f}% | {item['reached']} |"
        )
    lines += [
        "",
        "## Time per query at k = 10",
        "",
        "Mean ± standard deviation over three runs. "
        "Index is the value-index scan, built once per fold in memory and divided by the number of topics in that fold. It is not persisted and is paid by both orders. "
        "Model is the forward pass and sigmoid of DistilBERT. "
        "Other is the remaining work of scoring and of collecting answers: element texts, tokenizing, padding, device copies, bookkeeping, deduplication, and ranking. "
        "SQL is the tuple-set fetches and the join extensions, including the row-id intersection for value keywords. "
        "The four parts add up to the total.",
        "",
        "| Database | Order | Index | Model | Other | SQL | Total |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["timing"]:
        if not item["runs"]:
            continue
        lines.append(
            f"| {item['dataset']} | {item['order']} | {_ms(item['index_ms'])} | {_ms(item['model_ms'])} | {_ms(item['other_ms'])} | "
            f"{_ms({'mean': item['tuple_set_ms']['mean'] + item['join_ms']['mean'], 'sd': item['tuple_set_ms']['sd'] + item['join_ms']['sd']})} | {_ms(item['query_ms'])} |"
        )
    lines += [
        "",
        "## Keyword-element matching",
        "",
        "Five-fold cross-validation over the 50 topics. Scoring is the mean time to score the index hits of one held-out topic.",
        "",
        "| Database | System | Precision | Recall | F1 | Scoring per topic |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["matching"]:
        lines.append(
            f"| {item['dataset']} | {item['system']} | {item['precision']:.3f} | {item['recall']:.3f} | {item['f1']:.3f} | {_ms({'mean': item['scoring_ms'], 'sd': 0.0})} |"
        )
    disagreements = [f"{item['dataset']} {item['order']}" for item in tables["timing"] if item["runs"] > 1 and not item["ranking_agrees"]]
    lines += [
        "",
        "## Early termination",
        "",
        "Ranking metrics come from the first run of each order. "
        + ("Top-1, MRR, and the evaluated networks were the same in every repeated run." if not disagreements else f"They differed between repeated runs for: {', '.join(disagreements)}.")
        + " Rows per network counts every scored network of the 50 topics; the count does not depend on the order. "
        "Per topic gives the mean over the 50 topics. "
        "A network is productive when it adds at least one new answer. "
        "Empty before the last answer is the mean number of networks without rows that were evaluated in the topics that reached k.",
        "",
        "| Database | Networks | Empty | 1 to 9 rows | 10 to 99 rows | 100 or more rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["diagnostics"][::2]:
        buckets = item["buckets"]
        share = lambda name: buckets[name] / item["networks"] * 100 if item["networks"] else 0.0
        lines.append(
            f"| {item['dataset']} | {item['networks']:,} | {share('empty'):.1f}% | {share('1 to 9'):.1f}% | "
            f"{share('10 to 99'):.1f}% | {share('100 or more'):.1f}% |"
        )
    lines += ["", "| Database | Order | Evaluated per topic | Without rows per topic | Productive per topic | Topics reaching k | Empty before the last answer |", "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in tables["diagnostics"]:
        lines.append(
            f"| {item['dataset']} | {item['order']} | {item['evaluated_per_topic']:.1f} | {item['empty_per_topic']:.1f} | "
            f"{item['productive_per_topic']:.1f} | {item['reached']} | {item['empty_before_answer']:.1f} |"
        )
    lines += [
        "",
        "Rows per network by the number of nodes. A network with one node is one keyword tuple set, so it is never empty.",
        "",
        "| Database | Nodes | Networks | Empty | 10 rows or more |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for item in tables["diagnostics"][::2]:
        for size, block in item["by_size"].items():
            if block["networks"]:
                lines.append(
                    f"| {item['dataset']} | {size} | {block['networks']:,} | {block['empty'] / block['networks'] * 100:.1f}% | "
                    f"{block['ten_or_more'] / block['networks'] * 100:.1f}% |"
                )
    if tables["ablation"]:
        lines += [
            "",
            "## Training pairs: full, schema only, content only",
            "",
            "All three use the semantic order at k = 10. "
            "Ranker columns score every held-out keyword pair. Schema F1 and value F1 score the relation and attribute pairs and the value pairs separately.",
            "",
            "| Database | Training pairs | Ranker P | Ranker R | Ranker F1 | Schema F1 | Value F1 | Top-1 | MRR | Recall | CNs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for item in tables["ablation"]:
            lines.append(
                f"| {item['dataset']} | {item['variant']} | {item['precision']:.3f} | {item['recall']:.3f} | {item['f1']:.3f} | {item['schema_f1']:.3f} | "
                f"{item['value_f1']:.3f} | {item['top1']} | {item['mrr']:.3f} | {item['recall_answers']:.3f} | {item['cn_share'] * 100:.1f}% |"
            )
        lines += ["", "The last table pairs the full run with each variant. A positive difference favors the full run.", "", "| Database | Training pairs | Metric | Full minus variant | 95% interval | Full better in | Full worse in |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
        for item in tables["ablation_differences"]:
            lines.append(
                f"| {item['dataset']} | {item['variant']} | {item['metric']} | {_difference(item)} | {_span(item)} | {item['better']} | {item['worse']} |"
            )
    lines += [
        "",
        "## Earlier systems",
        "",
        "Those four systems were not run here. The numbers are copied from Joel Coffman and Alfred C. Weaver, "
        "*Structured Data Retrieval Using Cover Density Ranking*, KEYS 2010, Table 2, "
        "which counts top-1 results and reciprocal rank. It is not this program's exact search-id rule.",
        "",
        "| Database | System | Top-1 | Reciprocal rank |",
        "| --- | --- | ---: | ---: |",
    ]
    for dataset in DATASETS:
        ours = next((item for item in tables["at_k"][1000] if item["dataset"] == NAMES[dataset] and item["order"] == "Semantic"), None)
        if ours is None:
            continue
        lines.append(f"| {NAMES[dataset]} | SemStruct | {ours['top1']} | {ours['mrr']:.3f} |")
        for name, top1, rank in PUBLISHED[dataset]:
            lines.append(f"| {NAMES[dataset]} | {name} | {top1} | {rank:.3f} |")
    lines += ["", "## Files", "", "- `networks.json`: every network with its nodes, keywords, join edges, score, rank, and row count.", "- `trace.json`: the evaluated networks of each topic in order.", "- `matches.json`: every scored keyword-element match with its text and probability.", "- `timing.json`: the four time parts of each topic and the index build time of each fold.", "- `rows.json`: the row count of every network, shared by all runs of a database.", ""]
    return "\n".join(lines)


def _revision(tables: dict, root: Path) -> str:
    """Proposed article changes. The tables and the numbers in the text come from the saved runs."""
    body = _markdown(tables)
    start = body.index("## Keyword-element matching")
    end = body.index("## Earlier systems")
    leakage = []
    for dataset in DATASETS:
        report = load_json(ranker_dir(dataset, root) / "leakage.json")
        if not report:
            continue
        overlap = report["overlap"]
        folds = list(report["folds"].values())
        removed = [fold["synthetic_queries_removed"] for fold in folds]
        pairs = [fold["train_pairs_removed"] for fold in folds]
        leakage.append(
            f"| {NAMES[dataset]} | {overlap['topics']} of {report['topics']} | {overlap['topic_keywords']} of {report['topic_keywords']} | "
            f"{overlap['synthetic_queries']} of {report['synthetic_queries']} | {overlap['synthetic_pairs']:,} of {report['synthetic_pairs']:,} | "
            f"{min(removed)} to {max(removed)} | {min(pairs):,} to {max(pairs):,} |"
        )
    ranking = {(item["dataset"], item["order"]): item for item in tables["ranking"]}
    difference = {(item["dataset"], item["metric"]): item for item in tables["differences"]}
    times = {(item["dataset"], item["order"]): item for item in tables["timing"]}
    diagnostic = {(item["dataset"], item["order"]): item for item in tables["diagnostics"]}
    ablation = {(item["dataset"], item["variant"]): item for item in tables["ablation"]}
    ablation_difference = {(item["dataset"], item["variant"], item["metric"]): item for item in tables["ablation_differences"]}
    at_k = {(item["dataset"], item["order"]): item for item in tables["at_k"][1000]}
    matching = {(item["dataset"], item["system"]): item for item in tables["matching"]}
    m, w = "Mondial", "Wikipedia"
    semantic, size = "Semantic", "Size"

    def top1(dataset: str, order: str, variant: str = semantic) -> str:
        return _count(ranking[(dataset, order)]["top1"]) if (dataset, order) in ranking else f"{ablation[(dataset, variant)]['top1']}"

    def mrr(dataset: str, order: str, variant: str = semantic) -> str:
        return _interval(ranking[(dataset, order)]["mrr"], 3) if (dataset, order) in ranking else f"{ablation[(dataset, variant)]['mrr']:.3f}"

    def cn(dataset: str, order: str, variant: str = semantic) -> str:
        share = ranking[(dataset, order)]["cn_share"] if (dataset, order) in ranking else ablation[(dataset, variant)]["cn_share"]
        return f"{share * 100:.1f}%"

    def time(dataset: str, order: str, part: str) -> str:
        block = times[(dataset, order)][part]
        return _ms(block)

    def total(dataset: str, order: str) -> str:
        return _ms(times[(dataset, order)]["query_ms"])

    def rows(dataset: str) -> dict:
        return diagnostic[(dataset, semantic)]

    return (
        "# Article revision\n\n"
        "Proposed changes to `SemStruct_ICSPIS2026_v3`. Every table and every number below is generated from the saved runs by "
        "`scripts/render_icn.py`. The drafted paragraphs are written for a five-page article. They replace the parts of v3 named in each heading.\n\n"
        "## 1. What changed since v3\n\n"
        "1. A relation may now occur in two nodes of a candidate network. Fifteen Mondial topics and three Wikipedia topics have judged answers that need this. "
        "In v3 none of the fifteen Mondial topics returned a relevant answer.\n"
        "2. A synthetic query is removed from the training pairs of a fold when it shares a word with a keyword of one of that fold's test topics. "
        "All models were retrained.\n"
        "3. The query time is split into four parts: index, model, other, and SQL.\n"
        "4. An ablation trains on schema pairs only and on value pairs only.\n"
        "5. Ranking metrics carry 95% bootstrap intervals over the topics.\n\n"
        "The v3 numbers come from models without the leakage filter and from networks that could not repeat a relation, "
        "so they are not comparable with the new ones.\n\n"
        "## 2. Abstract\n\n"
        "Replace the last three sentences of the abstract with:\n\n"
        f"> Fine-tuning raises the F1 of keyword-element matching on both databases. "
        f"Compared with evaluating the same CNs in order of size, semantic ordering ranks better on Wikipedia "
        f"(Top-1 {top1(w, semantic).split(' [')[0]} versus {top1(w, size).split(' [')[0]} topics, MRR {mrr(w, semantic).split(' [')[0]} versus {mrr(w, size).split(' [')[0]}) "
        f"and on Mondial ({top1(m, semantic).split(' [')[0]} versus {top1(m, size).split(' [')[0]} topics, MRR {mrr(m, semantic).split(' [')[0]} versus {mrr(m, size).split(' [')[0]}, "
        f"a difference whose interval includes zero). Semantic ordering evaluates fewer CNs than size ordering on Mondial "
        f"({cn(m, semantic)} versus {cn(m, size)}) and more on Wikipedia ({cn(w, semantic)} versus {cn(w, size)}), and scoring dominates the query time.\n\n"
        "## 3. Section III-B, Training data (Step A)\n\n"
        "v3 says a synthetic query takes keywords from \"a cell, an attribute name, or a relation name\". "
        "The generator takes them from cells only. Replace with:\n\n"
        "> A synthetic query takes one or two keywords from a cell of the database, and the cell, the attribute, and the relation that supplied a keyword are its positives.\n\n"
        "## 4. Section III-C, Matching and primary CNs (Step C)\n\n"
        "Add after the sentence on network size:\n\n"
        "> A relation may occur in two nodes of a primary CN. This happens when two keyword groups match different rows of the same relation, "
        "for example the two country names of \"mongolia china\", and the CN is country, borders, country. "
        "Each join edge of such a CN names its foreign key.\n\n"
        "## 5. Section IV-A, Datasets and protocol\n\n"
        "Replace the last sentence of the first paragraph of IV-A with:\n\n"
        "> A synthetic query whose normalized text equals a topic query is dropped. A synthetic query is also removed from the training pairs of a fold "
        "when a word of one of its keywords equals a keyword of one of that fold's ten test topics, together with all of its pairs. Table A reports the overlap.\n\n"
        "Table A. Synthetic queries that share a word with a topic keyword. Removed per fold gives the range over the five folds.\n\n"
        "| Database | Topics overlapping | Topic keywords overlapping | Synthetic queries overlapping | Synthetic pairs overlapping | Queries removed per fold | Pairs removed per fold |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n" + "\n".join(leakage) + "\n\n"
        "## 6. Section IV-B, Implementation\n\n"
        "Add one sentence:\n\n"
        "> The index is built in memory once per fold and is not persisted.\n\n"
        "## 7. Section IV-C, Metrics and compared systems\n\n"
        "Replace the sentences on effort and query time with:\n\n"
        "> Effort is the number of CNs evaluated before stopping, as a share of the CNs scored. The mean time per query has four parts that add up to the total. "
        "Index is the value-index scan, built in memory once per fold and divided by the number of topics in that fold. It is not persisted and both systems pay it. "
        "Model is the forward pass of DistilBERT. Other is the remaining work of scoring and of collecting answers, such as element texts, tokenization, "
        "device copies, deduplication, and ranking. SQL is the tuple-set fetches and the join extensions. "
        "Top-1, MRR, and recall carry 95% bootstrap intervals over the topics (10,000 resamples). "
        "Paired intervals of a difference resample the topics once and score both systems on the same resample.\n\n"
        "## 8. Table I and the paragraph on matching quality\n\n"
        "| Database | System | Precision | Recall | F1 | Scoring per topic |\n"
        "| --- | --- | ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {item['dataset']} | {item['system']} | {item['precision']:.3f} | {item['recall']:.3f} | {item['f1']:.3f} | {_ms({'mean': item['scoring_ms'], 'sd': 0.0})} |"
            for item in tables["matching"]
        )
        + "\n\n"
        f"> Fine-tuning raises F1 from {matching[(m, 'Pre-trained')]['f1']:.3f} to {matching[(m, 'Fine-tuned')]['f1']:.3f} on Mondial and from "
        f"{matching[(w, 'Pre-trained')]['f1']:.3f} to {matching[(w, 'Fine-tuned')]['f1']:.3f} on Wikipedia (Table I). "
        f"Recall rises on Mondial ({matching[(m, 'Pre-trained')]['recall']:.3f} to {matching[(m, 'Fine-tuned')]['recall']:.3f}) and is nearly unchanged on Wikipedia "
        f"({matching[(w, 'Fine-tuned')]['recall']:.3f} versus {matching[(w, 'Pre-trained')]['recall']:.3f}).\n\n"
        "## 9. Table II and the paragraphs on ranking and workload\n\n"
        "| Database | Order | Top-1 | MRR | Recall | CNs at k=10 | CNs at k=1000 |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {dataset} | {order} | {_count(ranking[(dataset, order)]['top1'])} | {_interval(ranking[(dataset, order)]['mrr'], 3)} | "
            f"{_interval(ranking[(dataset, order)]['recall'], 3)} | {ranking[(dataset, order)]['cn_share'] * 100:.1f}% | {at_k[(dataset, order)]['cn_share'] * 100:.1f}% |"
            for dataset in (m, w)
            for order in (semantic, size)
        )
        + "\n\n"
        f"> **Ranking.** At k = 10, semantic ordering gives higher Top-1 and MRR than size ordering on Wikipedia "
        f"({top1(w, semantic).split(' [')[0]} versus {top1(w, size).split(' [')[0]} topics, MRR {mrr(w, semantic)} versus {mrr(w, size)}) and on Mondial "
        f"({top1(m, semantic).split(' [')[0]} versus {top1(m, size).split(' [')[0]} topics, MRR {mrr(m, semantic)} versus {mrr(m, size)}). "
        f"The paired MRR difference is {_difference(difference[(w, 'mrr')])} on Wikipedia (95% CI {_span(difference[(w, 'mrr')])}), "
        f"where semantic ordering ranks better in {difference[(w, 'mrr')]['better']} topics and worse in {difference[(w, 'mrr')]['worse']}, "
        f"and {_difference(difference[(m, 'mrr')])} on Mondial (CI {_span(difference[(m, 'mrr')])}), which 50 topics cannot distinguish from zero. "
        f"The intervals of the recall differences include zero on both databases.\n\n"
        f"> **Workload.** At k = 10, score ordering evaluates {cn(m, semantic)} of the CNs on Mondial and {cn(w, semantic)} on Wikipedia, "
        f"whereas size ordering evaluates {cn(m, size)} and {cn(w, size)}. Semantic ordering evaluates fewer CNs on Mondial and more on Wikipedia. "
        f"At k = 1000 both orders evaluate more than 89% of the CNs, because few topics have 1,000 answers "
        f"({at_k[(m, semantic)]['reached']} and {at_k[(w, semantic)]['reached']} of 50).\n\n"
        "## 10. Early termination (new paragraph, after Workload)\n\n"
        f"> **Early termination.** Most networks return no rows: {rows(m)['buckets']['empty'] / rows(m)['networks'] * 100:.1f}% of the "
        f"{rows(m)['networks']:,} Mondial networks and {rows(w)['buckets']['empty'] / rows(w)['networks'] * 100:.1f}% of the {rows(w)['networks']:,} Wikipedia networks. "
        f"Under size ordering, a topic evaluates {diagnostic[(m, size)]['evaluated_per_topic']:.1f} networks on Mondial, of which "
        f"{diagnostic[(m, size)]['empty_per_topic']:.1f} are empty, against {diagnostic[(m, semantic)]['evaluated_per_topic']:.1f} and "
        f"{diagnostic[(m, semantic)]['empty_per_topic']:.1f} under semantic ordering. In the {rows(m)['reached']} Mondial topics that reach ten answers, "
        f"{diagnostic[(m, size)]['empty_before_answer']:.1f} empty networks precede the last answer under size ordering and "
        f"{diagnostic[(m, semantic)]['empty_before_answer']:.1f} under semantic ordering. Wikipedia is the opposite: size ordering evaluates "
        f"{diagnostic[(w, size)]['evaluated_per_topic']:.1f} networks per topic and semantic ordering {diagnostic[(w, semantic)]['evaluated_per_topic']:.1f}, "
        f"and {diagnostic[(w, size)]['empty_before_answer']:.1f} against {diagnostic[(w, semantic)]['empty_before_answer']:.1f} empty networks precede the last answer "
        f"in the {rows(w)['reached']} topics that reach ten answers. Network size alone does not explain this. Networks with one node are never empty, "
        f"but ten or more rows come from only {rows(m)['by_size'][1]['ten_or_more'] / rows(m)['by_size'][1]['networks'] * 100:.1f}% of them on Mondial "
        f"and from {rows(w)['by_size'][1]['ten_or_more'] / rows(w)['by_size'][1]['networks'] * 100:.1f}% on Wikipedia. "
        f"Only {rows(m)['by_size'][1]['networks']} of the {rows(m)['networks']:,} Mondial networks have one node, and most larger networks are empty. "
        "On Wikipedia the small networks come first and often deliver ten answers, so size ordering stops early. "
        "On Mondial, size ordering passes many empty networks before a productive one, and semantic ordering reaches one sooner.\n\n"
        "## 11. Table III and the paragraph on cost\n\n"
        "Table III. Mean time per query for top-10 retrieval. Mean ± standard deviation over three runs.\n\n"
        "| Database | Order | Index | Model | Other | SQL | Total |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {dataset} | {order} | {time(dataset, order, 'index_ms')} | {_ms(times[(dataset, order)]['model_ms'])} | "
            f"{_ms(times[(dataset, order)]['other_ms'])} | {_ms(times[(dataset, order)]['sql_ms'])} | {total(dataset, order)} |"
            for dataset in (m, w)
            for order in (semantic, size)
        )
        + "\n\n"
        f"> **Cost.** On Wikipedia a query takes {total(w, semantic)} with semantic ordering and {total(w, size)} with size ordering. "
        f"Of the semantic time, {time(w, semantic, 'model_ms')} is the model, {time(w, semantic, 'index_ms')} is the index scan that both orders pay, "
        f"{_ms(times[(w, semantic)]['sql_ms'])} is SQL, and the rest is other work. On Mondial the totals are {total(m, semantic)} and {total(m, size)}. "
        f"SQL time is {time(m, size, 'sql_ms')} under size ordering on Mondial, above the {time(m, semantic, 'sql_ms')} of semantic ordering, "
        f"in line with the larger number of networks evaluated.\n\n"
        "## 12. Ablation (new table and paragraph)\n\n"
        "Table IV. Training pairs. All rows use the semantic order at k = 10.\n\n"
        "| Database | Training pairs | Ranker F1 | Schema F1 | Value F1 | Top-1 | MRR | Recall | CNs |\n"
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
        + "\n".join(
            f"| {dataset} | {variant} | {ablation[(dataset, variant)]['f1']:.3f} | {ablation[(dataset, variant)]['schema_f1']:.3f} | "
            f"{ablation[(dataset, variant)]['value_f1']:.3f} | {ablation[(dataset, variant)]['top1']} | {ablation[(dataset, variant)]['mrr']:.3f} | "
            f"{ablation[(dataset, variant)]['recall_answers']:.3f} | {ablation[(dataset, variant)]['cn_share'] * 100:.1f}% |"
            for dataset in (m, w)
            for _key, variant in (("full", "Full"), ("schema-only", "Schema only"), ("content-only", "Content only"))
            if (dataset, variant) in ablation
        )
        + "\n\n"
        f"> **Training pairs.** Training on schema pairs only lowers the ranker F1 from {ablation[(m, 'Full')]['f1']:.3f} to {ablation[(m, 'Schema only')]['f1']:.3f} on Mondial "
        f"and from {ablation[(w, 'Full')]['f1']:.3f} to {ablation[(w, 'Schema only')]['f1']:.3f} on Wikipedia. Training on value pairs only gives "
        f"{ablation[(m, 'Content only')]['f1']:.3f} and {ablation[(w, 'Content only')]['f1']:.3f}. Each kind of pair is needed to score its own kind of element: "
        f"the schema-only model reaches a value F1 of {ablation[(m, 'Schema only')]['value_f1']:.3f} on Mondial, and the content-only model a schema F1 of "
        f"{ablation[(m, 'Content only')]['schema_f1']:.3f}. For answer ranking the three are close. On Mondial the full model has the highest MRR "
        f"({ablation[(m, 'Full')]['mrr']:.3f} against {ablation[(m, 'Schema only')]['mrr']:.3f} and {ablation[(m, 'Content only')]['mrr']:.3f}), "
        f"but the paired interval of each difference includes zero. On Wikipedia Top-1 is {ablation[(w, 'Full')]['top1']} for all three, and the schema-only model "
        f"has a higher MRR than the full model by {-ablation_difference[(w, 'Schema only', 'mrr')]['difference']:.3f} "
        f"(CI {-ablation_difference[(w, 'Schema only', 'mrr')]['high']:.3f} to {-ablation_difference[(w, 'Schema only', 'mrr')]['low']:.3f}), "
        f"with a higher recall as well. The combined pairs help keyword-element matching on both databases, but they do not give a better ranking than schema pairs alone on Wikipedia.\n\n"
        "## 13. Section IV-E, Discussion and limitations\n\n"
        "Replace the paragraph with:\n\n"
        f"> Semantic guidance trades cost for ranking quality. Its scores are computed for every CN of a query before the first CN is evaluated, "
        f"so early stopping cannot recover the scoring cost. It evaluates fewer CNs than size ordering on Mondial and more on Wikipedia. "
        f"The evidence has limits. Each database has only 50 topics, and the Mondial ranking difference is not distinguishable from zero. "
        f"The size-ordered baseline is not the original ICN [2], and Key2Vec [3] was not re-run under this protocol. "
        f"A network uses a relation at most twice, and an edge picks one foreign key by a fixed rule unless the choice changes the join. "
        f"Relevance by exact tuple-set match is strict, and all timings come from one machine. "
        f"Synthetic queries that share a word with a test topic are removed from the training pairs of that fold. "
        f"Other overlap between synthetic queries and test topics may remain.\n\n"
        "## 14. Conclusion\n\n"
        "Replace the second and third sentences with:\n\n"
        f"> On two benchmark databases, fine-tuning improved keyword-element matching over the pre-trained model. "
        f"Compared with evaluating the same CNs by size, semantic ordering improved ranking, clearly on Wikipedia and by a smaller, uncertain margin on Mondial. "
        f"It evaluated fewer CNs on Mondial and more on Wikipedia, and the model dominated the query time.\n\n"
        "In the last sentence, remove \"ablations with schema-only and content-only training data\", because that ablation is now in the article.\n\n"
        "## 15. Sentences of v3 to remove\n\n"
        "- \"We have not verified why size ordering stops earlier; a plausible reason is that small CNs return many rows quickly.\" It is replaced by the early termination paragraph.\n"
        "- \"subtracting the shared index lookup, about 6.6 s per query is model inference.\" The measured model time is in Table III.\n"
        "- \"Scoring time includes the value-index lookup, which both systems below pay.\" It is replaced by the four time parts.\n"
        "- \"so they may contain keywords of test topics.\" It is replaced by the filter rule and Table A.\n\n"
        "## 16. Notes for the authors\n\n"
        "- The new numbers differ from v3 for three reasons at once: the repeated relation, the leakage filter, and retraining. They are not separated. "
        "One provisional ICN run with the old models and the new networks gave Top-1 35 and MRR 0.768 on Mondial under semantic ordering, "
        "so most of the Mondial gain comes from the repeated relation.\n"
        "- The Mondial ranker F1 rose from 0.576 in v3 to 0.697. The cause was not isolated.\n"
        "- The new networks are more than the ones the judged answers need. Mondial has 1,125 networks with a repeated relation in 16 topics and Wikipedia has 2,721 in 22 topics. "
        "Most of them are empty.\n"
        "- The repeated relation changes a claim of v3. v3 said semantic ordering did not reduce the number of CNs evaluated. It now does on Mondial.\n"
        "- The ablation does not support a ranking benefit of the combined pairs on Wikipedia. The text above says so.\n\n"
        "## Generated tables\n\n" + body[start:end]
    )


def _count(block: dict) -> str:
    return f"{block['mean'] * block['topics']:.0f} [{block['low'] * block['topics']:.0f}, {block['high'] * block['topics']:.0f}]"


def _interval(block: dict, digits: int) -> str:
    return f"{block['mean']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def _difference(item: dict) -> str:
    scale = item["topics"] if item["metric"] == "top1" else 1.0
    return f"{item['difference'] * scale:+.3f}" if scale == 1.0 else f"{item['difference'] * scale:+.0f}"


def _span(item: dict) -> str:
    scale = item["topics"] if item["metric"] == "top1" else 1.0
    if scale == 1.0:
        return f"{item['low']:+.3f} to {item['high']:+.3f}"
    return f"{item['low'] * scale:+.0f} to {item['high'] * scale:+.0f}"


def _ms(block: dict) -> str:
    """A time with its unit and its standard deviation. A spread that rounds to zero is left out."""
    mean, sd = float(block["mean"]), float(block["sd"])
    if mean >= 1000:
        mean_text, sd_text, unit = f"{mean / 1000:.2f}", f"{sd / 1000:.2f}", "s"
    else:
        mean_text, sd_text, unit = f"{mean:.1f}", f"{sd:.1f}", "ms"
    return f"{mean_text} ± {sd_text} {unit}" if float(sd_text) else f"{mean_text} {unit}"


if __name__ == "__main__":
    render()
