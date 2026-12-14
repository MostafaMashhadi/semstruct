"""Score primary candidate networks and evaluate the joined answers.

A topic is scored by the fold that held it out. The network score is the mean
keyword probability. The networks become foreign-key joins on the SQLite copy
of the benchmark. A joined row is relevant when its search-id set equals one
Coffman answer.

A node is one occurrence of a relation. Two nodes of one relation are told
apart by their keywords, so a network can join `country`, `borders`, `country`.
"""

from __future__ import annotations

import json
import platform
import sqlite3
import time
from pathlib import Path

from semstruct.config import load_config
from semstruct.data.elements import attribute_text, relation_text, tokenize, value_text
from semstruct.data.elements import joined_relation_names
from semstruct.data.instances import assign_topic_folds
from semstruct.data.schema import Schema, quote_ident, schema_graph
from semstruct.data.topics import load_topics
from semstruct.device import release_device_cache, select_device
from semstruct.networks.primary import _contains_keyword_tokens
from semstruct.paths import fold_model_dir, icn_dir, icn_run_name, networks_dir, normalize_variant, processed_dir, project_root
from semstruct.ranker.scoring import relevance_probabilities
from semstruct.runlog import emit

MAX_ANSWERS = 1000
ORDERS = ("semantic", "size")
TIMING_PARTS = ("index_ms", "model_ms", "other_ms", "tuple_set_ms", "join_ms")


def evaluate_dataset(
    dataset: str,
    root: Path | None = None,
    config: dict | None = None,
    k: int = MAX_ANSWERS,
    order: str = "semantic",
    tag: str = "",
    variant: str = "",
) -> dict:
    """Score, join, and measure one database. The ranker weights are not updated.

    k: stop after this many distinct answers per topic.
    order: network ordering, either "semantic" (model score) or "size" (smallest first).
    tag: optional suffix for the output folder name, used to repeat a run.
    variant: optional ablation run, for example "schema-only".
    """
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    if k < 1:
        raise ValueError("k must be at least 1")
    root = root or project_root()
    variant = normalize_variant(variant)
    config = config or load_config(dataset, root=root)
    directory = processed_dir(dataset, root)
    schema = Schema.from_dict(json.loads((directory / "schema.json").read_text(encoding="utf-8")))
    document = json.loads((networks_dir(dataset, root) / "primary-cns.json").read_text(encoding="utf-8"))
    topics = {topic.topic_id: topic for topic in load_topics(directory / "topics")}
    topic_ids = [str(query["topic_id"]) for query in document["queries"]]
    folds = assign_topic_folds(topic_ids, int(config["seed"]), int(config.get("n_folds", 5)))
    graph = schema_graph(schema)
    connection = sqlite3.connect(directory / "database.sqlite")
    destination = icn_dir(dataset, root) / icn_run_name(order, k, variant, tag)
    destination.mkdir(parents=True, exist_ok=True)
    log_path = destination / "run.log"
    settings = {
        "dataset": dataset,
        "order": order,
        "max_answers": k,
        "tag": tag,
        "variant": variant or "full",
        "model_folder": str(fold_model_dir(dataset, 0, root, variant).parent),
        "seed": int(config["seed"]),
        "batch_size": int(config["batch_size"]),
        "max_length": int(config["max_length"]),
        "max_value_chars": int(config["max_value_chars"]),
        "device": str(select_device()),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": __import__("torch").__version__,
        "transformers": __import__("transformers").__version__,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    started = time.perf_counter()
    try:
        queries, matches, networks, traces, fold_timing = _evaluate_queries(
            dataset,
            document["queries"],
            topics,
            folds,
            schema,
            graph,
            connection,
            config,
            log_path,
            root,
            k,
            order,
            variant,
        )
    finally:
        connection.close()
        release_device_cache()
    settings["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    metrics = _metrics(dataset, queries)
    payload = {"dataset": dataset, "max_answers": k, "order": order, "variant": variant or "full", "queries": queries}
    _write(destination / "results.json", payload)
    _write(destination / "metrics.json", metrics)
    _write(destination / "matches.json", {"dataset": dataset, "order": order, "topics": matches})
    _write(destination / "networks.json", {"dataset": dataset, "order": order, "topics": networks})
    _write(destination / "trace.json", {"dataset": dataset, "order": order, "topics": traces})
    _write(destination / "timing.json", {"dataset": dataset, "order": order, "folds": fold_timing, "topics": queries})
    _write(destination / "run_config.json", settings)
    emit(
        (
            f"{dataset} | icn | topics {metrics['topics']} | top-1 {metrics['top1']} | "
            f"precision {metrics['precision']:.3f} | recall {metrics['recall']:.3f} | "
            f"f1 {metrics['f1']:.3f} | mrr {metrics['mrr']:.3f} | map {metrics['map']:.3f} | "
            f"networks {metrics['networks_evaluated']} | "
            f"query {metrics['query_ms']:.1f} ms | {destination}"
        ),
        log_path,
    )
    return metrics


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def order_networks(networks: list[dict]) -> list[dict]:
    """Order every network. A low score changes the order and does not remove it.

    Higher scores come first. Fewer relations win a tie, then the network id.
    """
    return sorted(
        networks,
        key=lambda item: (-float(item["score"]), int(item["size"]), item["network_id"]),
    )


def answer_is_relevant(search_ids: list[int], answers: list[list[int]]) -> bool:
    """A join is relevant only when its search ids equal one judged answer."""
    found = set(search_ids)
    return any(found == set(answer) for answer in answers)


def answer_quality(relevant_flags: list[bool], judged: int) -> tuple[float, float | None, float | None]:
    """Precision, recall, and F1 for one topic under the exact search-id rule.

    A topic with no returned row has precision 0. A topic with no judged answer
    is not given a recall or an F1.
    """
    exact = sum(1 for flag in relevant_flags if flag)
    precision = exact / len(relevant_flags) if relevant_flags else 0.0
    if judged <= 0:
        return precision, None, None
    recall = exact / judged
    if precision + recall == 0:
        return precision, recall, 0.0
    return precision, recall, 2 * precision * recall / (precision + recall)


def retrieval_metrics(labels_by_topic: list[list[int]]) -> dict[str, float]:
    """Top-1 count, mean reciprocal rank, and mean average precision.

    A topic with no relevant answer contributes zero to the rank and the precision.
    """
    if not labels_by_topic:
        return {"top1": 0.0, "mrr": 0.0, "map": 0.0}
    top1 = 0
    reciprocal = 0.0
    average = 0.0
    for labels in labels_by_topic:
        if labels and labels[0] == 1:
            top1 += 1
        reciprocal += _reciprocal(labels)
        average += _average_precision(labels)
    count = len(labels_by_topic)
    return {"top1": top1, "mrr": reciprocal / count, "map": average / count}


def joined_answers(
    connection: sqlite3.Connection,
    schema: Schema,
    graph: dict[str, set[str]],
    nodes: list[dict],
    row_ids: dict[tuple[str, str], set[int]],
    limit: int | None = None,
    edges: list | None = None,
) -> list[list[int]]:
    """Run one join tree and return each row's search ids, in stable order."""
    cache = _JoinCache()
    rows = cache.combinations(connection, schema, graph, nodes, row_ids, edges)
    if limit is not None:
        rows = rows[:limit]
    return [list(row) for row in rows]


def _collect_answers(
    connection,
    schema,
    graph,
    ordered,
    row_ids,
    answers,
    limit: int = MAX_ANSWERS,
    cache: _JoinCache | None = None,
    trace: list[dict] | None = None,
):
    """Walk networks in order and stop once `limit` distinct answers exist."""
    cache = cache or _JoinCache()
    found: dict[frozenset[int], dict] = {}
    evaluated = 0
    for position, network in enumerate(ordered, start=1):
        if len(found) >= limit:
            break
        evaluated += 1
        rows = cache.combinations(connection, schema, graph, network["nodes"], row_ids, network.get("edges"))
        new = 0
        for combo in rows:
            if len(found) >= limit:
                break
            key = frozenset(combo)
            if key in found:
                continue
            new += 1
            found[key] = {
                "score": float(network["score"]),
                "network_id": network["network_id"],
                "search_ids": sorted(key),
                "relevant": answer_is_relevant(sorted(key), answers),
                "size": int(network["size"]),
            }
        if trace is not None:
            trace.append(
                {
                    "position": position,
                    "network_id": network["network_id"],
                    "size": int(network["size"]),
                    "rows": len(rows),
                    "new_answers": new,
                    "answers": len(found),
                }
            )
    ranked_rows = sorted(
        found.values(),
        key=lambda item: (-float(item["score"]), int(item["size"]), item["search_ids"], item["network_id"]),
    )
    ranked = []
    for rank, item in enumerate(ranked_rows[:limit], start=1):
        ranked.append(
            {
                "rank": rank,
                "score": item["score"],
                "network_id": item["network_id"],
                "search_ids": item["search_ids"],
                "relevant": item["relevant"],
            }
        )
    return ranked, evaluated, cache.sql_ms


def _evaluate_queries(
    dataset,
    queries,
    topics,
    folds,
    schema,
    graph,
    connection,
    config,
    log_path,
    root,
    k,
    order,
    variant,
) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    by_fold: dict[int, list[dict]] = {}
    for query in queries:
        by_fold.setdefault(folds[str(query["topic_id"])], []).append(query)
    records: list[dict] = []
    matches: list[dict] = []
    networks: list[dict] = []
    traces: list[dict] = []
    fold_timing: list[dict] = []
    batch_size = int(config["batch_size"])
    max_length = int(config["max_length"])
    max_chars = int(config["max_value_chars"])
    for fold in sorted(by_fold):
        if order == "semantic":
            from semstruct.ranker.classifier import load_ranker

            checkpoint = fold_model_dir(dataset, fold, root, variant)
            tokenizer, model = load_ranker(str(checkpoint))
            device = select_device()
            model.to(device)
            model.eval()
        else:
            tokenizer = None
            model = None
            device = None
        fold_networks = [network for query in by_fold[fold] for network in query.get("networks", [])]
        index_started = time.perf_counter()
        cells, row_ids = _value_index(connection, schema, fold_networks, max_chars)
        index_ms = (time.perf_counter() - index_started) * 1000
        index_share = index_ms / max(len(by_fold[fold]), 1)
        fold_timing.append(
            {
                "fold": fold,
                "topics": len(by_fold[fold]),
                "index_build_ms": index_ms,
                "index_share_ms": index_share,
            }
        )
        cache = _ScoreCache()
        try:
            for query in by_fold[fold]:
                record, topic_matches, topic_networks, trace = _evaluate_query(
                    query,
                    topics.get(str(query["topic_id"])),
                    fold,
                    schema,
                    graph,
                    connection,
                    tokenizer,
                    model,
                    device,
                    batch_size,
                    max_length,
                    cells,
                    row_ids,
                    cache,
                    log_path,
                    dataset,
                    index_share,
                    k,
                    order,
                    root,
                )
                records.append(record)
                matches.append(topic_matches)
                networks.append(topic_networks)
                traces.append(trace)
        finally:
            if model is not None:
                del model
                release_device_cache()
    records.sort(key=lambda item: int(item["topic_id"]))
    return records, matches, networks, traces, fold_timing


def _evaluate_query(
    query,
    topic,
    fold,
    schema,
    graph,
    connection,
    tokenizer,
    model,
    device,
    batch_size,
    max_length,
    cells,
    row_ids,
    cache,
    log_path,
    dataset,
    index_share,
    k,
    order,
    root,
) -> tuple[dict, dict, dict, dict]:
    answers = list(topic.answers) if topic is not None else []
    networks = query.get("networks", [])
    timing = {"model_ms": 0.0}
    started = time.perf_counter()
    if order == "size":
        scored = [
            {
                "network_id": network["network_id"],
                "nodes": network["nodes"],
                "edges": network.get("edges"),
                "score": 0.0,
                "size": len(network["nodes"]),
            }
            for network in networks
        ]
        scored_matches: list[dict] = []
    else:
        scored, scored_matches = _score_networks(
            networks,
            query,
            schema,
            cells,
            cache,
            tokenizer,
            model,
            device,
            batch_size,
            max_length,
            timing,
        )
    scoring_ms = (time.perf_counter() - started) * 1000
    other_ms = max(scoring_ms - timing["model_ms"], 0.0)
    ordered = order_networks(scored)
    join_cache = _JoinCache()
    trace: list[dict] = []
    collecting = time.perf_counter()
    ranked, evaluated, sql_ms = _collect_answers(
        connection, schema, graph, ordered, row_ids, answers, limit=k, cache=join_cache, trace=trace
    )
    collecting_ms = (time.perf_counter() - collecting) * 1000
    other_ms += max(collecting_ms - sql_ms, 0.0)
    topic_id = str(query["topic_id"])
    evaluated_ids = {item["network_id"] for item in trace}
    rest = _rows_of_unevaluated(
        connection,
        schema,
        graph,
        ordered,
        evaluated_ids,
        row_ids,
        icn_dir(dataset, root) / "rows.json",
    )
    for item in trace:
        rest[item["network_id"]] = item["rows"]
    relevant = sum(1 for answer in ranked if answer["relevant"])
    emit(
        (
            f"{dataset} | icn | topic {topic_id} | fold {fold} | "
            f"networks {len(networks)} | evaluated {evaluated} | "
            f"answers {len(ranked)} | relevant {relevant}"
        ),
        log_path,
    )
    index_ms = float(index_share)
    tuple_set_ms = join_cache.tuple_set_ms
    join_ms = join_cache.join_ms
    record = {
        "topic_id": topic_id,
        "query": query["query"],
        "fold": fold,
        "networks_scored": len(networks),
        "networks_evaluated": evaluated,
        "judged": len(answers),
        "scoring_ms": index_ms + scoring_ms,
        "sql_ms": tuple_set_ms + join_ms,
        "index_ms": index_ms,
        "model_ms": timing["model_ms"],
        "other_ms": other_ms,
        "tuple_set_ms": tuple_set_ms,
        "join_ms": join_ms,
        "query_ms": index_ms + timing["model_ms"] + other_ms + tuple_set_ms + join_ms,
        "matches_scored": len(scored_matches),
        "repeated_networks": sum(1 for network in networks if network.get("edges")),
        "stop_reason": "reached k" if len(ranked) >= k else "no network left",
        "answers": ranked,
    }
    size_rank = {item["network_id"]: position for position, item in enumerate(_by_size(scored), start=1)}
    score_rank = {item["network_id"]: position for position, item in enumerate(ordered, start=1)}
    topic_networks = {
        "topic_id": topic_id,
        "query": query["query"],
        "order": order,
        "networks": [
            _network_record(network, schema, graph, row_ids, rest, evaluated_ids, score_rank, size_rank)
            for network in ordered
        ],
    }
    trace_record = {"topic_id": topic_id, "query": query["query"], "order": order, "stop_reason": record["stop_reason"], "evaluated": trace}
    return record, {"topic_id": topic_id, "query": query["query"], "matches": scored_matches}, topic_networks, trace_record


def _by_size(scored: list[dict]) -> list[dict]:
    """The size order of the same networks, used to record both ranks."""
    return sorted(scored, key=lambda item: (int(item["size"]), item["network_id"]))


def _network_record(network, schema, graph, row_ids, rows, evaluated_ids, score_rank, size_rank) -> dict:
    tree = _resolve_edges(network["nodes"], network.get("edges"), schema, graph) or []
    edges = []
    for parent, child, holder, key in tree:
        foreign_key = schema.relations[network["nodes"][holder]["relation"]].foreign_keys[key]
        edges.append(
            {
                "parent": parent,
                "child": child,
                "holder": holder,
                "columns": list(foreign_key.columns),
                "ref_columns": list(foreign_key.ref_columns),
            }
        )
    return {
        "network_id": network["network_id"],
        "size": int(network["size"]),
        "value_keywords": sum(
            1 for node in network["nodes"] for item in node["keywords"] if item.get("role") == "value"
        ),
        "score": float(network["score"]),
        "rank": score_rank[network["network_id"]],
        "size_rank": size_rank[network["network_id"]],
        "rows": rows.get(network["network_id"]),
        "evaluated": network["network_id"] in evaluated_ids,
        "repeated_relation": len({node["relation"] for node in network["nodes"]}) != len(network["nodes"]),
        "nodes": [
            {
                "relation": node["relation"],
                "keywords": [
                    {
                        "keyword": item.get("keyword"),
                        "role": item.get("role"),
                        "attribute": item.get("attribute", ""),
                    }
                    for item in node["keywords"]
                ],
            }
            for node in network["nodes"]
        ],
        "edges": edges,
    }


def _rows_of_unevaluated(connection, schema, graph, ordered, evaluated_ids, row_ids, cache_path: Path) -> dict[str, int]:
    """Row count of every network the search did not reach. Not part of the query time.

    The count of a network is the same under every order and every model, so it
    is kept in one file per database and only missing networks are joined.
    """
    rows: dict[str, int] = {}
    if cache_path.is_file():
        try:
            rows = {str(key): int(value) for key, value in json.loads(cache_path.read_text(encoding="utf-8")).items()}
        except (ValueError, TypeError):
            rows = {}
    missing = [network for network in ordered if network["network_id"] not in evaluated_ids and network["network_id"] not in rows]
    if missing:
        cache = _JoinCache()
        for network in missing:
            found = cache.combinations(connection, schema, graph, network["nodes"], row_ids, network.get("edges"))
            rows[network["network_id"]] = len(found)
        _write(cache_path, rows)
    return {network["network_id"]: rows[network["network_id"]] for network in ordered if network["network_id"] in rows}


def _score_networks(
    networks,
    query,
    schema,
    cells,
    cache,
    tokenizer,
    model,
    device,
    batch_size,
    max_length,
    timing,
):
    assignments: dict[tuple, tuple[str, float, int]] = {}
    keys = []
    for network in networks:
        for node in network["nodes"]:
            for item in node["keywords"]:
                key = (str(item["keyword"]), node["relation"], str(item.get("role")), str(item.get("attribute", "")))
                if key not in assignments:
                    assignments[key] = ("", 0.0, 0)
                    keys.append(key)
                    _register_keyword(item, node["relation"], query["query"], schema, cells, cache)
    cache.run(model, tokenizer, batch_size, device, max_length, timing)
    for key in keys:
        keyword, relation_name, role, attribute = key
        assignments[key] = _keyword_probability(
            {"keyword": keyword, "role": role, "attribute": attribute}, relation_name, query["query"], schema, cells, cache
        )
    scored = []
    for network in networks:
        probabilities = []
        for node in network["nodes"]:
            for item in node["keywords"]:
                key = (str(item["keyword"]), node["relation"], str(item.get("role")), str(item.get("attribute", "")))
                probabilities.append(assignments[key][1])
        scored.append(
            {
                "network_id": network["network_id"],
                "nodes": network["nodes"],
                "edges": network.get("edges"),
                "score": sum(probabilities) / len(probabilities) if probabilities else 0.0,
                "size": len(network["nodes"]),
            }
        )
    matches = [
        {
            "keyword": key[0],
            "role": key[2],
            "relation": key[1],
            "attribute": key[3],
            "text": value[0],
            "probability": value[1],
            "cells_scored": value[2],
        }
        for key, value in assignments.items()
    ]
    return scored, matches


def _register_keyword(item, relation_name, query, schema, cells, cache) -> None:
    """Queue every element text of one keyword for the model."""
    keyword = str(item["keyword"])
    if str(item.get("role")) == "value":
        for text in cells.get((keyword, relation_name, str(item.get("attribute", ""))), ()):
            cache.lookup(keyword, query, text)
        return
    cache.lookup(keyword, query, _schema_text(item, relation_name, schema))


def _schema_text(item, relation_name, schema) -> str:
    relation = schema.relations[relation_name]
    if str(item.get("role")) == "attribute":
        return attribute_text(relation, relation.attribute(str(item["attribute"])))
    return relation_text(relation, joined_relation_names(schema, relation_name))


def _keyword_probability(item, relation_name, query, schema, cells, cache) -> tuple[str, float, int]:
    """The best text of one keyword match, its probability, and the number of texts scored."""
    keyword = str(item["keyword"])
    if str(item.get("role")) == "value":
        texts = cells.get((keyword, relation_name, str(item.get("attribute", ""))), ())
        scored = [(text, cache.lookup(keyword, query, text)) for text in texts]
        if not scored:
            return "", 0.0, 0
        return max(scored, key=lambda entry: entry[1]) + (len(scored),)
    text = _schema_text(item, relation_name, schema)
    return text, cache.lookup(keyword, query, text), 1


def _value_index(connection, schema, networks, max_chars):
    """Row ids per value keyword, and the cell texts of each stored attribute."""
    keywords_by_relation: dict[str, set[str]] = {}
    attributes: dict[tuple[str, str, str], set[str]] = {}
    for network in networks:
        for node in network["nodes"]:
            for item in node["keywords"]:
                if item.get("role") != "value":
                    continue
                keywords_by_relation.setdefault(node["relation"], set()).add(str(item["keyword"]))
                attributes[(str(item["keyword"]), node["relation"], str(item.get("attribute", "")))] = set()
    row_ids: dict[tuple[str, str], set[int]] = {}
    key_tokens = {keyword: tokenize(keyword) for keywords in keywords_by_relation.values() for keyword in keywords}
    token_to_keywords: dict[str, set[str]] = {}
    for keyword, tokens in key_tokens.items():
        for token in set(tokens):
            token_to_keywords.setdefault(token, set()).add(keyword)
    for relation_name, keywords in keywords_by_relation.items():
        relation = schema.relations[relation_name]
        columns = relation.keyword_attributes()
        if not columns:
            continue
        names = [attribute.name for attribute in columns]
        statement = (
            f"SELECT {quote_ident('__search_id')}, "
            + ", ".join(quote_ident(name) for name in names)
            + f" FROM {quote_ident(relation_name)}"
        )
        for row in connection.execute(statement):
            search_id = int(row[0])
            for attribute_name, raw in zip(names, row[1:]):
                if raw is None:
                    continue
                text = str(raw).strip()
                if not text:
                    continue
                tokens = tokenize(text)
                if not tokens:
                    continue
                found: set[str] = set()
                for token in set(tokens):
                    found.update(token_to_keywords.get(token, ()))
                for keyword in found:
                    if keyword not in keywords:
                        continue
                    if _contains_keyword_tokens(tokens, key_tokens[keyword]):
                        row_ids.setdefault((relation_name, keyword), set()).add(search_id)
                        key = (keyword, relation_name, attribute_name)
                        if key in attributes:
                            attributes[key].add(value_text(relation_name, attribute_name, text, max_chars))
    cells = {key: tuple(sorted(texts)) for key, texts in attributes.items()}
    return cells, row_ids


class _ScoreCache:
    def __init__(self) -> None:
        self._pending: list[tuple[str, str, str]] = []
        self._index: dict[tuple[str, str, str], int] = {}
        self._scores: list[float] = []

    def lookup(self, keyword: str, query: str, text: str) -> float:
        key = (keyword, query, text)
        if key not in self._index:
            self._index[key] = len(self._pending)
            self._pending.append(key)
        position = self._index[key]
        if position < len(self._scores):
            return self._scores[position]
        return 0.0

    def run(self, model, tokenizer, batch_size: int, device, max_length: int, timing: dict | None = None) -> None:
        fresh = self._pending[len(self._scores) :]
        if not fresh:
            return
        self._scores.extend(
            relevance_probabilities(
                model,
                tokenizer,
                [item[0] for item in fresh],
                [item[1] for item in fresh],
                [item[2] for item in fresh],
                batch_size=batch_size,
                device=device,
                max_length=max_length,
                elapsed=timing,
            )
        )


class _JoinCache:
    """Tuple sets and partial joins for one topic. A stored prefix is not fetched again.

    A prefix is stored under its nodes, each with its value keywords, and under
    its join edges. Two networks share a prefix when both are the same.
    """

    def __init__(self) -> None:
        self.rows: dict[tuple, list[tuple[int, ...]]] = {}
        self.extensions = 0
        self.direct_joins = 0
        self.tuple_set_ms = 0.0
        self.join_ms = 0.0

    @property
    def sql_ms(self) -> float:
        return self.tuple_set_ms + self.join_ms

    def combinations(self, connection, schema, graph, nodes, row_ids, edges=None) -> list[tuple[int, ...]]:
        tree = _resolve_edges(nodes, edges, schema, graph)
        if tree is None:
            return []
        predicates = [_value_keywords(node) for node in nodes]
        entries = [(node["relation"], predicates[index]) for index, node in enumerate(nodes)]
        if len(set(entries)) != len(entries):
            # Two free nodes of one relation cannot be told apart in a stored
            # prefix, so the whole network runs as one statement.
            return self._direct(connection, schema, nodes, tree, predicates, row_ids)
        return self._materialize(connection, schema, nodes, tree, predicates, frozenset(range(len(nodes))), row_ids)

    def _key(self, nodes, tree, predicates, subset):
        entries = sorted((nodes[index]["relation"], predicates[index]) for index in subset)
        position = {entry: column for column, entry in enumerate(entries)}
        edges = []
        for parent, child, holder, key in tree:
            if parent in subset and child in subset:
                near = position[(nodes[parent]["relation"], predicates[parent])]
                far = position[(nodes[child]["relation"], predicates[child])]
                edges.append((min(near, far), max(near, far), position[(nodes[holder]["relation"], predicates[holder])], key))
        return tuple(entries), tuple(sorted(edges))

    def _materialize(self, connection, schema, nodes, tree, predicates, subset, row_ids) -> list[tuple[int, ...]]:
        key = self._key(nodes, tree, predicates, subset)
        cached = self.rows.get(key)
        if cached is not None:
            return cached
        entries = key[0]
        if len(subset) == 1:
            index = next(iter(subset))
            started = time.perf_counter()
            identifiers = _relation_ids(connection, nodes[index]["relation"], predicates[index], row_ids)
            self.tuple_set_ms += (time.perf_counter() - started) * 1000
            stored = [(value,) for value in identifiers]
            self.rows[key] = stored
            return stored
        added = _leaf(nodes, tree, subset)
        rest = subset - {added}
        base = self._materialize(connection, schema, nodes, tree, predicates, rest, row_ids)
        if not base:
            self.rows[key] = []
            return []
        base_entries = sorted((nodes[index]["relation"], predicates[index]) for index in rest)
        column = [entries.index(entry) for entry in base_entries]
        neighbor = _neighbor(added, rest, tree)
        neighbor_column = base_entries.index((nodes[neighbor]["relation"], predicates[neighbor]))
        edge = next(item for item in tree if added in item[:2] and neighbor in item[:2])
        started = time.perf_counter()
        extended = _extend_join(connection, schema, nodes, predicates, edge, neighbor_column, base, added, row_ids)
        self.join_ms += (time.perf_counter() - started) * 1000
        self.extensions += 1
        added_column = entries.index((nodes[added]["relation"], predicates[added]))
        aligned = []
        for combo in extended:
            row = [0] * len(entries)
            for base_column, new_column in enumerate(column):
                row[new_column] = combo[base_column]
            row[added_column] = combo[-1]
            aligned.append(tuple(row))
        self.rows[key] = aligned
        return aligned

    def _direct(self, connection, schema, nodes, tree, predicates, row_ids) -> list[tuple[int, ...]]:
        """Run one network as a single join statement."""
        started = time.perf_counter()
        allowed = {
            index: _relation_ids(connection, nodes[index]["relation"], predicates[index], row_ids)
            for index in range(len(nodes))
            if predicates[index]
        }
        rows: list[tuple[int, ...]] = []
        if not any(not values for values in allowed.values()):
            connection.execute("DROP TABLE IF EXISTS semstruct_icn_keep")
            connection.execute("CREATE TEMP TABLE semstruct_icn_keep (node INTEGER NOT NULL, search_id INTEGER NOT NULL)")
            connection.executemany(
                "INSERT INTO semstruct_icn_keep (node, search_id) VALUES (?, ?)",
                [(index, value) for index, values in allowed.items() for value in values],
            )
            aliases = {index: f"n{index}" for index in range(len(nodes))}
            statement = (
                f"SELECT {', '.join(f'{aliases[index]}.{quote_ident('__search_id')}' for index in range(len(nodes)))} "
                f"FROM {quote_ident(nodes[0]['relation'])} AS {aliases[0]}"
            )
            for parent, child, holder, key in tree:
                foreign_key = schema.relations[nodes[holder]["relation"]].foreign_keys[key]
                other = child if holder == parent else parent
                condition = " AND ".join(
                    f"{aliases[holder]}.{quote_ident(column)} = {aliases[other]}.{quote_ident(referenced)}"
                    for column, referenced in zip(foreign_key.columns, foreign_key.ref_columns)
                )
                statement += f" JOIN {quote_ident(nodes[child]['relation'])} AS {aliases[child]} ON {condition}"
            filters = [
                f"{aliases[index]}.{quote_ident('__search_id')} IN (SELECT search_id FROM semstruct_icn_keep WHERE node = {index})"
                for index in allowed
            ]
            if filters:
                statement += " WHERE " + " AND ".join(filters)
            statement += " ORDER BY " + ", ".join(
                f"{aliases[index]}.{quote_ident('__search_id')}" for index in range(len(nodes))
            )
            rows = [tuple(int(value) for value in row) for row in connection.execute(statement)]
            connection.execute("DROP TABLE IF EXISTS semstruct_icn_keep")
        self.join_ms += (time.perf_counter() - started) * 1000
        self.direct_joins += 1
        return rows


def _resolve_edges(nodes: list[dict], edges, schema: Schema, graph: dict[str, set[str]]):
    """Join edges as (parent node, child node, node holding the key, key index).

    A network that names its keys uses them. Any other network takes its tree
    from the node order and, for each edge, the first key of the child that
    reaches the parent, or else the first key of the parent.
    """
    relations = [node["relation"] for node in nodes]
    if edges is not None:
        tree = []
        for parent, child, holder, key in edges:
            if max(parent, child, holder) >= len(nodes) or holder not in (parent, child):
                return None
            if schema.relations[relations[holder]].foreign_keys[key].ref_table != relations[child if holder == parent else parent]:
                return None
            tree.append((min(parent, child), max(parent, child), holder, key))
        if not _is_tree(tree, len(nodes)):
            return None
        return sorted(tree, key=lambda item: item[1])
    pairs = _tree_edges(relations, graph)
    if pairs is None:
        return None
    index = {}
    for position, relation in enumerate(relations):
        index.setdefault(relation, position)
    tree = []
    for parent, child in pairs:
        pair = _foreign_key(schema, child, parent)
        if pair is not None:
            holder = index[child]
            key = schema.relations[child].foreign_keys.index(pair)
        else:
            pair = _foreign_key(schema, parent, child)
            if pair is None:
                return None
            holder = index[parent]
            key = schema.relations[parent].foreign_keys.index(pair)
        tree.append((index[parent], index[child], holder, key))
    return sorted(tree, key=lambda item: item[1])


def _is_tree(tree: list[tuple], count: int) -> bool:
    if len(tree) != count - 1:
        return False
    reached = {tree[0][0]} if tree else set()
    while True:
        grown = set(reached)
        for parent, child, _holder, _key in tree:
            if parent in reached or child in reached:
                grown.update((parent, child))
        if grown == reached:
            break
        reached = grown
    return len(reached) == count


def _leaf(nodes, tree, subset) -> int:
    """The node to add last: a leaf of the restricted tree, the last one in order."""
    degree: dict[int, int] = {index: 0 for index in subset}
    for parent, child, _holder, _key in tree:
        if parent in subset and child in subset:
            degree[parent] += 1
            degree[child] += 1
    return max((index for index in subset if degree[index] <= 1), key=lambda index: (nodes[index]["relation"], index))


def _neighbor(added, rest, tree) -> int:
    for parent, child, _holder, _key in tree:
        if added == parent and child in rest:
            return child
        if added == child and parent in rest:
            return parent
    raise ValueError(f"node {added} is not connected to the stored prefix")


def _value_keywords(node: dict) -> tuple[str, ...]:
    return tuple(sorted(str(item["keyword"]) for item in node["keywords"] if item.get("role") == "value"))


def _relation_ids(connection, relation: str, keywords: tuple[str, ...], row_ids) -> list[int]:
    if not keywords:
        statement = f"SELECT {quote_ident('__search_id')} FROM {quote_ident(relation)} ORDER BY 1"
        return [int(row[0]) for row in connection.execute(statement)]
    shared: set[int] | None = None
    for keyword in keywords:
        hits = row_ids.get((relation, keyword), set())
        shared = set(hits) if shared is None else shared & hits
        if not shared:
            return []
    return sorted(shared or ())


def _extend_join(
    connection,
    schema,
    nodes,
    predicates,
    edge,
    neighbor_column: int,
    base_rows: list[tuple[int, ...]],
    added: int,
    row_ids,
) -> list[tuple[int, ...]]:
    """Join one more node to the stored rows of a prefix."""
    parent, child, holder, key = edge
    keywords = predicates[added]
    allowed = _relation_ids(connection, nodes[added]["relation"], keywords, row_ids) if keywords else None
    if allowed is not None and not allowed:
        return []
    connection.execute("DROP TABLE IF EXISTS semstruct_icn_partial")
    columns = ", ".join(f"c{index} INTEGER NOT NULL" for index in range(len(base_rows[0])))
    connection.execute(f"CREATE TEMP TABLE semstruct_icn_partial ({columns})")
    placeholders = ", ".join("?" for _ in base_rows[0])
    connection.executemany(f"INSERT INTO semstruct_icn_partial VALUES ({placeholders})", base_rows)
    connection.execute("DROP TABLE IF EXISTS semstruct_icn_keep")
    if allowed is not None:
        connection.execute("CREATE TEMP TABLE semstruct_icn_keep (search_id INTEGER NOT NULL)")
        connection.executemany(
            "INSERT INTO semstruct_icn_keep (search_id) VALUES (?)",
            ((value,) for value in allowed),
        )
    neighbor = child if added == parent else parent
    aliases = {neighbor: "boundary", added: "added"}
    foreign_key = schema.relations[nodes[holder]["relation"]].foreign_keys[key]
    other = child if holder == parent else parent
    condition = " AND ".join(
        f"{aliases[holder]}.{quote_ident(column)} = {aliases[other]}.{quote_ident(referenced)}"
        for column, referenced in zip(foreign_key.columns, foreign_key.ref_columns)
    )
    selected = ", ".join(f"partial.c{index}" for index in range(len(base_rows[0])))
    statement = (
        f"SELECT {selected}, added.{quote_ident('__search_id')} "
        f"FROM semstruct_icn_partial AS partial "
        f"JOIN {quote_ident(nodes[neighbor]['relation'])} AS boundary "
        f"ON boundary.{quote_ident('__search_id')} = partial.c{neighbor_column} "
        f"JOIN {quote_ident(nodes[added]['relation'])} AS added ON {condition}"
    )
    if allowed is not None:
        statement += f" WHERE added.{quote_ident('__search_id')} IN (SELECT search_id FROM semstruct_icn_keep)"
    order = ", ".join([f"partial.c{index}" for index in range(len(base_rows[0]))] + [f"added.{quote_ident('__search_id')}"])
    statement += f" ORDER BY {order}"
    rows = [tuple(int(value) for value in row) for row in connection.execute(statement)]
    connection.execute("DROP TABLE IF EXISTS semstruct_icn_partial")
    connection.execute("DROP TABLE IF EXISTS semstruct_icn_keep")
    return rows


def _tree_edges(relations: list[str], graph: dict[str, set[str]]) -> list[tuple[str, str]] | None:
    if not relations:
        return None
    seen = {relations[0]}
    edges = []
    for name in relations[1:]:
        parent = next((earlier for earlier in relations if earlier in seen and name in graph.get(earlier, ())), None)
        if parent is None:
            return None
        edges.append((parent, name))
        seen.add(name)
    return edges


def _foreign_key(schema: Schema, source: str, target: str):
    matches = [foreign_key for foreign_key in schema.relations[source].foreign_keys if foreign_key.ref_table == target]
    if not matches:
        return None
    matches.sort(key=lambda item: (item.columns, item.ref_columns))
    return matches[0]


def _metrics(dataset: str, queries: list[dict]) -> dict:
    labels = [[1 if answer["relevant"] else 0 for answer in query["answers"]] for query in queries]
    measured = retrieval_metrics(labels)
    scoring = [float(query["scoring_ms"]) for query in queries]
    sql = [float(query["sql_ms"]) for query in queries]
    precisions = []
    recalls = []
    f1_scores = []
    for query in queries:
        flags = [bool(answer["relevant"]) for answer in query["answers"]]
        precision, recall, f1 = answer_quality(flags, int(query.get("judged", 0)))
        precisions.append(precision)
        if recall is not None and f1 is not None:
            recalls.append(recall)
            f1_scores.append(f1)
    count = len(queries)
    means = {part: sum(float(query[part]) for query in queries) / count if count else 0.0 for part in TIMING_PARTS}
    return {
        "dataset": dataset,
        "topics": count,
        "top1": int(measured["top1"]),
        "mrr": measured["mrr"],
        "map": measured["map"],
        "recall": sum(recalls) / len(recalls) if recalls else 0.0,
        "precision": sum(precisions) / len(precisions) if precisions else 0.0,
        "f1": sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        "networks_scored": sum(int(query["networks_scored"]) for query in queries),
        "networks_evaluated": sum(int(query["networks_evaluated"]) for query in queries),
        "repeated_networks": sum(int(query.get("repeated_networks", 0)) for query in queries),
        "reached_k": sum(1 for query in queries if query.get("stop_reason") == "reached k"),
        "scoring_ms": sum(scoring) / count if count else 0.0,
        "sql_ms": sum(sql) / count if count else 0.0,
        **means,
        "query_ms": sum(float(query["query_ms"]) for query in queries) / count if count else 0.0,
    }


def _reciprocal(labels: list[int]) -> float:
    for rank, label in enumerate(labels, start=1):
        if label:
            return 1.0 / rank
    return 0.0


def _average_precision(labels: list[int]) -> float:
    relevant = sum(labels)
    if relevant == 0:
        return 0.0
    hits = 0
    total = 0.0
    for rank, label in enumerate(labels, start=1):
        if label:
            hits += 1
            total += hits / rank
    return total / relevant
