import numpy as np
import pytest

from semstruct.data.schema import schema_graph
from semstruct.networks import summary
from semstruct.networks.icn import _evaluate_query, _value_index
from tests.test_candidate_networks import _border_database


def test_bootstrap_interval_brackets_the_mean():
    scores = np.asarray([0.0, 0.5, 0.5, 1.0])
    block = summary.bootstrap_interval(scores, samples=2000, seed=1)
    assert block["mean"] == pytest.approx(0.5)
    assert block["low"] <= 0.5 <= block["high"]
    assert block["topics"] == 4
    again = summary.bootstrap_interval(scores, samples=2000, seed=1)
    assert again == block


def test_paired_difference_counts_better_and_worse_topics():
    left = np.asarray([1.0, 0.5, 0.0, 0.5])
    right = np.asarray([0.5, 0.5, 0.5, 0.0])
    block = summary.paired_difference(left, right, samples=2000, seed=1)
    assert block["difference"] == pytest.approx(0.125)
    assert block["better"] == 2
    assert block["worse"] == 1
    assert block["low"] <= 0.125 <= block["high"]
    with pytest.raises(ValueError):
        summary.paired_difference(left, right[:3])


def _results(labels: list[list[int]], judged: list[int], stop: list[str]) -> dict:
    return {
        "queries": [
            {
                "topic_id": str(index + 1),
                "networks_scored": 4,
                "networks_evaluated": index + 1,
                "judged": judged[index],
                "stop_reason": stop[index],
                "answers": [{"relevant": bool(label)} for label in row],
            }
            for index, row in enumerate(labels)
        ]
    }


def test_topic_rows_give_one_value_per_topic():
    rows = summary.topic_rows(_results([[1, 0], [0, 1], []], [2, 2, 1], ["reached k", "reached k", "no network left"]))
    assert [row["topic_id"] for row in rows] == ["1", "2", "3"]
    assert [row["top1"] for row in rows] == [1, 0, 0]
    assert [row["mrr"] for row in rows] == [1.0, 0.5, 0.0]
    assert [row["recall"] for row in rows] == [0.5, 0.5, 0.0]
    assert [row["stop_reason"] for row in rows][2] == "no network left"
    assert summary.values(rows, "networks_evaluated").sum() == 6


def test_the_four_time_parts_add_up_to_the_query_time(tmp_path):
    schema, connection = _border_database(tmp_path)
    document = __import__("json").loads(
        __import__("json").dumps(
            __import__("semstruct.networks.primary", fromlist=["generate_networks"]).generate_networks(
                connection, schema, [{"topic_id": "1", "query": "slovakia hungary"}]
            )
        )
    )
    query = document["queries"][0]
    cells, row_ids = _value_index(connection, schema, query["networks"], 80)
    cache = __import__("semstruct.networks.icn", fromlist=["_ScoreCache"])._ScoreCache()
    record, matches, networks, trace = _evaluate_query(
        query,
        None,
        0,
        schema,
        schema_graph(schema),
        connection,
        None,
        None,
        None,
        16,
        128,
        cells,
        row_ids,
        cache,
        tmp_path / "run.log",
        "test",
        2.5,
        10,
        "size",
        tmp_path,
    )
    connection.close()
    parts = sum(record[part] for part in ("index_ms", "model_ms", "other_ms", "tuple_set_ms", "join_ms"))
    assert parts == pytest.approx(record["query_ms"])
    assert record["index_ms"] == 2.5
    assert record["model_ms"] == 0.0
    assert record["stop_reason"] == "reached k" or record["stop_reason"] == "no network left"
    assert matches["matches"] == []
    assert all(network["rows"] is not None for network in networks["networks"])
    assert [item["position"] for item in trace["evaluated"]] == list(range(1, len(trace["evaluated"]) + 1))
