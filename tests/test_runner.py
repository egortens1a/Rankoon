from itertools import count
from math import isfinite
from types import SimpleNamespace
from unittest.mock import Mock, call

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from rankoon.evaluation import runner

QUERY_SCHEMA = {"query_id": pl.Int64, "query": pl.String}
TIMINGS_SCHEMA = {"query_id": pl.Int64, "repeat": pl.Int64, "latency_ms": pl.Float64}


@pytest.fixture
def queries() -> pl.DataFrame:
    return pl.DataFrame(
        [(20, "desk"), (10, "chair")], schema=QUERY_SCHEMA, orient="row"
    )


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Mock:
    clock = Mock(side_effect=count(start=12_000_000, step=1_000_000))
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter_ns=clock))
    return clock


@pytest.mark.parametrize("warmup_count", [0, 2, 5], ids=["none", "once", "cycles"])
def test_run_retrieval_separates_warmup_and_measures_repeats_in_sorted_order(
    queries: pl.DataFrame, clock: Mock, warmup_count: int
) -> None:
    queries = queries.with_columns(
        pl.Series("extra", [None, "ignored"], dtype=pl.String)
    )
    original = queries.clone()
    search = Mock(
        side_effect=[[(999, 9.0)]] * warmup_count
        + [[(83, 0.125), (12, 0.875)], [], [(13, 2.0)], [(14, 3.0)]]
    )
    clock.side_effect = [
        10_000_000,
        11_250_000,
        12_000_000,
        12_000_000,
        15_000_000,
        17_500_000,
        20_000_000,
        20_125_000,
    ]
    operations = Mock()
    operations.attach_mock(search, "search")
    operations.attach_mock(clock, "clock")

    rankings, timings = runner.run_retrieval(
        queries, search, top_k=7, warmup_count=warmup_count, repeats=2
    )

    warmup_order = ["chair", "desk", "chair", "desk", "chair"][:warmup_count]
    assert operations.mock_calls == [
        call.search(query, 7) for query in warmup_order
    ] + [
        operation
        for query in ["chair", "desk", "chair", "desk"]
        for operation in (call.clock(), call.search(query, 7), call.clock())
    ]
    assert search.call_count == warmup_count + queries.height * 2
    assert rankings == {10: [(83, 0.125), (12, 0.875)], 20: []}
    expected = pl.DataFrame(
        [(10, 0, 1.25), (20, 0, 0.0), (10, 1, 2.5), (20, 1, 0.125)],
        schema=TIMINGS_SCHEMA,
        orient="row",
    )
    assert_frame_equal(timings, expected, check_exact=True)
    assert all(isfinite(value) and value >= 0 for value in timings["latency_ms"])
    assert_frame_equal(queries, original, check_exact=True)


@pytest.mark.parametrize(
    ("options", "expected_warmup", "expected_repeats"),
    [({}, 20, 3), ({"warmup_count": 0, "repeats": 1}, 0, 1)],
    ids=["defaults", "single-repeat"],
)
def test_run_retrieval_keeps_empty_results_for_single_query(
    clock: Mock, options: dict[str, int], expected_warmup: int, expected_repeats: int
) -> None:
    queries = pl.DataFrame([(42, "lamp")], schema=QUERY_SCHEMA, orient="row")
    search = Mock(return_value=[])

    rankings, timings = runner.run_retrieval(queries, search, **options)

    assert rankings == {42: []}
    assert search.call_args_list == [call("lamp", 100)] * (
        expected_warmup + expected_repeats
    )
    assert clock.call_count == expected_repeats * 2
    expected = pl.DataFrame(
        [(42, repeat, 1.0) for repeat in range(expected_repeats)],
        schema=TIMINGS_SCHEMA,
        orient="row",
    )
    assert_frame_equal(timings, expected, check_exact=True)


@pytest.mark.parametrize(
    "rows",
    [[], [(20, "desk"), (20, "chair")], [(None, "desk")], [(20, None)]],
    ids=["empty", "duplicate-id", "null-id", "null-text"],
)
def test_run_retrieval_rejects_invalid_queries_without_searching(
    rows: list[tuple[int | None, str | None]],
) -> None:
    queries = pl.DataFrame(rows, schema=QUERY_SCHEMA, orient="row")
    search = Mock()

    with pytest.raises(ValueError):
        runner.run_retrieval(queries, search)

    search.assert_not_called()


@pytest.mark.parametrize("column", ["query_id", "query"])
def test_run_retrieval_propagates_missing_column_error_without_searching(
    queries: pl.DataFrame, column: str
) -> None:
    search = Mock()

    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=column):
        runner.run_retrieval(queries.drop(column), search)

    search.assert_not_called()


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("top_k", 0),
        ("top_k", -1),
        ("repeats", 0),
        ("repeats", -1),
        ("warmup_count", -1),
    ],
)
def test_run_retrieval_rejects_out_of_range_parameters_without_searching(
    queries: pl.DataFrame, parameter: str, value: int
) -> None:
    search = Mock()

    with pytest.raises(ValueError):
        runner.run_retrieval(queries, search, **{parameter: value})

    search.assert_not_called()


@pytest.mark.parametrize("parameter", ["top_k", "warmup_count", "repeats"])
@pytest.mark.parametrize(
    "value",
    [2.0, 1.5, "2", None, True, False],
    ids=["float", "fractional", "str", "none", "true", "false"],
)
def test_run_retrieval_rejects_non_integer_parameters_without_searching(
    queries: pl.DataFrame, parameter: str, value: object
) -> None:
    search = Mock()

    with pytest.raises(ValueError):
        runner.run_retrieval(queries, search, **{parameter: value})  # type: ignore[arg-type]

    search.assert_not_called()


@pytest.mark.parametrize("failure_index", [1, 3], ids=["warmup", "measurement"])
def test_run_retrieval_propagates_the_original_search_error_and_stops(
    queries: pl.DataFrame, clock: Mock, failure_index: int
) -> None:
    error = RuntimeError("search failed")
    search = Mock(side_effect=[[]] * failure_index + [error, []])

    with pytest.raises(RuntimeError) as raised:
        runner.run_retrieval(queries, search, top_k=7, warmup_count=2, repeats=2)

    assert raised.value is error
    expected_calls = [call("chair", 7), call("desk", 7)] * 3
    assert search.call_args_list == expected_calls[: failure_index + 1]


@pytest.mark.parametrize(
    ("latencies", "percentiles", "mean", "throughput"),
    [
        # Sorted order is [1, 3, 7, 20]. P90 interpolates 70% from 7 to 20.
        pytest.param(
            [3.0, 20.0, 1.0, 7.0],
            (5.0, 16.1, 18.05, 19.61),
            31 / 4,
            4000 / 31,
            id="unsorted",
        ),
        pytest.param(
            [8.0, 2.0, 2.0, 2.0, 8.0],
            (2.0, 8.0, 8.0, 8.0),
            22 / 5,
            5000 / 22,
            id="repeated",
        ),
        pytest.param(
            [0.0, 8.0, 0.0, 4.0],
            (2.0, 6.8, 7.4, 7.88),
            3.0,
            1000 / 3,
            id="zero-and-positive",
        ),
        pytest.param([2.5], (2.5, 2.5, 2.5, 2.5), 2.5, 400.0, id="single"),
        pytest.param([0.0, 0.0], (0.0, 0.0, 0.0, 0.0), 0.0, None, id="all-zero"),
    ],
)
def test_aggregate_latency_calculates_statistics(
    latencies: list[float],
    percentiles: tuple[float, float, float, float],
    mean: float,
    throughput: float | None,
) -> None:
    timings = pl.DataFrame({"latency_ms": latencies}, schema={"latency_ms": pl.Float64})
    p50, p90, p95, p99 = percentiles

    assert runner.aggregate_latency(timings) == {
        "num_measurements": len(latencies),
        "p50_latency_ms": pytest.approx(p50),
        "p90_latency_ms": pytest.approx(p90),
        "p95_latency_ms": pytest.approx(p95),
        "p99_latency_ms": pytest.approx(p99),
        "mean_latency_ms": pytest.approx(mean),
        "sequential_throughput_qps": (
            None if throughput is None else pytest.approx(throughput)
        ),
    }


def test_aggregate_latency_returns_none_metrics_for_empty_typed_input() -> None:
    assert runner.aggregate_latency(pl.DataFrame(schema=TIMINGS_SCHEMA)) == {
        "num_measurements": 0,
        "p50_latency_ms": None,
        "p90_latency_ms": None,
        "p95_latency_ms": None,
        "p99_latency_ms": None,
        "mean_latency_ms": None,
        "sequential_throughput_qps": None,
    }


def test_aggregate_latency_propagates_missing_column_error() -> None:
    timings = pl.DataFrame({"query_id": [10], "repeat": [0]})

    with pytest.raises(pl.exceptions.ColumnNotFoundError, match="latency_ms"):
        runner.aggregate_latency(timings)


def test_aggregate_latency_ignores_extra_columns_and_preserves_input() -> None:
    timings = pl.DataFrame(
        {
            "query_id": [20, 10],
            "repeat": [0, 0],
            "latency_ms": [9.0, 1.0],
            "note": [None, "x"],
        }
    )
    original = timings.clone()

    assert runner.aggregate_latency(timings) == {
        "num_measurements": 2,
        "p50_latency_ms": pytest.approx(5.0),
        "p90_latency_ms": pytest.approx(8.2),
        "p95_latency_ms": pytest.approx(8.6),
        "p99_latency_ms": pytest.approx(8.92),
        "mean_latency_ms": pytest.approx(5.0),
        "sequential_throughput_qps": pytest.approx(200.0),
    }
    assert_frame_equal(timings, original, check_exact=True)
