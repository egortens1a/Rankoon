from collections.abc import Callable
import time
import logging
from tqdm import tqdm

import polars as pl


logger = logging.getLogger(__name__)
TIMINGS_SCHEMA = {
    "query_id": pl.Int64,
    "repeat": pl.Int64,
    "latency_ms": pl.Float64,
}

def run_retrieval(
    queries: pl.DataFrame,
    search: Callable[[str, int], list[tuple[int, float]]],
    top_k: int = 100,
    warmup_count: int = 20,
    repeats: int = 3,
) -> tuple[dict[int, list[tuple[int, float]]], pl.DataFrame]:
    """Run retrieval and collect rankings and latency measurements."""
    queries = queries.select("query_id", "query").sort("query_id")
    
    if queries.is_empty():
        raise ValueError("queries is empty")
    if queries.get_column("query_id").is_duplicated().any():
        raise ValueError("query_id should be unique")
    if any(queries.null_count().row(0)):
        raise ValueError("query_id or query should be not null")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k should be positive integer")
    if type(warmup_count) is not int or warmup_count < 0:
        raise ValueError("warmup_count should be integer >= 0")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats should be positive integer")
    
    
    logger.info("Warmup retrieval")
    query_texts = queries.get_column("query").to_list()
    for i in tqdm(range(warmup_count), desc='warmup', total=warmup_count):
        search(query_texts[i % len(query_texts)], top_k)
    
    logger.info("Start searching...")
    latency = []
    answers = dict()
    for repeat in range(repeats):
        for query_id, query in tqdm(queries.select("query_id", "query").iter_rows(), 
                                    desc=f'searching. repeat {repeat}', total=queries.height):
            start = time.perf_counter_ns()
            results = search(query, top_k)
            end = time.perf_counter_ns()
            latency_ms = (end - start) / 1_000_000
            latency.append({
                "query_id": query_id,
                "repeat": repeat,
                "latency_ms": latency_ms
            })
            if repeat == 0:
                answers[query_id] = results
            
    return answers, pl.DataFrame(latency, schema=TIMINGS_SCHEMA)

        
def aggregate_latency(
    timings: pl.DataFrame,
) -> dict[str, int | float | None]:
    stats = timings.select(
        pl.len().alias("num_measurements"),
        pl.col("latency_ms").median().alias("p50_latency_ms"),
        pl.col("latency_ms").quantile(0.90, interpolation="linear").alias("p90_latency_ms"),
        pl.col("latency_ms").quantile(0.95, interpolation="linear").alias("p95_latency_ms"),
        pl.col("latency_ms").quantile(0.99, interpolation="linear").alias("p99_latency_ms"),
        pl.col("latency_ms").mean().alias("mean_latency_ms"),
    ).row(0, named=True)

    mean_latency = stats["mean_latency_ms"]
    stats["sequential_throughput_qps"] = (
        1000 / mean_latency if mean_latency else None
    )

    return stats