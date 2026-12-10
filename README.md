# Rankoon

**English** | [Русский](docs/README.ru.md)

**CPU-efficient multi-stage product search and ranking system.**

## Overview

Rankoon is a product search project for e-commerce, designed to run locally on a CPU. The main question is how much search quality can be gained from semantic retrieval and reranking without making search too slow or expensive to run.

The project currently has a BM25 baseline evaluated on Wayfair WANDS. It serves as a reference for further experiments.

## Project Goals

- Improve product search relevance and candidate recall over BM25.
- Compare search methods under the same evaluation conditions.
- Reduce the cost of neural inference on CPU and measure its impact on ranking quality.
- Keep experiments reproducible and build a search module that can be used with a local product catalog.

## Architecture

The current version uses lexical retrieval. Search results are evaluated against the relevance judgments provided by WANDS.

```mermaid
flowchart LR
    A[WANDS catalog] --> B[Data preparation]
    B --> C[Qdrant sparse index]
    Q[Search query] --> D[BM25 retrieval]
    C --> D
    D --> E[Ranked products]
    E --> F[Offline evaluation]
    G[Relevance judgments] --> F
    D --> H[Search timings]
```

This is a logical view of the baseline. Neural retrieval and reranking are not part of the current measured pipeline.

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python |
| Search | BM25, Qdrant, FastEmbed |
| Data processing | Polars, NumPy, Parquet |
| Development | uv, Docker Compose, pytest, Ruff |

The stack reflects the project design. The BM25 baseline is the only measured search configuration so far; exact dependencies and versions still need to be checked against the repository.

## Dataset

[Wayfair WANDS](https://github.com/wayfair/WANDS) is an English-language product search dataset based on a furniture and home goods catalog.

| | Count |
| --- | ---: |
| Products | 42,994 |
| Search queries | 480 |
| Relevance judgments | 233,448 |

WANDS uses three relevance labels: Exact, Partial and Irrelevant. The evaluation design maps them to 2, 1 and 0, respectively. A query-product pair without a judgment has unknown relevance.

The split is designed around query groups (approximately 60/20/20 for train, validation and test), with similar queries kept together. The current validation run contains 98 queries.

## Evaluation Methodology

Search quality is evaluated against WANDS relevance judgments. Recall is measured against known relevant products (Exact and Partial). Full-catalog retrieval and reranking of a judged candidate pool are treated as separate evaluation settings.

| Metric | What it measures |
| --- | --- |
| NDCG@10 | Ranking quality with graded relevance |
| Recall@100 | Share of known relevant products found in the top 100 |
| MRR@10 | How early the first qualifying relevant result appears |
| Judged@10 | Share of top-10 results with relevance judgments |
| p50 / p95 / p99 | Search latency percentiles |
| Sequential QPS | Queries per second based on sequential `search()` calls |

Validation is used to compare configurations. The held-out test split is reserved for final evaluation. Comparisons should use the same catalog, query split, evaluator, hardware and timing boundaries.

## Benchmark Results

### BM25 baseline - validation

| Metric | Result |
| --- | ---: |
| NDCG@10 | 0.6758 |
| Recall@100 | 0.3510 |
| MRR@10 | 0.8682 |
| Judged@10 | 0.7990 |
| p50 latency | 15.24 ms |
| p95 latency | 27.31 ms |
| p99 latency | 85.45 ms |
| Sequential QPS | 63.43 |

The run covers 98 validation queries and 294 timing measurements. Latency and QPS refer to `search()` calls, not HTTP requests under concurrent load. Memory usage has not been measured yet.

BM25 tends to place the first relevant result near the top, but recall is limited: the top 100 contains about 35% of the known relevant products. Improving candidate recall is a natural starting point for the next experiments.

The experiment configuration and summary are recorded at the following paths, according to the benchmark notes:

- `artifacts/experiments/bm25_baseline/config.json`
- `artifacts/experiments/bm25_baseline/summary.json`

## Getting Started

Reproducing the baseline involves preparing WANDS, starting a local Qdrant instance, building the BM25 index and running the evaluator on the validation split.

The exact installation and run commands will be documented after checking them in a clean environment.

## Project Structure

The recorded BM25 experiment artifacts are organized as follows:

```text
artifacts/
`-- experiments/
    `-- bm25_baseline/
        |-- config.json
        `-- summary.json
```

The full repository layout is not documented in this version.

## Roadmap

Rankoon will move beyond lexical search towards hybrid retrieval and multi-stage ranking, with an emphasis on efficient CPU inference and comparisons with other search systems. The longer-term goal is a self-hosted search module with an API and a simple interface for working with product catalogs.

## Known Limitations

- Only BM25 has been benchmarked so far. The benefits of neural retrieval and CPU optimization remain to be measured.
- WANDS has a small query set and incomplete relevance judgments. Results are specific to its English-language catalog.
- Current metrics are from validation; test-set results, memory usage and concurrent-load benchmarks are not available yet.
- The dataset revision, split seed, evaluator settings (including MRR relevance threshold and handling of unjudged results), and benchmark environment still need to be documented for independent reproduction.
- Rankoon is an experimental search module, not a production-ready service. No online user or business metrics have been evaluated.
