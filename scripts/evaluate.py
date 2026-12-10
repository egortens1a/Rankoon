import logging
import json
from pathlib import Path
import os

from qdrant_client import QdrantClient
import polars as pl

from rankoon.core.logging import configure_logging
from rankoon.core.config import get_settings
from rankoon.evaluation.runner import run_retrieval, aggregate_latency
from rankoon.evaluation.evaluator import evaluate_queries, aggregate_metrics
from rankoon.evaluation.dataset import load_evaluation_split
from rankoon.retrieval.bm25_retriever import BM25Retriever
from rankoon.retrieval.bm25_encoder import BM25Encoder, BM25_MODEL_NAME


logger = logging.getLogger(__name__)


def main():
    top_k = 100
    warmup_count = 20
    repeats = 3
    settings = get_settings()
    
    logger.info("Loading data")
    queries_val, judgments_val = load_evaluation_split(
        settings.processed_dir,
        settings.splits_dir / "query_splits.csv",
        split="val",
    )
    logger.info("Creating BM25 encoder")
    encoder = BM25Encoder(
        k1=settings.bm25_k1,
        b=settings.bm25_b,
        language=settings.bm25_language,
        cache_dir=settings.qdrant_models_default_cachedir,
    ) # для поиска не надо обучать, просто используем готовый
    
    logger.info("Connecting Qdrant")
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
    )

    try:
        logger.info("Creating retriever")
        retriever = BM25Retriever(
            client,
            settings.qdrant_products_collection_name,
            encoder=encoder,
        )
        logger.info("Starting runner")
        rankings, latency = run_retrieval(
            queries_val,
            retriever.search,
            top_k=top_k,
            warmup_count=warmup_count,
            repeats=repeats,
        )
    finally:
        logger.info("Closing client Qdrant")
        client.close()
        
        
    rankings_without_score = {
        query_id: [product_id for product_id, _ in results]
        for query_id, results in rankings.items()
    }
    logger.info("Evaluating queries")
    per_query = evaluate_queries(
        rankings=rankings_without_score,
        judgments=judgments_val,
        query_ids=queries_val.get_column("query_id").to_list()
    )
    logger.info("aggregating metrics and latency")
    summary = aggregate_metrics(per_query) | aggregate_latency(latency)
    
    rankings_df = pl.DataFrame(
        [
            {
                "query_id": query_id,
                "product_id": product_id,
                "rank": rank,
                "score": score,
            }
            for query_id, results in rankings.items()
            for rank, (product_id, score) in enumerate(results, start=1)
        ],
        schema={
            "query_id": pl.Int64,
            "product_id": pl.Int64,
            "rank": pl.Int64,
            "score": pl.Float64,
        },
    )
    
    config = {
        "qdrant_url": settings.qdrant_url,
        "qdrant_products_collection_name": settings.qdrant_products_collection_name,
        "bm25_k1": settings.bm25_k1,
        "bm25_b": settings.bm25_b,
        "bm25_language": settings.bm25_language,
        "indexing_batch_size": settings.indexing_batch_size,
        "top_k": top_k,
        "warmup_count": warmup_count,
        "repeats": repeats,
        "num_queries": len(queries_val),
        "split": "val",
        "retriever": BM25_MODEL_NAME,
        "evaluation_mode": "full_catalog",
    }
    experiment_dir = settings.experiments_dir / "bm25_baseline"
    experiment_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("Saving results into %s", experiment_dir)
    with (experiment_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=4)

    with (experiment_dir / "config.json").open("w") as f:
        json.dump(config, f, indent=4)

    rankings_df.write_parquet(experiment_dir / "rankings.parquet")
    per_query.write_parquet(experiment_dir / "per_query.parquet")
    latency.write_parquet(experiment_dir / "timings.parquet")    


if __name__ == "__main__":
    settings = get_settings()
    configure_logging(settings.logging_level)
    main()