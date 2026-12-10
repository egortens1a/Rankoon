import hashlib
import json
from pathlib import Path
import logging

import fastembed
import polars as pl
from qdrant_client import QdrantClient

from rankoon.core.config import get_settings
from rankoon.core.logging import configure_logging
from rankoon.retrieval.bm25_encoder import BM25_MODEL_NAME, BM25Encoder
from rankoon.retrieval.collection import BM25_VECTOR_NAME
from rankoon.retrieval.document import build_product_documents
from rankoon.retrieval.indexing import index_bm25_catalog

logger = logging.getLogger(__name__)

def main() -> None:
    """Build and persist the BM25 product index."""
    settings = get_settings()

    metadata_indexing_path = Path(settings.processed_dir / "bm25_index.json")
    if metadata_indexing_path.exists():
        raise FileExistsError("metadata indexing already exists")

    logger.info("products.parquet loading")
    products = pl.read_parquet(settings.processed_dir / "products.parquet")
    documents = build_product_documents(products)
    logger.info("BM25Encoder uploading")
    encoder_bm25 = BM25Encoder(
        k1=settings.bm25_k1,
        b=settings.bm25_b,
        language=settings.bm25_language,
        cache_dir=settings.qdrant_models_default_cachedir,
    )
    statistics_index = {}

    logger.info("connecting to Qdrant")
    qdrant_client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
    )
    try:
        statistics_index = index_bm25_catalog(
            qdrant_client,
            settings.qdrant_products_collection_name,
            documents,
            encoder_bm25,
            batch_size=settings.indexing_batch_size,
        )
    finally:
        qdrant_client.close()

    products_sha256 = {}
    products_path = settings.processed_dir / "products.parquet"
    with products_path.open("rb") as source:
        products_sha256 = hashlib.file_digest(source, "sha256").hexdigest()

    metadata_indexing = {
        "schema_version": 1,
        "collection_name": settings.qdrant_products_collection_name,
        "products_sha256": products_sha256,
        "document_fields": [
            "product_name",
            "product_description",
        ],
        "fastembed_version": fastembed.__version__,
        "sparse": {
            "vector_name": BM25_VECTOR_NAME,
            "encoder": {
                "model_name": BM25_MODEL_NAME,
                "language": settings.bm25_language,
                "k1": settings.bm25_k1,
                "b": settings.bm25_b,
            },
            "batch_size": settings.indexing_batch_size,
            "statistics": statistics_index,
        },
    }
    logger.info("Saving indexing metadata")
    with open(metadata_indexing_path, mode="x+") as f:
        json.dump(metadata_indexing, f, indent=2)  # indent=2 форматирует json


if __name__ == "__main__":
    settings = get_settings()
    configure_logging(settings.logging_level)
    main()
