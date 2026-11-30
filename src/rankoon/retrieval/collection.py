import logging

from qdrant_client import QdrantClient, models

from rankoon.core.config import get_settings

BM25_VECTOR_NAME = "bm25"
logger = logging.getLogger(__name__)

def ensure_bm25_collection(
    client: QdrantClient,
    collection_name: str,
) -> None:
    """Ensure a compatible BM25 collection exists."""
    settings = get_settings()

    if not collection_name.strip():
        raise ValueError("collection_name should be not empty")

    if client.collection_exists(collection_name):
        logger.info("Checking existed collection: %s", collection_name)
        collection_info = client.get_collection(collection_name)
        params = collection_info.config.params
        sparse_vector_config = params.sparse_vectors
        if not isinstance(sparse_vector_config, dict):
            raise ValueError("sparse_vector_config not defined")
        if BM25_VECTOR_NAME not in sparse_vector_config:
            raise ValueError("sparse_vectors should be config BM25")
        if sparse_vector_config[BM25_VECTOR_NAME].modifier != models.Modifier.IDF:
            raise ValueError("modifier should be models.Modifier.IDF")
        if params.shard_number != settings.qdrant_shard_number:
            raise ValueError(
                f"params.shard_number mismatch (!= {settings.qdrant_shard_number})"
            )
        if params.replication_factor != settings.qdrant_replication_factor:
            raise ValueError(
                f"replication_factor mismatch (!={settings.qdrant_replication_factor})"
            )

    else:
        logger.info("Create new collection %s", collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config={},
            sparse_vectors_config={
                BM25_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF,
                    index=models.SparseIndexParams(
                        on_disk=False,
                    ),
                ),
            },
            shard_number=settings.qdrant_shard_number,
            replication_factor=settings.qdrant_replication_factor,
        )
