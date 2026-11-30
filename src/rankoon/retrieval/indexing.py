import math
import time
from tqdm import tqdm
import logging

import polars as pl
from qdrant_client import QdrantClient, models

from rankoon.retrieval.bm25_encoder import BM25Encoder
from rankoon.retrieval.collection import BM25_VECTOR_NAME, ensure_bm25_collection


logger = logging.getLogger(__name__)

def index_bm25_catalog(
    client: QdrantClient,
    collection_name: str,
    documents: pl.DataFrame,
    encoder: BM25Encoder,
    batch_size: int = 256,
) -> dict[str, int | float]:
    """Build a BM25 index for the complete product catalog.
    documents:
    Column	    Type	Nullable
    product_id	Int64	Нет
    text	    String	Нет

    out dict (example)
    {
        "num_documents": 42994,
        "num_indexed": 42994,
        "num_empty_vectors": 0,
        "num_batches": 168,
        "avg_len": 45.7,
        "elapsed_seconds": 12.4,
    }
    """
    if documents.height == 0:
        raise ValueError("documents count = 0")
    if documents.select("product_id").is_duplicated().any():
        raise ValueError("product_id shoud be unique")
    if documents.get_column("product_id").has_nulls():
        raise ValueError("product_id should be not null")
    if (documents.get_column("product_id") < 0).any():
        raise ValueError("product_id should be integer >= 0")
    if documents.get_column("text").has_nulls():
        raise ValueError("text should be not null")
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    start = time.perf_counter()

    ensure_bm25_collection(client, collection_name)
    if client.count(collection_name=collection_name, exact=True).count != 0:
        raise ValueError("count points should be 0 before first upsert")

    encoder.fit(documents.get_column("text"))
    avg_len = encoder.avg_len
    if avg_len is None:
        raise RuntimeError("Encoder did not compute avg_len")

    logger.info("Start indexing...")
    num_empty_vectors = 0
    for batch in tqdm(documents.iter_slices(n_rows=batch_size), 
                      desc="Upserting points", 
                      total=math.ceil(documents.height / batch_size)):
        texts = batch.get_column("text").to_list()
        product_ids = batch.get_column("product_id").to_list()
        sparse_vectors = encoder.encode_documents(texts, batch_size=batch_size)

        if len(sparse_vectors) != len(product_ids):
            raise ValueError("vectors count != products")

        num_empty_vectors += sum(not sp_vec.values for sp_vec in sparse_vectors)

        points = [
            models.PointStruct(
                id=product_id,
                vector={BM25_VECTOR_NAME: sparse_vector}
                if sparse_vector.values
                else {},
            )
            for product_id, sparse_vector in zip(product_ids, sparse_vectors)
        ]

        client.upsert(collection_name=collection_name, points=points, wait=True)
        # wait позволяет дождаться применения операции
        # сервером перед продолжением работы

    count_indexed = client.count(
        collection_name=collection_name,
        exact=True,
    ).count

    if count_indexed != documents.height:
        raise RuntimeError("count upserted docs != docs")

    return {
        "num_documents": documents.height,
        "num_indexed": count_indexed,
        "num_empty_vectors": num_empty_vectors,
        "num_batches": math.ceil(documents.height / batch_size),
        "avg_len": avg_len,
        "elapsed_seconds": time.perf_counter() - start,
    }
