from qdrant_client import QdrantClient

from rankoon.retrieval.bm25_encoder import BM25Encoder
from rankoon.retrieval.collection import BM25_VECTOR_NAME


class BM25Retriever:
    def __init__(
        self,
        client: QdrantClient,
        collection_name: str,
        encoder: BM25Encoder,
    ) -> None:
        self._client = client
        self._encoder = encoder
        self._collection_name = collection_name

    def search(
        self,
        query: str,
        top_k: int = 100,
    ) -> list[tuple[int, float]]:
        if type(top_k) is not int or top_k <= 0:
            raise ValueError("top_k should be positive integer")

        sparse_vector = self._encoder.encode_query(query)
        if not sparse_vector.values:
            return []

        response = self._client.query_points(
            collection_name=self._collection_name,
            query=sparse_vector,
            using=BM25_VECTOR_NAME,
            limit=top_k,
            with_payload=False,
            with_vectors=False,
        )
        result = []
        for point in response.points:
            if type(point.id) is not int:
                raise ValueError("point.id type should be int")
            result.append((int(point.id), point.score))

        return result
