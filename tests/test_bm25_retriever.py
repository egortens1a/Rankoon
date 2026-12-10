from typing import Any
from unittest.mock import NonCallableMagicMock, call, create_autospec
from uuid import UUID

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException
from qdrant_client.http.models import QueryResponse

from rankoon.retrieval.bm25_encoder import BM25Encoder
from rankoon.retrieval.bm25_retriever import BM25Retriever
from rankoon.retrieval.collection import BM25_VECTOR_NAME

COLLECTION_NAME = "test_products"
QUERY = "wooden dining table"


@pytest.fixture
def client() -> NonCallableMagicMock:
    client = create_autospec(QdrantClient, instance=True, spec_set=True)
    client.query_points.return_value = QueryResponse(points=[])
    return client


@pytest.fixture
def encoder() -> NonCallableMagicMock:
    encoder = create_autospec(BM25Encoder, instance=True, spec_set=True)
    encoder.encode_query.return_value = models.SparseVector(
        indices=[11, 23, 42], values=[1.0, 1.0, 1.0]
    )
    return encoder


@pytest.fixture
def retriever(
    client: NonCallableMagicMock, encoder: NonCallableMagicMock
) -> BM25Retriever:
    return BM25Retriever(client, COLLECTION_NAME, encoder)


@pytest.mark.parametrize("options", [{}, {"top_k": 3}], ids=["default-k", "custom-k"])
def test_search_forwards_encoded_query_and_qdrant_options(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
    options: dict[str, int],
) -> None:
    retriever.search(QUERY, **options)

    encoder.encode_query.assert_called_once_with(QUERY)
    client.query_points.assert_called_once_with(
        collection_name=COLLECTION_NAME,
        query=encoder.encode_query.return_value,
        using=BM25_VECTOR_NAME,
        limit=options.get("top_k", 100),
        with_payload=False,
        with_vectors=False,
    )


def test_search_preserves_qdrant_order_and_scores(
    retriever: BM25Retriever, client: NonCallableMagicMock
) -> None:
    client.query_points.return_value = QueryResponse(
        points=[
            models.ScoredPoint(id=12, version=1, score=0.25),
            models.ScoredPoint(id=4, version=1, score=3.5),
            models.ScoredPoint(id=27, version=1, score=1.125),
        ]
    )

    assert retriever.search(QUERY, top_k=3) == [(12, 0.25), (4, 3.5), (27, 1.125)]


def test_search_returns_available_matches_when_fewer_than_top_k(
    retriever: BM25Retriever, client: NonCallableMagicMock
) -> None:
    client.query_points.return_value = QueryResponse(
        points=[models.ScoredPoint(id=12, version=1, score=3.5)]
    )

    assert retriever.search(QUERY, top_k=5) == [(12, 3.5)]


def test_search_returns_empty_list_when_qdrant_finds_no_matches(
    retriever: BM25Retriever, client: NonCallableMagicMock
) -> None:
    assert retriever.search(QUERY) == []
    client.query_points.assert_called_once()


@pytest.mark.parametrize("query", ["", " \t\n "], ids=["empty", "whitespace"])
def test_search_skips_qdrant_for_blank_queries(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
    query: str,
) -> None:
    encoder.encode_query.return_value = models.SparseVector(indices=[], values=[])

    assert retriever.search(query) == []
    client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "query", ["the and a", "oak shelf"], ids=["stopwords", "empty-vector"]
)
def test_search_skips_qdrant_when_encoder_returns_empty_vector(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
    query: str,
) -> None:
    encoder.encode_query.return_value = models.SparseVector(indices=[], values=[])

    assert retriever.search(query) == []
    encoder.encode_query.assert_called_once_with(query)
    client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 2.5, 2.0, "2", None, True],
    ids=["zero", "negative", "fractional", "float", "string", "none", "bool"],
)
def test_search_rejects_invalid_top_k(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
    top_k: Any,
) -> None:
    with pytest.raises(ValueError):
        retriever.search(QUERY, top_k=top_k)

    encoder.encode_query.assert_not_called()
    client.query_points.assert_not_called()


@pytest.mark.parametrize(
    "point_id",
    ["123", "00000000-0000-4000-8000-000000000001", UUID(int=123)],
    ids=["numeric-string", "uuid-string", "uuid-object"],
)
def test_search_rejects_non_integer_point_ids(
    retriever: BM25Retriever, client: NonCallableMagicMock, point_id: str | UUID
) -> None:
    # Keep numeric strings intact so the test exercises the retriever's validation.
    point = models.ScoredPoint.model_construct(id=point_id, version=1, score=3.5)
    client.query_points.return_value = QueryResponse(points=[point])

    with pytest.raises(ValueError):
        retriever.search(QUERY)


def test_search_propagates_encoder_error_without_querying_qdrant(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
) -> None:
    error = RuntimeError("encoding failed")
    encoder.encode_query.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        retriever.search(QUERY)

    assert caught.value is error
    client.query_points.assert_not_called()


def test_search_propagates_qdrant_error(
    retriever: BM25Retriever, client: NonCallableMagicMock
) -> None:
    error = ResponseHandlingException(ConnectionError("connection refused"))
    client.query_points.side_effect = error

    with pytest.raises(ResponseHandlingException) as caught:
        retriever.search(QUERY)

    assert caught.value is error


def test_search_reuses_dependencies_and_only_reads_from_qdrant(
    retriever: BM25Retriever,
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
) -> None:
    retriever.search(QUERY)
    retriever.search("office chair")

    assert encoder.method_calls == [
        call.encode_query(QUERY),
        call.encode_query("office chair"),
    ]
    assert [operation[0] for operation in client.method_calls] == [
        "query_points",
        "query_points",
    ]
