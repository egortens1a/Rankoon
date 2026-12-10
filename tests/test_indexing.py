from collections.abc import Iterable, Iterator
from unittest.mock import Mock, NonCallableMagicMock, call, create_autospec

import polars as pl
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rankoon.retrieval import indexing
from rankoon.retrieval.bm25_encoder import BM25Encoder
from rankoon.retrieval.indexing import index_bm25_catalog

COLLECTION_NAME = "test_products"
PRODUCT_IDS = [101, 102, 103, 104, 105]
TEXTS = ["oak chair", "oak table", "blue sofa", "metal stool", "desk lamp"]
DOCUMENT_SCHEMA = {"product_id": pl.Int64, "text": pl.String}


@pytest.fixture
def documents() -> pl.DataFrame:
    return pl.DataFrame(
        {"product_id": PRODUCT_IDS, "text": TEXTS, "extra": [None] * len(PRODUCT_IDS)}
    )


@pytest.fixture
def vectors() -> list[models.SparseVector]:
    return [
        models.SparseVector(indices=[index], values=[index / 10])
        for index in range(1, len(PRODUCT_IDS) + 1)
    ]


@pytest.fixture
def client() -> Iterator[NonCallableMagicMock]:
    client = create_autospec(QdrantClient, instance=True, spec_set=True)
    client.count.side_effect = [
        models.CountResult(count=0),
        models.CountResult(count=len(PRODUCT_IDS)),
    ]
    yield client
    client.delete_collection.assert_not_called()
    client.recreate_collection.assert_not_called()
    client.delete.assert_not_called()


@pytest.fixture
def encoder(vectors: list[models.SparseVector]) -> NonCallableMagicMock:
    encoder = create_autospec(BM25Encoder, instance=True, spec_set=True)
    encoder.avg_len = 99.0
    vector_by_text = dict(zip(TEXTS, vectors, strict=True))

    def encode(
        texts: Iterable[str], batch_size: int = 256
    ) -> list[models.SparseVector]:
        return [vector_by_text[text] for text in texts]

    def refit(texts: Iterable[str]) -> None:
        encoder.avg_len = 2.5

    encoder.fit.side_effect = refit
    encoder.encode_documents.side_effect = encode
    return encoder


@pytest.fixture(autouse=True)
def ensure_collection(monkeypatch: pytest.MonkeyPatch) -> Mock:
    ensure = create_autospec(indexing.ensure_bm25_collection, return_value=None)
    monkeypatch.setattr(indexing, "ensure_bm25_collection", ensure)
    return ensure.mock


def test_index_bm25_catalog_fits_full_catalog_and_writes_ordered_batches(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    ensure_collection: Mock,
    vectors: list[models.SparseVector],
) -> None:
    operations = Mock()
    operations.attach_mock(ensure_collection, "ensure")
    operations.attach_mock(client.count, "count_points")
    operations.attach_mock(encoder.fit, "fit")
    operations.attach_mock(encoder.encode_documents, "encode")
    operations.attach_mock(client.upsert, "upsert")
    fitted_texts = []

    def record_fit(texts: Iterable[str]) -> None:
        fitted_texts.extend(texts)
        encoder.avg_len = 2.5

    encoder.fit.side_effect = record_fit

    result = index_bm25_catalog(
        client, COLLECTION_NAME, documents, encoder, batch_size=2
    )

    assert [operation[0] for operation in operations.mock_calls] == [
        "ensure",
        "count_points",
        "fit",
        "encode",
        "upsert",
        "encode",
        "upsert",
        "encode",
        "upsert",
        "count_points",
    ]
    ensure_collection.assert_called_once_with(client, COLLECTION_NAME)
    assert fitted_texts == TEXTS
    encoder.fit.assert_called_once()
    encoder.encode_documents.assert_has_calls(
        [
            call(TEXTS[:2], batch_size=2),
            call(TEXTS[2:4], batch_size=2),
            call(TEXTS[4:], batch_size=2),
        ]
    )
    points = [
        models.PointStruct(id=product_id, vector={"bm25": vector})
        for product_id, vector in zip(PRODUCT_IDS, vectors, strict=True)
    ]
    client.upsert.assert_has_calls(
        [
            call(collection_name=COLLECTION_NAME, points=points[:2], wait=True),
            call(collection_name=COLLECTION_NAME, points=points[2:4], wait=True),
            call(collection_name=COLLECTION_NAME, points=points[4:], wait=True),
        ]
    )
    count = call(collection_name=COLLECTION_NAME, exact=True)
    client.count.assert_has_calls([count, count])

    assert set(result) == {
        "num_documents",
        "num_indexed",
        "num_empty_vectors",
        "num_batches",
        "avg_len",
        "elapsed_seconds",
    }
    expected_counts = {
        "num_documents": 5,
        "num_indexed": 5,
        "num_empty_vectors": 0,
        "num_batches": 3,
    }
    for name, expected in expected_counts.items():
        assert type(result[name]) is int
        assert result[name] == expected
    assert type(result["avg_len"]) is float
    assert result["avg_len"] == pytest.approx(2.5)
    assert type(result["elapsed_seconds"]) is float
    assert result["elapsed_seconds"] >= 0.0


def test_index_bm25_catalog_keeps_product_when_sparse_vector_is_empty(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    vectors: list[models.SparseVector],
) -> None:
    client.count.side_effect = [
        models.CountResult(count=0),
        models.CountResult(count=3),
    ]
    encoder.encode_documents.side_effect = None
    encoder.encode_documents.return_value = [
        vectors[0],
        models.SparseVector(indices=[], values=[]),
        vectors[2],
    ]

    result = index_bm25_catalog(
        client, COLLECTION_NAME, documents.head(3), encoder, batch_size=3
    )

    assert result["num_empty_vectors"] == 1
    assert result["num_indexed"] == 3
    client.upsert.assert_called_once_with(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(id=101, vector={"bm25": vectors[0]}),
            models.PointStruct(id=102, vector={}),
            models.PointStruct(id=103, vector={"bm25": vectors[2]}),
        ],
        wait=True,
    )


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(None, "chair")],
        [(101, None)],
        [(-1, "chair")],
        [(101, "chair"), (101, "table")],
    ],
    ids=["empty", "null-id", "null-text", "negative-id", "duplicate-id"],
)
def test_index_bm25_catalog_rejects_invalid_documents_before_using_services(
    client: NonCallableMagicMock,
    encoder: NonCallableMagicMock,
    ensure_collection: Mock,
    rows: list[tuple[int | None, str | None]],
) -> None:
    documents = pl.DataFrame(rows, schema=DOCUMENT_SCHEMA, orient="row")

    with pytest.raises(ValueError):
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder)

    ensure_collection.assert_not_called()
    assert client.mock_calls == []
    assert encoder.mock_calls == []


@pytest.mark.parametrize("column", ["product_id", "text"])
def test_index_bm25_catalog_requires_both_document_columns(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    ensure_collection: Mock,
    column: str,
) -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        index_bm25_catalog(client, COLLECTION_NAME, documents.drop(column), encoder)

    ensure_collection.assert_not_called()
    assert client.mock_calls == []
    assert encoder.mock_calls == []


@pytest.mark.parametrize("batch_size", [0, -1, 1.5, True])
def test_index_bm25_catalog_rejects_invalid_batch_size_before_using_services(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    ensure_collection: Mock,
    batch_size: int | float,
) -> None:
    with pytest.raises(ValueError):
        index_bm25_catalog(
            client, COLLECTION_NAME, documents, encoder, batch_size=batch_size
        )

    ensure_collection.assert_not_called()
    assert client.mock_calls == []
    assert encoder.mock_calls == []


def test_index_bm25_catalog_leaves_nonempty_collection_alone(
    client: NonCallableMagicMock, documents: pl.DataFrame, encoder: NonCallableMagicMock
) -> None:
    client.count.side_effect = None
    client.count.return_value = models.CountResult(count=1)

    with pytest.raises(ValueError):
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder, batch_size=2)

    client.count.assert_called_once_with(collection_name=COLLECTION_NAME, exact=True)
    client.upsert.assert_not_called()
    assert encoder.mock_calls == []


def test_index_bm25_catalog_stops_if_collection_is_incompatible(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    ensure_collection: Mock,
) -> None:
    error = ValueError("Incompatible BM25 collection")
    ensure_collection.side_effect = error

    with pytest.raises(ValueError) as raised:
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder)

    assert raised.value is error
    assert client.mock_calls == []
    assert encoder.mock_calls == []


@pytest.mark.parametrize("vector_count", [1, 3], ids=["too-few", "too-many"])
def test_index_bm25_catalog_rejects_vector_count_mismatch_before_upserting(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    vectors: list[models.SparseVector],
    vector_count: int,
) -> None:
    encoder.encode_documents.side_effect = None
    encoder.encode_documents.return_value = vectors[:vector_count]

    with pytest.raises(ValueError):
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder, batch_size=2)

    client.upsert.assert_not_called()


def test_index_bm25_catalog_rejects_wrong_final_point_count(
    client: NonCallableMagicMock, documents: pl.DataFrame, encoder: NonCallableMagicMock
) -> None:
    client.count.side_effect = [
        models.CountResult(count=0),
        models.CountResult(count=4),
    ]

    with pytest.raises(RuntimeError):
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder, batch_size=2)

    count = call(collection_name=COLLECTION_NAME, exact=True)
    assert client.count.call_count == 2
    client.count.assert_has_calls([count, count])
    assert client.upsert.call_count == 3


@pytest.mark.parametrize("operation", ["fit", "encode_documents"])
def test_index_bm25_catalog_propagates_encoder_errors(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    operation: str,
) -> None:
    error = RuntimeError("Encoder failed")
    getattr(encoder, operation).side_effect = error

    with pytest.raises(RuntimeError) as raised:
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder, batch_size=2)

    assert raised.value is error
    client.upsert.assert_not_called()


@pytest.mark.parametrize("operation", ["count", "upsert"])
def test_index_bm25_catalog_propagates_qdrant_errors(
    client: NonCallableMagicMock,
    documents: pl.DataFrame,
    encoder: NonCallableMagicMock,
    operation: str,
) -> None:
    error = ResponseHandlingException(ConnectionError("Qdrant unavailable"))
    getattr(client, operation).side_effect = error

    with pytest.raises(ResponseHandlingException) as raised:
        index_bm25_catalog(client, COLLECTION_NAME, documents, encoder, batch_size=2)

    assert raised.value is error
    if operation == "count":
        encoder.fit.assert_not_called()
        client.upsert.assert_not_called()
    else:
        encoder.encode_documents.assert_called_once()
        client.upsert.assert_called_once()
