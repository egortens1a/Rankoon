from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import NonCallableMagicMock, create_autospec

import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException

from rankoon.retrieval.collection import ensure_bm25_collection

COLLECTION_NAME = "test_products"


@pytest.fixture(autouse=True)
def mock_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "rankoon.retrieval.collection.get_settings",
        lambda: SimpleNamespace(
            qdrant_shard_number=1,
            qdrant_replication_factor=1,
        ),
    )


@pytest.fixture
def collection_params() -> models.CollectionParams:
    return models.CollectionParams(
        vectors={},
        sparse_vectors={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=models.SparseIndexParams(on_disk=False),
            )
        },
        shard_number=1,
        replication_factor=1,
    )


@pytest.fixture
def client(
    collection_params: models.CollectionParams,
) -> Iterator[NonCallableMagicMock]:
    client = create_autospec(QdrantClient, instance=True, spec_set=True)
    client.collection_exists.return_value = True
    client.get_collection.return_value = SimpleNamespace(
        config=SimpleNamespace(params=collection_params),
    )
    yield client
    client.delete_collection.assert_not_called()
    client.recreate_collection.assert_not_called()


def test_ensure_bm25_collection_creates_a_missing_collection(
    client: NonCallableMagicMock,
) -> None:
    client.collection_exists.return_value = False

    assert ensure_bm25_collection(client, COLLECTION_NAME) is None

    client.collection_exists.assert_called_once_with(COLLECTION_NAME)
    client.create_collection.assert_called_once_with(
        collection_name=COLLECTION_NAME,
        vectors_config={},
        sparse_vectors_config={
            "bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF,
                index=models.SparseIndexParams(on_disk=False),
            )
        },
        shard_number=1,
        replication_factor=1,
    )
    client.get_collection.assert_not_called()


def test_ensure_bm25_collection_does_not_create_again_on_second_call(
    client: NonCallableMagicMock,
) -> None:
    client.collection_exists.side_effect = [False, True]

    assert ensure_bm25_collection(client, COLLECTION_NAME) is None
    assert ensure_bm25_collection(client, COLLECTION_NAME) is None

    assert client.create_collection.call_count == 1
    client.get_collection.assert_called_once_with(COLLECTION_NAME)
    client.update_collection.assert_not_called()


@pytest.mark.parametrize(
    "sparse_vectors",
    [None, {"other": models.SparseVectorParams(modifier=models.Modifier.IDF)}],
    ids=["no-sparse-config", "bm25-missing"],
)
def test_ensure_bm25_collection_rejects_missing_bm25_vector(
    client: NonCallableMagicMock,
    collection_params: models.CollectionParams,
    sparse_vectors: dict[str, models.SparseVectorParams] | None,
) -> None:
    collection_params.sparse_vectors = sparse_vectors

    with pytest.raises(ValueError):
        ensure_bm25_collection(client, COLLECTION_NAME)

    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()


@pytest.mark.parametrize(
    "modifier", [None, models.Modifier.NONE], ids=["absent", "none"]
)
def test_ensure_bm25_collection_rejects_invalid_idf_modifier(
    client: NonCallableMagicMock,
    collection_params: models.CollectionParams,
    modifier: models.Modifier | None,
) -> None:
    collection_params.sparse_vectors = {
        "bm25": models.SparseVectorParams(modifier=modifier)
    }

    with pytest.raises(ValueError):
        ensure_bm25_collection(client, COLLECTION_NAME)

    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()


@pytest.mark.parametrize("parameter", ["shard_number", "replication_factor"])
def test_ensure_bm25_collection_rejects_incompatible_topology(
    client: NonCallableMagicMock,
    collection_params: models.CollectionParams,
    parameter: str,
) -> None:
    setattr(collection_params, parameter, 2)

    with pytest.raises(ValueError):
        ensure_bm25_collection(client, COLLECTION_NAME)

    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()


def test_ensure_bm25_collection_accepts_additional_vectors(
    client: NonCallableMagicMock, collection_params: models.CollectionParams
) -> None:
    collection_params.vectors = {
        "dense": models.VectorParams(size=8, distance=models.Distance.COSINE)
    }
    collection_params.sparse_vectors = {
        "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
        "other": models.SparseVectorParams(),
    }

    assert ensure_bm25_collection(client, COLLECTION_NAME) is None

    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()


def test_ensure_bm25_collection_accepts_on_disk_sparse_index(
    client: NonCallableMagicMock, collection_params: models.CollectionParams
) -> None:
    collection_params.sparse_vectors = {
        "bm25": models.SparseVectorParams(
            modifier=models.Modifier.IDF,
            index=models.SparseIndexParams(on_disk=True),
        )
    }

    assert ensure_bm25_collection(client, COLLECTION_NAME) is None

    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()


@pytest.mark.parametrize(
    "collection_name", ["", " \t\n "], ids=["empty", "whitespace-only"]
)
def test_ensure_bm25_collection_rejects_blank_names_before_using_client(
    client: NonCallableMagicMock, collection_name: str
) -> None:
    with pytest.raises(ValueError):
        ensure_bm25_collection(client, collection_name)

    assert client.mock_calls == []


@pytest.mark.parametrize(
    "operation", ["collection_exists", "get_collection", "create_collection"]
)
def test_ensure_bm25_collection_propagates_client_errors(
    client: NonCallableMagicMock, operation: str
) -> None:
    client.collection_exists.return_value = operation != "create_collection"
    error = ResponseHandlingException(ConnectionError("Qdrant unavailable"))
    getattr(client, operation).side_effect = error

    with pytest.raises(ResponseHandlingException) as raised:
        ensure_bm25_collection(client, COLLECTION_NAME)

    assert raised.value is error
