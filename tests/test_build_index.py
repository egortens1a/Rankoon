import hashlib
import json
from collections.abc import Callable, Iterator
from importlib.metadata import version
from inspect import signature
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import create_autospec

import polars as pl
import pytest
import qdrant_client
from polars.testing import assert_frame_equal
from pydantic import SecretStr

from rankoon.core import config
from rankoon.retrieval import bm25_encoder, document, indexing
from rankoon.retrieval.document import build_product_documents

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "build_index.py"
PREPARATION_METADATA = b'{"dataset": "test", "schema_version": 1}\n'
INDEX_METADATA_NAME = "bm25_index.json"
INDEX_STATISTICS = {
    "num_documents": 3,
    "num_indexed": 3,
    "num_empty_vectors": 1,
    "num_batches": 2,
    "avg_len": 3.25,
    "elapsed_seconds": 0.125,
}


@pytest.fixture
def work_dir() -> Iterator[Path]:
    with TemporaryDirectory(dir=ROOT, prefix=".pytest-build-index-") as directory:
        yield Path(directory)


@pytest.fixture
def settings(work_dir: Path) -> config.Settings:
    settings = config.Settings(
        base_path=work_dir,
        qdrant_url="http://127.0.0.1:7333",
        qdrant_api_key=SecretStr("unit-test-api-key"),
        qdrant_products_collection_name="custom_products",
        bm25_k1=1.9,
        bm25_b=0.25,
        bm25_language="german",
        indexing_batch_size=2,
        _env_file=None,
    )
    settings.processed_dir.mkdir(parents=True)
    (settings.processed_dir / "metadata.json").write_bytes(PREPARATION_METADATA)
    return settings


@pytest.fixture
def catalog(settings: config.Settings) -> pl.DataFrame:
    products = pl.DataFrame(
        {
            "product_id": [303, 101, 202],
            "product_name": ["Lamp", "Chair", "Desk"],
            "product_description": ["Brass", None, "Oak"],
            "product_class": ["Lighting", "Furniture", "Furniture"],
        }
    )
    products.write_parquet(settings.processed_dir / "products.parquet")
    return products


@pytest.fixture
def documents() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "product_id": [101, 202, 303],
            "text": ["chair document", "desk document", "lamp document"],
        }
    )


@pytest.fixture
def collaborators(
    monkeypatch: pytest.MonkeyPatch, settings: config.Settings, documents: pl.DataFrame
) -> Iterator[SimpleNamespace]:
    mocks = SimpleNamespace(
        get_settings=create_autospec(
            config.get_settings, spec_set=True, return_value=settings
        ),
        build_documents=create_autospec(
            document.build_product_documents, spec_set=True, return_value=documents
        ),
        encoder_factory=create_autospec(bm25_encoder.BM25Encoder, spec_set=True),
        client_factory=create_autospec(qdrant_client.QdrantClient, spec_set=True),
        index_catalog=create_autospec(
            indexing.index_bm25_catalog, spec_set=True, return_value=INDEX_STATISTICS
        ),
    )
    monkeypatch.setattr(config, "get_settings", mocks.get_settings)
    monkeypatch.setattr(document, "build_product_documents", mocks.build_documents)
    monkeypatch.setattr(bm25_encoder, "BM25Encoder", mocks.encoder_factory)
    monkeypatch.setattr(qdrant_client, "QdrantClient", mocks.client_factory)
    monkeypatch.setattr(indexing, "index_bm25_catalog", mocks.index_catalog)
    yield mocks
    mocks.client_factory.return_value.delete_collection.assert_not_called()
    mocks.client_factory.return_value.recreate_collection.assert_not_called()


@pytest.fixture
def main(collaborators: SimpleNamespace) -> Callable[[], None]:
    return run_path(str(SCRIPT_PATH), run_name="scripts.build_index")["main"]


@pytest.mark.parametrize("api_key", ["unit-test-api-key", ""], ids=["key", "no-key"])
def test_main_indexes_the_complete_catalog_with_configured_parameters(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    documents: pl.DataFrame,
    collaborators: SimpleNamespace,
    api_key: str,
) -> None:
    settings.qdrant_api_key = SecretStr(api_key)
    index_metadata = settings.processed_dir / INDEX_METADATA_NAME

    def record_index(*args, **kwargs) -> dict[str, int | float]:
        assert not index_metadata.exists()
        return INDEX_STATISTICS

    collaborators.index_catalog.side_effect = record_index

    main()

    collaborators.build_documents.assert_called_once()
    build_call = collaborators.build_documents.call_args
    build_args = signature(collaborators.build_documents).bind(
        *build_call.args, **build_call.kwargs
    )
    assert_frame_equal(build_args.arguments["products"], catalog)
    collaborators.encoder_factory.assert_called_once()
    encoder_options = collaborators.encoder_factory.call_args.kwargs
    assert encoder_options.get("k1") == settings.bm25_k1
    assert encoder_options.get("b") == settings.bm25_b
    assert encoder_options.get("cache_dir") == settings.qdrant_models_default_cachedir
    assert encoder_options.get("avg_len") is None
    collaborators.client_factory.assert_called_once_with(
        url=settings.qdrant_url, api_key=api_key or None
    )
    collaborators.index_catalog.assert_called_once()
    index_call = collaborators.index_catalog.call_args
    index_args = (
        signature(collaborators.index_catalog)
        .bind(*index_call.args, **index_call.kwargs)
        .arguments
    )
    assert index_args["client"] is collaborators.client_factory.return_value
    assert index_args["collection_name"] == settings.qdrant_products_collection_name
    assert_frame_equal(index_args["documents"], documents)
    assert index_args["encoder"] is collaborators.encoder_factory.return_value
    assert index_args["batch_size"] == settings.indexing_batch_size
    collaborators.client_factory.return_value.close.assert_called_once_with()
    assert index_metadata.is_file()


def test_main_writes_metadata_with_input_digest_parameters_and_statistics(
    main: Callable[[], None], settings: config.Settings, catalog: pl.DataFrame
) -> None:
    products_path = settings.processed_dir / "products.parquet"
    expected_digest = hashlib.sha256(products_path.read_bytes()).hexdigest()

    main()

    index_metadata = settings.processed_dir / INDEX_METADATA_NAME
    metadata = json.loads(index_metadata.read_text(encoding="utf-8"))
    assert {
        key: metadata[key]
        for key in (
            "schema_version",
            "collection_name",
            "products_sha256",
            "document_fields",
            "fastembed_version",
        )
    } == {
        "schema_version": 1,
        "collection_name": settings.qdrant_products_collection_name,
        "products_sha256": expected_digest,
        "document_fields": ["product_name", "product_description"],
        "fastembed_version": version("fastembed"),
    }
    sparse = metadata["sparse"]
    assert sparse["vector_name"] == "bm25"
    assert sparse["encoder"] == {
        "model_name": "Qdrant/bm25",
        "language": settings.bm25_language,
        "k1": settings.bm25_k1,
        "b": settings.bm25_b,
    }
    assert sparse["batch_size"] == settings.indexing_batch_size
    assert sparse["statistics"] == INDEX_STATISTICS
    assert type(metadata["schema_version"]) is int
    assert type(sparse["batch_size"]) is int
    assert type(sparse["encoder"]["k1"]) is float
    assert type(sparse["encoder"]["b"]) is float
    for name, value in INDEX_STATISTICS.items():
        assert type(sparse["statistics"][name]) is type(value)
    assert (
        settings.processed_dir / "metadata.json"
    ).read_bytes() == PREPARATION_METADATA


def test_main_rejects_existing_index_metadata_before_touching_collection(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    collaborators: SimpleNamespace,
) -> None:
    index_metadata = settings.processed_dir / INDEX_METADATA_NAME
    previous = b'{"collection_name": "previous-index"}\n'
    index_metadata.write_bytes(previous)

    with pytest.raises(FileExistsError):
        main()

    assert index_metadata.read_bytes() == previous
    assert (
        settings.processed_dir / "metadata.json"
    ).read_bytes() == PREPARATION_METADATA
    assert (settings.processed_dir / "products.parquet").is_file()
    collaborators.index_catalog.assert_not_called()
    client = collaborators.client_factory.return_value
    client.create_collection.assert_not_called()
    client.update_collection.assert_not_called()
    client.upsert.assert_not_called()


@pytest.mark.parametrize(
    ("catalog_bytes", "exception"),
    [(None, FileNotFoundError), (b"not a parquet file", pl.exceptions.ComputeError)],
    ids=["missing-catalog", "corrupt-parquet"],
)
def test_main_rejects_unreadable_catalog(
    main: Callable[[], None],
    settings: config.Settings,
    collaborators: SimpleNamespace,
    catalog_bytes: bytes | None,
    exception: type[Exception],
) -> None:
    if catalog_bytes is not None:
        (settings.processed_dir / "products.parquet").write_bytes(catalog_bytes)

    with pytest.raises(exception):
        main()

    collaborators.index_catalog.assert_not_called()
    assert not (settings.processed_dir / INDEX_METADATA_NAME).exists()


@pytest.mark.parametrize(
    "column", ["product_id", "product_name", "product_description"]
)
def test_main_propagates_missing_required_product_columns(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    collaborators: SimpleNamespace,
    column: str,
) -> None:
    catalog.drop(column).write_parquet(settings.processed_dir / "products.parquet")
    collaborators.build_documents.side_effect = build_product_documents

    with pytest.raises(pl.exceptions.ColumnNotFoundError, match=column):
        main()

    collaborators.index_catalog.assert_not_called()
    assert not (settings.processed_dir / INDEX_METADATA_NAME).exists()


@pytest.mark.parametrize(
    "operation", ["build_documents", "encoder_factory", "client_factory"]
)
def test_main_propagates_errors_before_indexing(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    collaborators: SimpleNamespace,
    operation: str,
) -> None:
    error = RuntimeError(f"{operation} failed")
    getattr(collaborators, operation).side_effect = error

    with pytest.raises(RuntimeError) as raised:
        main()

    assert raised.value is error
    collaborators.index_catalog.assert_not_called()
    assert not (settings.processed_dir / INDEX_METADATA_NAME).exists()


def test_main_propagates_indexing_error_and_closes_client(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    collaborators: SimpleNamespace,
) -> None:
    error = RuntimeError("Indexing failed")
    collaborators.index_catalog.side_effect = error

    with pytest.raises(RuntimeError) as raised:
        main()

    assert raised.value is error
    collaborators.client_factory.return_value.close.assert_called_once_with()
    assert not (settings.processed_dir / INDEX_METADATA_NAME).exists()


def test_main_propagates_metadata_save_error_and_closes_client(
    main: Callable[[], None],
    settings: config.Settings,
    catalog: pl.DataFrame,
    collaborators: SimpleNamespace,
) -> None:
    index_metadata = settings.processed_dir / INDEX_METADATA_NAME

    def block_metadata_path(*args, **kwargs) -> dict[str, int | float]:
        index_metadata.mkdir()
        return INDEX_STATISTICS

    collaborators.index_catalog.side_effect = block_metadata_path

    with pytest.raises(OSError):
        main()

    collaborators.index_catalog.assert_called_once()
    collaborators.client_factory.return_value.close.assert_called_once_with()


def test_importing_build_index_does_not_start_indexing(
    settings: config.Settings, collaborators: SimpleNamespace
) -> None:
    run_path(str(SCRIPT_PATH), run_name="scripts.build_index")

    collaborators.get_settings.assert_not_called()
    collaborators.build_documents.assert_not_called()
    collaborators.encoder_factory.assert_not_called()
    collaborators.client_factory.assert_not_called()
    collaborators.index_catalog.assert_not_called()
    assert not (settings.processed_dir / INDEX_METADATA_NAME).exists()
