from collections.abc import Iterator
from contextlib import contextmanager
from math import log1p
from urllib.parse import urlsplit
from uuid import uuid4

import polars as pl
import pytest
from qdrant_client import QdrantClient, models

from rankoon.core.config import Settings, get_settings
from rankoon.retrieval.bm25_encoder import BM25Encoder
from rankoon.retrieval.bm25_retriever import BM25Retriever
from rankoon.retrieval.document import build_product_documents
from rankoon.retrieval.indexing import index_bm25_catalog

pytestmark = pytest.mark.integration

K1 = 1.2
B = 0.75
LANGUAGE = "english"
VECTOR_NAME = "bm25"
BATCH_SIZE = 2
AVG_LEN = 3.0
SCORE_REL_TOL = 1e-5
SCORE_ABS_TOL = 1e-7
DOCUMENT_TOKENS = {
    101: ("chair", "chair", "oak"),
    102: ("chair", "oak"),
    103: ("table", "oak", "lamp", "desk"),
}


@contextmanager
def connect_qdrant(settings: Settings) -> Iterator[QdrantClient]:
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key.get_secret_value() or None,
        timeout=5,
        check_compatibility=False,
    )
    try:
        yield client
    finally:
        client.close()


@pytest.fixture(scope="module")
def qdrant_settings() -> Settings:
    settings = get_settings()
    url = urlsplit(settings.qdrant_url)
    if url.scheme not in {"http", "https"} or url.hostname not in {
        "localhost",
        "127.0.0.1",
        "::1",
    }:
        pytest.fail("QDRANT_URL must point to the local Compose Qdrant server.")
    if settings.qdrant_shard_number != 1:
        pytest.fail("Set QDRANT_SHARD_NUMBER=1 for the BM25 IDF checks.")
    try:
        with connect_qdrant(settings) as client:
            client.info()
    except Exception as error:
        pytest.fail(
            f"Compose Qdrant is unavailable. Check docker-compose.yaml and the "
            f"project Qdrant settings. {type(error).__name__}: {error}",
            pytrace=False,
        )
    return settings


@pytest.fixture
def client(qdrant_settings: Settings) -> Iterator[QdrantClient]:
    with connect_qdrant(qdrant_settings) as client:
        yield client


@pytest.fixture
def collection_name(client: QdrantClient, qdrant_settings: Settings) -> Iterator[str]:
    name = f"test_bm25_{uuid4().hex}"
    if name in {
        qdrant_settings.qdrant_products_collection_name
    } or client.collection_exists(collection_name=name):
        pytest.fail(f"Refusing to use the existing collection name {name}.")

    try:
        yield name
    finally:
        if client.collection_exists(collection_name=name):
            assert client.delete_collection(collection_name=name)


@pytest.fixture
def documents() -> pl.DataFrame:
    products = pl.DataFrame(
        {
            "product_id": [101, 102, 103],
            "product_name": ["chair", "chair", "table"],
            "product_description": ["chair oak", "oak", "oak lamp desk"],
        }
    )
    return build_product_documents(products)


def new_encoder(settings: Settings) -> BM25Encoder:
    return BM25Encoder(
        k1=K1,
        b=B,
        language=LANGUAGE,
        cache_dir=settings.qdrant_models_default_cachedir,
    )


@pytest.fixture
def encoder(qdrant_settings: Settings) -> BM25Encoder:
    return new_encoder(qdrant_settings)


@pytest.fixture
def index_statistics(
    client: QdrantClient,
    collection_name: str,
    documents: pl.DataFrame,
    encoder: BM25Encoder,
) -> dict[str, int | float]:
    return index_bm25_catalog(client, collection_name, documents, encoder, BATCH_SIZE)


@pytest.fixture
def retriever(
    client: QdrantClient,
    collection_name: str,
    encoder: BM25Encoder,
    index_statistics: dict[str, int | float],
) -> BM25Retriever:
    return BM25Retriever(client, collection_name, encoder)


def read_points(
    client: QdrantClient, collection_name: str
) -> dict[models.ExtendedPointId, models.Record]:
    points, next_offset = client.scroll(
        collection_name=collection_name, limit=10, with_payload=True, with_vectors=True
    )
    assert next_offset is None
    return {point.id: point for point in points}


def expected_bm25_scores(query: str) -> dict[int, float]:
    scores: dict[int, float] = {}
    document_count = len(DOCUMENT_TOKENS)
    for term in query.split():
        document_frequency = sum(term in tokens for tokens in DOCUMENT_TOKENS.values())
        idf = log1p(
            (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        for product_id, tokens in DOCUMENT_TOKENS.items():
            term_frequency = tokens.count(term)
            if term_frequency:
                length_norm = 1 - B + B * len(tokens) / AVG_LEN
                score = (
                    idf
                    * term_frequency
                    * (K1 + 1)
                    / (term_frequency + K1 * length_norm)
                )
                scores[product_id] = scores.get(product_id, 0.0) + score
    return scores


def assert_same_ranking(
    actual: list[tuple[int, float]], expected: list[tuple[int, float]]
) -> None:
    assert [product_id for product_id, _ in actual] == [
        product_id for product_id, _ in expected
    ]
    assert [score for _, score in actual] == pytest.approx(
        [score for _, score in expected], rel=SCORE_REL_TOL, abs=SCORE_ABS_TOL
    )


def test_indexing_creates_collection_and_stores_catalog(
    client: QdrantClient, collection_name: str, index_statistics: dict[str, int | float]
) -> None:
    assert client.collection_exists(collection_name=collection_name)
    params = client.get_collection(collection_name=collection_name).config.params
    assert params.shard_number == 1
    assert params.sparse_vectors is not None
    assert set(params.sparse_vectors) == {VECTOR_NAME}
    assert params.sparse_vectors[VECTOR_NAME].modifier == models.Modifier.IDF
    assert client.count(collection_name=collection_name, exact=True).count == 3
    assert index_statistics["num_documents"] == 3
    assert index_statistics["num_indexed"] == 3
    assert index_statistics["num_empty_vectors"] == 0
    assert index_statistics["num_batches"] == 2
    assert index_statistics["avg_len"] == pytest.approx(AVG_LEN)

    points = read_points(client, collection_name)
    assert set(points) == {101, 102, 103}
    for point in points.values():
        assert isinstance(point.vector, dict)
        vector = point.vector[VECTOR_NAME]
        assert isinstance(vector, models.SparseVector)
        assert vector.indices and vector.values


def test_single_term_returns_only_matching_products_in_score_order(
    retriever: BM25Retriever,
) -> None:
    results = retriever.search("chair")

    assert [product_id for product_id, _ in results] == [101, 102]
    first_score, second_score = (score for _, score in results)
    assert first_score > second_score > 0


@pytest.mark.parametrize("query", ["chair", "chair oak"])
def test_scores_match_classical_bm25_formula(
    retriever: BM25Retriever, query: str
) -> None:
    expected_scores = expected_bm25_scores(query)
    expected = sorted(expected_scores.items(), key=lambda item: item[1], reverse=True)

    assert_same_ranking(retriever.search(query), expected)


def test_top_k_limits_matching_products_without_padding(
    retriever: BM25Retriever,
) -> None:
    assert [product_id for product_id, _ in retriever.search("chair", top_k=1)] == [101]
    assert [product_id for product_id, _ in retriever.search("chair", top_k=10)] == [
        101,
        102,
    ]


@pytest.mark.parametrize(
    "query",
    ["CHAIR", "chairs", "chair chair chair"],
    ids=["case", "stemming", "repeated"],
)
def test_query_preprocessing_preserves_ranking_and_scores(
    retriever: BM25Retriever, query: str
) -> None:
    expected = retriever.search("chair")
    assert [product_id for product_id, _ in expected] == [101, 102]

    assert_same_ranking(retriever.search(query), expected)


@pytest.mark.parametrize(
    "query",
    ["", " \t\n ", "the and a", "xylophone"],
    ids=["empty", "blank", "stopwords", "unknown"],
)
def test_queries_without_matches_return_an_empty_result(
    retriever: BM25Retriever, query: str
) -> None:
    assert retriever.search(query) == []


def test_product_without_sparse_vector_is_stored_but_not_retrieved(
    client: QdrantClient, collection_name: str, encoder: BM25Encoder
) -> None:
    products = pl.DataFrame(
        {
            "product_id": [201, 202],
            "product_name": ["the", "chair"],
            "product_description": ["and a", "oak"],
        }
    )

    statistics = index_bm25_catalog(
        client, collection_name, build_product_documents(products), encoder, BATCH_SIZE
    )

    assert statistics["num_indexed"] == 2
    assert statistics["num_empty_vectors"] == 1
    points = read_points(client, collection_name)
    assert set(points) == {201, 202}
    assert points[201].vector in (None, {})
    results = BM25Retriever(client, collection_name, encoder).search("chair oak")
    assert [product_id for product_id, _ in results] == [202]


def test_reindexing_nonempty_collection_preserves_points_and_search(
    client: QdrantClient,
    collection_name: str,
    documents: pl.DataFrame,
    encoder: BM25Encoder,
    retriever: BM25Retriever,
) -> None:
    before = read_points(client, collection_name)
    expected = retriever.search("chair")
    assert set(before) == {101, 102, 103}
    assert [product_id for product_id, _ in expected] == [101, 102]
    changed_documents = documents.with_columns(pl.lit("lamp").alias("text"))

    with pytest.raises(ValueError, match="count points should be 0"):
        index_bm25_catalog(
            client, collection_name, changed_documents, encoder, BATCH_SIZE
        )

    assert read_points(client, collection_name) == before
    assert_same_ranking(retriever.search("chair"), expected)


def test_search_survives_client_reconnection_without_fitting_new_encoder(
    qdrant_settings: Settings, collection_name: str, documents: pl.DataFrame
) -> None:
    with connect_qdrant(qdrant_settings) as indexing_client:
        encoder = new_encoder(qdrant_settings)
        index_bm25_catalog(
            indexing_client, collection_name, documents, encoder, BATCH_SIZE
        )
        initial_results = BM25Retriever(
            indexing_client, collection_name, encoder
        ).search("chair oak")
    assert {product_id for product_id, _ in initial_results} == {101, 102, 103}

    with connect_qdrant(qdrant_settings) as reopened_client:
        query_encoder = new_encoder(qdrant_settings)
        assert query_encoder.avg_len is None
        retriever = BM25Retriever(reopened_client, collection_name, query_encoder)

        assert_same_ranking(retriever.search("chair oak"), initial_results)
        assert query_encoder.avg_len is None
