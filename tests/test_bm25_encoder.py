from collections.abc import Iterator
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import pytest
from qdrant_client import models

from rankoon.retrieval import bm25_encoder
from rankoon.retrieval.bm25_encoder import BM25Encoder

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def real_encoder() -> Iterator[BM25Encoder]:
    with TemporaryDirectory(dir=ROOT, prefix=".pytest-bm25-") as directory:
        model_dir = Path(directory)
        (model_dir / "english.txt").write_text("a\nand\nthe\n", encoding="utf-8")
        with patch.object(bm25_encoder.Bm25, "download_model", return_value=model_dir):
            yield BM25Encoder(avg_len=4.0, k1=2.0, b=0.5, cache_dir=model_dir)


@pytest.fixture
def model_factory(monkeypatch: pytest.MonkeyPatch) -> Mock:
    factory = Mock()
    factory.return_value.embed.return_value = []
    monkeypatch.setattr(bm25_encoder, "Bm25", factory)
    return factory


def test_bm25_fit_computes_average_after_removing_stopwords(
    real_encoder: BM25Encoder,
) -> None:
    real_encoder.fit(["the chair", "a lamp and a desk"])

    assert real_encoder.avg_len == pytest.approx(1.5)


def test_bm25_fit_counts_repeated_tokens(real_encoder: BM25Encoder) -> None:
    real_encoder.fit(["chair chair chair", "table"])

    assert real_encoder.avg_len == pytest.approx(2.0)


def test_bm25_fit_accepts_generator(real_encoder: BM25Encoder) -> None:
    texts = (text for text in ["chair", "lamp desk", "table stool chair"])

    real_encoder.fit(texts)

    assert real_encoder.avg_len == pytest.approx(2.0)


def test_bm25_fit_includes_zero_length_documents_in_average(
    real_encoder: BM25Encoder,
) -> None:
    real_encoder.fit(["chair lamp", "the and", ""])

    assert real_encoder.avg_len == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "texts",
    [[], ["", " \t\n"], ["the and a"]],
    ids=["no-documents", "blank", "stopwords-only"],
)
def test_bm25_fit_rejects_empty_corpus_or_zero_average(
    real_encoder: BM25Encoder, texts: list[str]
) -> None:
    with pytest.raises(ValueError):
        real_encoder.fit(texts)


@pytest.mark.parametrize(
    ("parameter", "value"),
    [
        ("k1", -0.1),
        ("k1", float("nan")),
        ("k1", float("inf")),
        ("b", -0.1),
        ("b", 1.1),
        ("b", float("nan")),
        ("avg_len", 0.0),
        ("avg_len", -0.1),
        ("avg_len", float("nan")),
        ("avg_len", float("inf")),
    ],
)
def test_bm25_rejects_invalid_encoder_parameters(
    model_factory: Mock, parameter: str, value: float
) -> None:
    with pytest.raises(ValueError):
        BM25Encoder(**{parameter: value})


@pytest.mark.parametrize(
    "batch_size", [0, -1, 1.5], ids=["zero", "negative", "fractional"]
)
def test_bm25_rejects_invalid_batch_size(
    model_factory: Mock, batch_size: int | float
) -> None:
    encoder = BM25Encoder(avg_len=4.0)

    with pytest.raises(ValueError):
        encoder.encode_documents(["chair"], batch_size=batch_size)


def test_bm25_returns_one_vector_per_document_in_input_order(
    real_encoder: BM25Encoder,
) -> None:
    texts = ["table", "", "chair", "lamp desk"]

    vectors = real_encoder.encode_documents(texts, batch_size=2)

    assert len(vectors) == len(texts)
    assert [set(vector.indices) for vector in vectors] == [
        set(real_encoder.encode_query(text).indices) for text in texts
    ]


def test_bm25_returns_valid_sparse_vectors(real_encoder: BM25Encoder) -> None:
    document = real_encoder.encode_documents(["chair chair table"])[0]
    query = real_encoder.encode_query("chair table")

    for vector in (document, query):
        assert isinstance(vector, models.SparseVector)
        assert len(vector.indices) == len(vector.values) == 2
        assert len(set(vector.indices)) == len(vector.indices)
        assert all(type(index) is int and index >= 0 for index in vector.indices)
        assert all(
            type(value) is float and isfinite(value) and value > 0
            for value in vector.values
        )


def test_bm25_query_uses_unit_weights_for_unique_terms(
    real_encoder: BM25Encoder,
) -> None:
    query = real_encoder.encode_query("CHAIR chair and table")

    assert len(set(query.indices)) == 2
    assert query.values == [1.0, 1.0]


def test_bm25_query_and_document_share_indices_for_common_terms(
    real_encoder: BM25Encoder,
) -> None:
    document = real_encoder.encode_documents(["Chairs and wooden tables"])[0]
    query = real_encoder.encode_query("TABLE chair")

    assert len(query.indices) == 2
    assert set(query.indices) < set(document.indices)


def test_bm25_encodes_blank_and_stopword_only_documents_as_empty_vectors(
    real_encoder: BM25Encoder,
) -> None:
    vectors = real_encoder.encode_documents(["", " \t\n", "the and a"], batch_size=2)

    assert len(vectors) == 3
    assert all(vector.indices == [] and vector.values == [] for vector in vectors)


@pytest.mark.parametrize(
    "query", ["", " \t\n", "the and a"], ids=["empty", "blank", "stopwords"]
)
def test_bm25_encodes_blank_and_stopword_only_queries_as_empty_vectors(
    real_encoder: BM25Encoder, query: str
) -> None:
    vector = real_encoder.encode_query(query)

    assert vector.indices == []
    assert vector.values == []


def test_bm25_document_weights_match_hand_calculation(
    real_encoder: BM25Encoder,
) -> None:
    texts = ["chair chair the table", "desk"]
    real_encoder.fit(texts)
    document = real_encoder.encode_documents(texts)[0]
    chair_index = real_encoder.encode_query("chair").indices[0]
    table_index = real_encoder.encode_query("table").indices[0]

    # After removing "the", doc_len = 3 and avg_len = 2. With k1 = 2 and b = 0.5,
    # the length penalty is 2 * (0.5 + 0.5 * 3 / 2) = 2.5.
    expected = {chair_index: 2 * 3 / (2 + 2.5), table_index: 3 / (1 + 2.5)}
    assert real_encoder.avg_len == pytest.approx(2.0)
    assert dict(zip(document.indices, document.values, strict=True)) == pytest.approx(
        expected
    )


def test_bm25_reuses_model_across_fit_and_encoding(
    real_encoder: BM25Encoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructor = Mock()
    monkeypatch.setattr(bm25_encoder, "Bm25", constructor)

    real_encoder.fit(["chair", "lamp desk"])
    real_encoder.encode_documents(["chair", "lamp desk"])
    real_encoder.encode_query("chair")
    real_encoder.fit(["table"])
    real_encoder.encode_query("table")

    constructor.assert_not_called()
