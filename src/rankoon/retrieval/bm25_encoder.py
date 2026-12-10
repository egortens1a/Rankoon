import math
from collections.abc import Iterable, Sequence
from pathlib import Path
import logging

from fastembed.common.utils import remove_non_alphanumeric
from fastembed.sparse.bm25 import Bm25
from qdrant_client import models

from rankoon.core.config import get_settings

BM25_MODEL_NAME = "Qdrant/bm25"
logger = logging.getLogger(__name__)

class BM25Encoder:
    def __init__(
        self,
        *,
        avg_len: float | None = None,
        k1: float = 1.2,
        b: float = 0.75,
        language: str = "english",
        cache_dir: Path | None = None,
    ) -> None:
        settings = get_settings()

        if avg_len is not None and (not math.isfinite(avg_len) or avg_len <= 0):
            raise ValueError("avg_len must be finite and positive")

        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 must be finite and non-negative")

        if not 0 <= b <= 1:
            raise ValueError("b must be between 0 and 1")

        self._embedder = Bm25(
            model_name=BM25_MODEL_NAME,
            k=k1,
            b=b,
            avg_len=avg_len
            or 42.0,  # использование энкодера все равно потребует fit(),
            # где будет задано нужное значение
            language=language,
            cache_dir=str(cache_dir or settings.qdrant_models_default_cachedir),
        )
        self._avg_len = avg_len

    def fit(self, texts: Iterable[str]) -> None:
        total_tokens = 0
        documents_count = 0
        logger.info("fitting BM25 encoder")
        for text in texts:
            normalized = remove_non_alphanumeric(text)
            tokens = self._embedder.tokenizer.tokenize(normalized)
            processed_tokens = self._embedder._stem(tokens)
            total_tokens += len(processed_tokens)
            documents_count += 1

        if documents_count == 0:
            raise ValueError("texts count = 0")
        if total_tokens == 0:
            raise ValueError("all texts len = 0")

        avg_len = total_tokens / documents_count
        self._embedder.avg_len = avg_len
        self._avg_len = avg_len
        logger.info("fitted avg_len=%d", avg_len)

    def encode_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 256,
    ) -> list[models.SparseVector]:
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        if self._avg_len is None:
            raise RuntimeError("BM25Encoder must be fitted before encoding documents")

        sparse_embeddings = self._embedder.embed(texts, batch_size=batch_size)
        return [
            models.SparseVector(
                indices=sparse_embedding.indices.tolist(),
                values=sparse_embedding.values.tolist(),
            )
            for sparse_embedding in sparse_embeddings
        ]

    def encode_query(
        self,
        query: str,
    ) -> models.SparseVector:
        sparse_query_embedding = next(iter(self._embedder.query_embed(query)))
        
        return models.SparseVector(
            indices=sparse_query_embedding.indices.tolist(),
            values=sparse_query_embedding.values.tolist(),
        )

    @property
    def avg_len(self) -> float | None:
        return self._avg_len
