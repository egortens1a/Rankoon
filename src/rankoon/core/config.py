from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    logging_level: str = "INFO"
    
    base_path: Path

    qdrant_url: str = "http://localhost:6333"
    qdrant_shard_number: int = 1
    qdrant_replication_factor: int = 1
    qdrant_api_key: SecretStr

    qdrant_products_collection_name: str = "rankoon_products"

    bm25_k1: float = 1.2
    bm25_b: float = 0.75
    bm25_language: str = "english"
    indexing_batch_size: int = 256

    @computed_field  # type: ignore[prop-decorator]
    @property
    def experiments_dir(self) -> Path:
        return self.base_path / "artifacts" / "experiments"
    
    @computed_field  # type: ignore[prop-decorator]
    @property
    def qdrant_models_default_cachedir(self) -> Path:
        return self.base_path / "qdrant_cache" / "models"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def wands_data_dir(self) -> Path:
        return self.base_path / "data" / "raw" / "dataset"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def wands_annots_path(self) -> Path:
        return self.base_path / "data" / "annots" / "candidate_pairs.csv"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def processed_dir(self) -> Path:
        return self.base_path / "data" / "processed"

    @computed_field  # type: ignore[prop-decorator]
    @property
    def splits_dir(self) -> Path:
        return self.base_path / "data" / "splits"


@lru_cache
def get_settings(base_path: Path = ROOT) -> Settings:
    return Settings(base_path=base_path)  # type: ignore[call-arg]
