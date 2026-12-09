from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class EmbeddingModelSettings(BaseModel):
    provider: str
    name: str

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    benchmark_path: Path = Path("data/benchmarks/cuad.json")
    corpus_root: Path = Path("data/corpus")

    max_documents: int = 10
    num_queries: int = 1

    log_level: str = "INFO"
    log_to_file: bool = True
    log_dir: Path = Path("logs")
    log_format: Literal["text", "json"] = "text"
    service_name: str = "rag-pipeline"
    max_consecutive_query_failures: int = 5

    voyage_api_key: SecretStr | None = Field(default=None, repr=False)
    cohere_api_key: SecretStr | None = Field(default=None, repr=False)
    gemini_api_key: SecretStr | None = Field(default=None, repr=False)
    anthropic_api_key: SecretStr | None = Field(default=None, repr=False)

    use_fixed_document_subset: bool = True
    fixed_document_subdir: str = "cuad"

    chunking_scheme: str = "structure"
    fixed_chunk_size: int = 500
    fixed_chunk_overlap: int = 100
    structure_max_chunk_size: int = 800
    structure_chunk_overlap: int = 100

    top_k: int = 4
    min_hit_overlap_frac: float = 0.5

    use_chroma: bool = True
    chroma_dir: Path = Path("chroma_db")
    chroma_rebuild: bool = False
    chroma_add_batch: int = 500

    metadata_retrieval_enabled: bool = True
    metadata_query_separator: str = ";"
    metadata_method: str = "bm25"
    metadata_top_docs: int = 3
    metadata_min_score_ratio: float = 0.5
    metadata_header_chars: int = 1500
    metadata_filename_weight: int = 3

    models: list[EmbeddingModelSettings] = Field(
        default_factory=lambda: [
            EmbeddingModelSettings(provider="voyage", name="voyage-4-large"),
        ]
    )

    answer_preview_chars: int = 100

    rerank_enabled: bool = True
    rerank_provider: str = "voyage"
    rerank_model: str = "rerank-2.5"
    rerank_candidate_pool: int = 24
    rerank_max_chars_per_chunk: int = 650

    def get_api_key(self, provider: str) -> str | None:
        key = {
            "voyage": self.voyage_api_key,
            "cohere": self.cohere_api_key,
            "gemini": self.gemini_api_key,
            "anthropic": self.anthropic_api_key,
        }.get(provider)
        if key is None:
            return None
        value = key.get_secret_value().strip()
        return value or None

settings = Settings()