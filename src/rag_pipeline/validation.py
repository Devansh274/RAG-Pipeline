import logging
logger = logging.getLogger(__name__)

from .config import settings

_KEY_FOR = {
    "voyage": "VOYAGE_API_KEY",
    "cohere": "COHERE_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}


def validate_config():
    problems = []
    if not settings.benchmark_path.is_file():
        problems.append(f"Benchmark file not found: {settings.benchmark_path.resolve()}")
    if not settings.corpus_root.is_dir():
        problems.append(f"Corpus folder not found: {settings.corpus_root.resolve()}")
    if settings.chunking_scheme not in ("fixed", "structure"):
        problems.append(
            "CHUNKING_SCHEME must be 'fixed' or 'structure', "
            f"got {settings.chunking_scheme!r}")
    if settings.metadata_method not in ("bm25", "embedding", "hybrid"):
        problems.append(
            "METADATA_METHOD must be bm25/embedding/hybrid, "
            f"got {settings.metadata_method!r}")
    if settings.top_k < 1:
        problems.append("TOP_K must be at least 1")

    for model in settings.models:
        p = model.provider
        if p not in ("voyage", "cohere", "local"):
            problems.append(f"Unknown embedding provider {p!r}")
        elif p in _KEY_FOR and not settings.get_api_key(p):
            problems.append(f"{_KEY_FOR[p]} is not set (needed for embeddings: {p})")

    if settings.rerank_enabled:
        if settings.rerank_provider not in ("voyage", "gemini", "anthropic"):
            problems.append(f"Unknown RERANK_PROVIDER {settings.rerank_provider!r}")
        elif not settings.get_api_key(settings.rerank_provider):
            problems.append(
                f"{_KEY_FOR[settings.rerank_provider]} is not set (needed for reranking)")
        if settings.rerank_candidate_pool < settings.top_k:
            problems.append(
                f"RERANK_CANDIDATE_POOL ({settings.rerank_candidate_pool}) must be "
                f">= TOP_K ({settings.top_k})")

    if problems:
        raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(problems))