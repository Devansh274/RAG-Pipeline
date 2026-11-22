import os
import logging
logger = logging.getLogger(__name__)

from config import (BENCHMARK_PATH, CORPUS_ROOT, CHUNKING_SCHEME, METADATA_METHOD,
                    TOP_K, MODELS, RERANK_ENABLED, RERANK_PROVIDER,
                    RERANK_CANDIDATE_POOL)

_KEY_FOR = {"voyage": "VOYAGE_API_KEY", "cohere": "COHERE_API_KEY",
            "gemini": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def validate_config():
    problems = []
    if not BENCHMARK_PATH.is_file():
        problems.append(f"Benchmark file not found: {BENCHMARK_PATH.resolve()}")
    if not CORPUS_ROOT.is_dir():
        problems.append(f"Corpus folder not found: {CORPUS_ROOT.resolve()}")
    if CHUNKING_SCHEME not in ("fixed", "structure"):
        problems.append(f"CHUNKING_SCHEME must be 'fixed' or 'structure', got {CHUNKING_SCHEME!r}")
    if METADATA_METHOD not in ("bm25", "embedding", "hybrid"):
        problems.append(f"METADATA_METHOD must be bm25/embedding/hybrid, got {METADATA_METHOD!r}")
    if TOP_K < 1:
        problems.append("TOP_K must be at least 1")

    for m in MODELS:
        p = m["provider"]
        if p not in ("voyage", "cohere", "local"):
            problems.append(f"Unknown embedding provider {p!r}")
        elif p in _KEY_FOR and not os.environ.get(_KEY_FOR[p]):
            problems.append(f"{_KEY_FOR[p]} is not set (needed for embeddings: {p})")

    if RERANK_ENABLED:
        if RERANK_PROVIDER not in ("voyage", "gemini", "anthropic"):
            problems.append(f"Unknown RERANK_PROVIDER {RERANK_PROVIDER!r}")
        elif not os.environ.get(_KEY_FOR[RERANK_PROVIDER]):
            problems.append(f"{_KEY_FOR[RERANK_PROVIDER]} is not set (needed for reranking)")
        if RERANK_CANDIDATE_POOL < TOP_K:
            problems.append(f"RERANK_CANDIDATE_POOL ({RERANK_CANDIDATE_POOL}) must be >= TOP_K ({TOP_K})")

    if problems:
        raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(problems))