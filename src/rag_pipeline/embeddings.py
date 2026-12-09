import re
import time
import logging
logger = logging.getLogger(__name__)

import numpy as np
from langchain_core.embeddings import Embeddings

from .config import settings

_voyage_client = None
_cohere_client = None
_local_models = {}
_anthropic_client = None
_gemini_client = None

def _get_voyage_client():
    global _voyage_client
    if _voyage_client is None:
        import voyageai
        api_key = settings.get_api_key("voyage")
        if not api_key:
            raise RuntimeError("Set the VOYAGE_API_KEY in .env or the environment.")
        _voyage_client = voyageai.Client(api_key=api_key)
    return _voyage_client

def _get_cohere_client():
    global _cohere_client
    if _cohere_client is None:
        import cohere
        api_key = settings.get_api_key("cohere")
        if not api_key:
            raise RuntimeError("Set the COHERE_API_KEY in .env or the environment.")
        _cohere_client = cohere.ClientV2(api_key=api_key)
    return _cohere_client

def _get_local_model(name):
    if name not in _local_models:
        from sentence_transformers import SentenceTransformer
        _local_models[name] = SentenceTransformer(name, trust_remote_code=True)
    return _local_models[name]

def _get_anthropic_client():
    global _anthropic_client
    if _anthropic_client is None:
        import anthropic
        api_key = settings.get_api_key("anthropic")
        if not api_key:
            raise RuntimeError("Set the ANTHROPIC_API_KEY in .env or the environment.")
        _anthropic_client = anthropic.Anthropic(api_key=api_key)
    return _anthropic_client

def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        from google import genai
        api_key = settings.get_api_key("gemini")
        if not api_key:
            raise RuntimeError("Set the GEMINI_API_KEY in .env or the environment.")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client

def _batched(items, size=90):
    for i in range(0, len(items), size):
        yield items[i:i + size]

def _is_retryable_error(exc):
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)  
    if status in (429, 500, 503, 529):
        return True
    name = type(exc).__name__.lower()
    if any(s in name for s in ("toomanyrequests", "ratelimit", "overloaded",
                                "unavailable", "serviceunavailable")):
        return True
    msg = str(exc).lower()
    return bool(re.search(r"\b(429|503)\b", msg)) or any(
        s in msg for s in ("rate limit", "unavailable", "overloaded"))

def _call_with_backoff(fn, *args, max_retries=6, base_delay=20, **kwargs):
    for attempt in range(max_retries):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            retryable = _is_retryable_error(exc)
            if not retryable or attempt == max_retries - 1:
                logger.error("API call failed (attempt %d/%d, retryable=%s): %s: %s",
                             attempt + 1, max_retries, retryable, type(exc).__name__, exc)
                raise
            delay = base_delay * (2 ** attempt)
            logger.warning("Retryable error (%s: %s); retrying in %ds (attempt %d/%d)",
                           type(exc).__name__, exc, delay, attempt + 1, max_retries)
            time.sleep(delay)

def embed_voyage(texts, model_name, input_type):
    client = _get_voyage_client()
    vectors = []
    for batch in _batched(texts):
        resp = _call_with_backoff(
            client.embed,
            batch,
            model=model_name,
            input_type=input_type,
            output_dtype="float",
        )
        vectors.extend(resp.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)  
    return arr

def embed_cohere(texts, model_name, input_type):
    client = _get_cohere_client()
    vectors = []
    for batch in _batched(texts):
        resp = _call_with_backoff(
            client.embed,
            texts=batch,
            model=model_name,
            input_type=input_type,
            embedding_types=["float"],
        )
        vectors.extend(resp.embeddings.float)
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr

def embed_local(texts, model_name):
    model = _get_local_model(model_name)
    arr = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(arr, dtype=np.float32)

def _embed_chunks_raw(provider, model_name, chunks):
    texts = [c["text"] for c in chunks]
    if provider == "voyage":
        return embed_voyage(texts, model_name, input_type="document")
    if provider == "cohere":
        return embed_cohere(texts, model_name, input_type="search_document")
    if provider == "local":
        return embed_local(texts, model_name)
    raise ValueError(f"Unknown provider: {provider}")

def _embed_query_raw(provider, model_name, query):
    if provider == "voyage":
        return embed_voyage([query], model_name, input_type="query")[0]
    if provider == "cohere":
        return embed_cohere([query], model_name, input_type="search_query")[0]
    if provider == "local":
        return embed_local([query], model_name)[0]
    raise ValueError(f"Unknown provider: {provider}")

def _embed_queries_raw(provider, model_name, queries):
    if provider == "voyage":
        return embed_voyage(queries, model_name, input_type="query")
    if provider == "cohere":
        return embed_cohere(queries, model_name, input_type="search_query")
    if provider == "local":
        return embed_local(queries, model_name)
    raise ValueError(f"Unknown provider: {provider}")

def _check_vectors(vectors, n_expected, where):
    arr = np.asarray(vectors, dtype=float)
    if arr.ndim != 2 or arr.shape[0] != n_expected:
        raise RuntimeError(f"{where}: expected {n_expected} vectors, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise RuntimeError(f"{where}: embeddings contain NaN or inf")
    return arr

class ProviderEmbeddings(Embeddings):

    def __init__(self, provider, model_name):
        self.provider = provider
        self.model_name = model_name

    def embed_documents(self, texts):
        pseudo_chunks = [{"text": t} for t in texts]
        return _embed_chunks_raw(self.provider, self.model_name, pseudo_chunks).tolist()

    def embed_query(self, text):
        return _embed_query_raw(self.provider, self.model_name, text).tolist()
