import json
import re
import logging
logger = logging.getLogger(__name__)

from .config import settings
from .embeddings import (
    _call_with_backoff,
    _get_anthropic_client,
    _get_gemini_client,
    _get_voyage_client,
)

def _parse_rerank_scores(raw_text, n_chunks):
    cleaned = raw_text.strip()
    cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
    cleaned = re.sub(r'\s*```$', '', cleaned)

    scores = [None] * n_chunks
    try:
        parsed = json.loads(cleaned)
        for item in parsed:
            idx = int(item["index"])
            if 0 <= idx < n_chunks and scores[idx] is None:
                scores[idx] = float(item["score"])
    except (json.JSONDecodeError, TypeError, KeyError, ValueError) as e:
        logger.warning("Could not parse rerank response (%s: %s); falling back to cosine order. "
                       "Response head: %r", type(e).__name__, e, raw_text[:200])

    n_missing = scores.count(None)
    if 0 < n_missing < n_chunks:
        logger.warning("Rerank response left %d of %d chunks unscored; they keep cosine order.",
                       n_missing, n_chunks)

    real_scores = [s for s in scores if s is not None]
    floor = (min(real_scores) - 1) if real_scores else 0.0
    for i in range(n_chunks):
        if scores[i] is None:
            scores[i] = floor - (i * 1e-6)  
    return scores


def _build_rerank_prompt(query, chunks, max_chars):
    passages_block = "\n\n".join(
        f"[{i}] {c['text'][:max_chars]}" for i, c in enumerate(chunks)
    )
    return (
        "You are scoring passages from legal documents for relevance to a search "
        "query, to rerank retrieval results for a legal RAG system.\n\n"
        "Score each passage from 0 to 10:\n"
        "- 0-2: irrelevant, or only shares surface vocabulary with the query\n"
        "- 3-5: topically related but does not answer what the query is asking\n"
        "- 6-8: partially answers the query, or contains relevant but incomplete info\n"
        "- 9-10: directly contains the specific clause/fact/answer the query needs\n\n"
        f"Query: {query}\n\n"
        f"Passages:\n{passages_block}\n\n"
        "Respond with ONLY a JSON array, no other text before or after it, of "
        'objects {"index": <passage number>, "score": <0-10>}, one entry per '
        "passage, covering every passage index exactly once."
    )


def _rerank_call_anthropic(prompt, model_name):
    client = _get_anthropic_client()
    resp = _call_with_backoff(
        client.messages.create,
        model=model_name,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return "".join(block.text for block in resp.content if block.type == "text")


def _rerank_call_gemini(prompt, model_name):

    from google.genai import types
    client = _get_gemini_client()
    resp = _call_with_backoff(
        client.models.generate_content,
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0,
        ),
    )
    return resp.text or ""


_RERANK_CALL_FNS = {
    "anthropic": _rerank_call_anthropic,
    "gemini": _rerank_call_gemini,
}

def _rerank_scores_voyage(query, chunks, model_name):
    client = _get_voyage_client()
    resp = _call_with_backoff(
        client.rerank,
        query=query,
        documents=[c["text"] for c in chunks],
        model=model_name,
        truncation=True,
    )
    if len(resp.results) != len(chunks):
        logger.warning("Voyage reranker returned %d scores for %d chunks",
                       len(resp.results), len(chunks))
    scores = [-1.0] * len(chunks)          
    for r in resp.results:
        scores[r.index] = r.relevance_score
    return scores


def llm_rerank(
    query,
    chunks,
    provider=settings.rerank_provider,
    model_name=settings.rerank_model,
    max_chars=settings.rerank_max_chars_per_chunk,
):
    if not chunks:
        return [], []
    if provider == "voyage":
        scores = _rerank_scores_voyage(query, chunks, model_name)
    else:
        if provider not in _RERANK_CALL_FNS:
            raise ValueError(f"Unknown RERANK_PROVIDER: {provider!r}")
        prompt = _build_rerank_prompt(query, chunks, max_chars)
        raw_text = _RERANK_CALL_FNS[provider](prompt, model_name)
        scores = _parse_rerank_scores(raw_text, len(chunks))

    order = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in order], [scores[i] for i in order]