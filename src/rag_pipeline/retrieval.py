import hashlib
import math
import re
import logging
logger = logging.getLogger(__name__)
from collections import Counter
from pathlib import Path

import chromadb
import numpy as np
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from .config import settings
from .embeddings import _check_vectors, _embed_chunks_raw


_METADATA_STOPWORDS = {
    "a", "an", "the", "of", "and", "or", "for", "to", "in", "on", "by", "with",
    "between", "among", "from", "at", "as", "is", "are", "s",
    "consider", "regarding", "about", "under", "per", "its", "their",
}


def split_query(query, sep=settings.metadata_query_separator):
    hint, found, question = query.partition(sep)
    hint, question = hint.strip(), question.strip()
    if not found or not hint or not question:
        return None, query.strip()
    return hint, question


def _tokenize(text):
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    return [t for t in re.findall(r'[a-z0-9]+', text.lower())
            if t not in _METADATA_STOPWORDS]


class _BM25:

    def __init__(self, docs_tokens, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(t) for t in docs_tokens]
        self.dl = np.array([len(t) for t in docs_tokens], dtype=np.float64)
        self.avgdl = float(self.dl.mean()) if len(self.dl) and self.dl.mean() > 0 else 1.0
        n = len(docs_tokens)
        df = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def scores(self, query_tokens):
        out = np.zeros(len(self.tfs))
        for t in set(query_tokens):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(t, 0)
                if f:
                    norm = f + self.k1 * (1 - self.b + self.b * self.dl[i] / self.avgdl)
                    out[i] += idf * f * (self.k1 + 1) / norm
        return out


class DocumentMetadataIndex:

    def __init__(self, documents):
        self.doc_ids = list(documents)
        self.texts, tokens = [], []
        for fp in self.doc_ids:
            name = re.sub(r'[_\-]+', ' ', Path(fp).stem)
            header = documents[fp][:settings.metadata_header_chars]
            self.texts.append(f"{name}\n{header}")
            tokens.append(
                _tokenize(name) * settings.metadata_filename_weight + _tokenize(header))
        self.bm25 = _BM25(tokens)
        self.doc_vecs = None

    def embed(self, provider, model_name):
        self.doc_vecs = _embed_chunks_raw(
            provider, model_name, [{"text": t} for t in self.texts])

    def select(self, hint, hint_vec=None):
        all_docs = list(self.doc_ids)
        if hint is None:
            return all_docs, "no '<hint>;' prefix in query -> searched all documents"

        method = settings.metadata_method
        top = max(1, min(settings.metadata_top_docs, len(all_docs)))
        use_bm25 = method in ("bm25", "hybrid")
        use_emb = method in ("embedding", "hybrid")
        if method not in ("bm25", "embedding", "hybrid"):
            raise ValueError(f"Unknown METADATA_METHOD: {method!r}")

        bm = self.bm25.scores(_tokenize(hint)) if use_bm25 else None
        if use_bm25 and bm.max() <= 0:
            if method == "bm25":
                return all_docs, "hint shares no terms with any document -> searched all documents"
            use_bm25 = False  

        if method == "bm25":
            order = np.argsort(-bm, kind="stable")
            best = bm[order[0]]
            keep = [
                i for i in order[:top]
                if bm[i] >= settings.metadata_min_score_ratio * best
            ]
            return [self.doc_ids[i] for i in keep], None

        if self.doc_vecs is None or hint_vec is None:
            raise RuntimeError("embedding/hybrid metadata retrieval needs doc and hint vectors")
        fused = np.zeros(len(all_docs))
        for s in ((bm if use_bm25 else None), self.doc_vecs @ hint_vec):
            if s is None:
                continue
            ranks = np.empty(len(s), dtype=int)
            ranks[np.argsort(-s, kind="stable")] = np.arange(len(s))
            fused += 1.0 / (60 + ranks) 
        order = np.argsort(-fused, kind="stable")
        return [self.doc_ids[i] for i in order[:top]], None


def build_vector_store(embeddings_model, chunks_by_doc):
    vector_store = InMemoryVectorStore(embeddings_model)
    all_chunks = [c for chunks in chunks_by_doc.values() for c in chunks]
    vector_store.add_texts(
        texts=[c["text"] for c in all_chunks],
        metadatas=[
            {"file_path": c["file_path"], "start": c["start"], "end": c["end"]}
            for c in all_chunks
        ],
    )
    return vector_store


def _doc_to_chunk(doc):
    return {
        "text": doc.page_content,
        "file_path": doc.metadata["file_path"],
        "start": doc.metadata["start"],
        "end": doc.metadata["end"],
    }

def _chroma_collection_name(provider, model_name, all_chunks):
    h = hashlib.sha256()
    h.update(f"{provider}|{model_name}|{settings.chunking_scheme}".encode())
    for c in all_chunks:
        h.update(f"{c['file_path']}|{c['start']}|{c['end']}|".encode())
        h.update(c["text"].encode("utf-8"))
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{provider}_{model_name}")[:60]
    return f"{base}_{h.hexdigest()[:16]}"


def build_chroma_collection(provider, model_name, chunks_by_doc):
    all_chunks = [c for chunks in chunks_by_doc.values() for c in chunks]
    name = _chroma_collection_name(provider, model_name, all_chunks)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    try:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        if settings.chroma_rebuild:
            try:
                client.delete_collection(name)
            except Exception as e:
                logger.debug("delete_collection(%s): %s (probably did not exist)", name, e)
        collection = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})
    except Exception as e:
        raise RuntimeError(
            f"Could not open Chroma at {settings.chroma_dir.resolve()}: {e}. If it was created by a "
            "different chromadb version, delete the folder and re-run.") from e

    ids = [f"{c['file_path']}|{c['start']}|{c['end']}" for c in all_chunks]
    existing = set(collection.get(include=[])["ids"])
    todo = [i for i, id_ in enumerate(ids) if id_ not in existing]
    logger.info("Chroma collection '%s': %d chunks stored, %d to embed.",
                name, len(existing), len(todo))
    for s in range(0, len(todo), settings.chroma_add_batch):
        part = todo[s:s + settings.chroma_add_batch]

        try:
            vecs = _check_vectors(
                _embed_chunks_raw(provider, model_name, [all_chunks[i] for i in part]),
                len(part), "chunk embedding")
        except Exception:
            logger.error("Embedding failed after %d/%d chunks were saved. "
                         "Saved batches are kept; re-run to resume.", s, len(todo))
            raise

        collection.add(
            ids=[ids[i] for i in part],
            embeddings=vecs.tolist(),
            documents=[all_chunks[i]["text"] for i in part],
            metadatas=[{"file_path": all_chunks[i]["file_path"],
                        "start": all_chunks[i]["start"],
                        "end": all_chunks[i]["end"]} for i in part],
        )
        logger.info(
            "embedded + saved %d/%d",
            min(s + settings.chroma_add_batch, len(todo)),
            len(todo),
        )
    return collection


def chroma_search(collection, query_vec, k, doc_subset=None):
    """Top-k chunks by cosine similarity, optionally restricted to documents.
    Returns [(Document, similarity)], the same shape the old code consumed."""
    where = {"file_path": {"$in": list(doc_subset)}} if doc_subset else None
    res = collection.query(
        query_embeddings=[query_vec.tolist()], n_results=k, where=where,
        include=["documents", "metadatas", "distances"])
    return [(Document(page_content=t, metadata=m), 1.0 - d)   
            for t, m, d in zip(res["documents"][0], res["metadatas"][0],
                               res["distances"][0])]