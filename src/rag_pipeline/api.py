from contextlib import asynccontextmanager
from pathlib import Path
import time
import uuid

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request

load_dotenv()

from .chunking import chunk_documents, fixed_chunk, structure_chunk
from .config import settings
from .data_loader import list_first_n_documents
from .embeddings import _embed_query_raw
from .logging_setup import bind_context, clear_context, get_logger, setup_logging
from .retrieval import (
    DocumentMetadataIndex,
    build_chroma_collection,
    chroma_search,
    split_query,
)

logger = get_logger("api")


def _load_documents():
    if settings.use_fixed_document_subset:
        paths = list_first_n_documents(
            settings.corpus_root, settings.fixed_document_subdir, settings.max_documents)
    else:
        paths = sorted(
            path.relative_to(settings.corpus_root).as_posix()
            for path in settings.corpus_root.rglob("*.txt")
        )[:settings.max_documents]

    documents = {
        file_path: (settings.corpus_root / Path(file_path)).read_text(encoding="utf-8")
        for file_path in paths
    }
    if not documents:
        raise RuntimeError(
            f"No documents found under {settings.corpus_root.resolve()}. "
            "Check CORPUS_ROOT, FIXED_DOCUMENT_SUBDIR and MAX_DOCUMENTS."
        )
    return documents


class RetrievalService:
    def __init__(self):
        if not settings.models:
            raise RuntimeError("MODELS must contain at least one embedding model.")

        model = settings.models[0]
        self.provider = model.provider
        self.model_name = model.name
        documents = _load_documents()
        chunk_fn = {
            "fixed": fixed_chunk,
            "structure": structure_chunk,
        }[settings.chunking_scheme]
        chunks_by_doc = chunk_documents(documents, chunk_fn)
        self.chunk_count = sum(len(chunks) for chunks in chunks_by_doc.values())
        if not self.chunk_count:
            raise RuntimeError("The configured corpus produced no searchable chunks.")

        self.collection = build_chroma_collection(
            self.provider, self.model_name, chunks_by_doc)
        self.chunks_by_doc = chunks_by_doc
        self.metadata_index = (
            DocumentMetadataIndex(documents) if settings.metadata_retrieval_enabled else None
        )
        if (self.metadata_index is not None
                and settings.metadata_method in ("embedding", "hybrid")):
            self.metadata_index.embed(self.provider, self.model_name)

    def search(self, query, k):
        hint, question = split_query(query)
        doc_subset = None
        if self.metadata_index is not None:
            hint_vec = None
            if hint and settings.metadata_method in ("embedding", "hybrid"):
                hint_vec = _embed_query_raw(self.provider, self.model_name, hint)
            doc_subset, _ = self.metadata_index.select(hint, hint_vec)
            if len(doc_subset) == len(self.chunks_by_doc):
                doc_subset = None
            search_text = question
        else:
            search_text = query

        query_vec = _embed_query_raw(self.provider, self.model_name, search_text)
        candidate_count = (
            sum(len(self.chunks_by_doc[path]) for path in doc_subset)
            if doc_subset is not None else self.chunk_count
        )
        if not candidate_count:
            return []
        ranked = chroma_search(
            self.collection, query_vec, min(k, candidate_count), doc_subset)
        return [
            {
                "rank": rank,
                "score": float(score),
                "text": document.page_content,
                "metadata": document.metadata,
            }
            for rank, (document, score) in enumerate(ranked, start=1)
        ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    try:
        app.state.retrieval_service = RetrievalService()
        yield
    finally:
        clear_context()


app = FastAPI(title="RAG Retrieval API", lifespan=lifespan)


@app.middleware("http")
async def structured_http_logging(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or str(uuid.uuid4())
    bind_context(request_id=request_id, http_method=request.method, http_path=request.url.path)
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["x-request-id"] = request_id
        return response
    except Exception:
        logger.exception("Request failed", status_code=status_code)
        raise
    finally:
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        logger.info(
            "HTTP request completed",
            status_code=status_code,
            duration_ms=duration_ms,
        )
        clear_context()


@app.get("/search")
def search(
    request: Request,
    q: str = Query(..., min_length=1, max_length=4096),
    k: int = Query(settings.top_k, ge=1, le=100),
):
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="q must not be blank.")
    results = request.app.state.retrieval_service.search(query, k)
    return {"query": query, "count": len(results), "results": results}
