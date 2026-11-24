from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request

load_dotenv()

from chunking import chunk_documents, fixed_chunk, structure_chunk
from config import (
    CHUNKING_SCHEME,
    CORPUS_ROOT,
    MAX_DOCUMENTS,
    METADATA_METHOD,
    METADATA_RETRIEVAL_ENABLED,
    MODELS,
    TOP_K,
    USE_FIXED_DOCUMENT_SUBSET,
    FIXED_DOCUMENT_SUBDIR,
)
from data_loader import list_first_n_documents
from embeddings import _embed_query_raw
from retrieval import (
    DocumentMetadataIndex,
    build_chroma_collection,
    chroma_search,
    split_query,
)


def _load_documents():
    if USE_FIXED_DOCUMENT_SUBSET:
        paths = list_first_n_documents(CORPUS_ROOT, FIXED_DOCUMENT_SUBDIR, MAX_DOCUMENTS)
    else:
        paths = sorted(
            path.relative_to(CORPUS_ROOT).as_posix()
            for path in CORPUS_ROOT.rglob("*.txt")
        )[:MAX_DOCUMENTS]

    documents = {
        file_path: (CORPUS_ROOT / Path(file_path)).read_text(encoding="utf-8")
        for file_path in paths
    }
    if not documents:
        raise RuntimeError(
            f"No documents found under {CORPUS_ROOT.resolve()}. "
            "Check CORPUS_ROOT, FIXED_DOCUMENT_SUBDIR and MAX_DOCUMENTS."
        )
    return documents


class RetrievalService:
    def __init__(self):
        if not MODELS:
            raise RuntimeError("MODELS must contain at least one embedding model.")

        model = MODELS[0]
        self.provider = model["provider"]
        self.model_name = model["name"]
        documents = _load_documents()
        chunk_fn = {"fixed": fixed_chunk, "structure": structure_chunk}[CHUNKING_SCHEME]
        chunks_by_doc = chunk_documents(documents, chunk_fn)
        self.chunk_count = sum(len(chunks) for chunks in chunks_by_doc.values())
        if not self.chunk_count:
            raise RuntimeError("The configured corpus produced no searchable chunks.")

        self.collection = build_chroma_collection(
            self.provider, self.model_name, chunks_by_doc)
        self.chunks_by_doc = chunks_by_doc
        self.metadata_index = (
            DocumentMetadataIndex(documents) if METADATA_RETRIEVAL_ENABLED else None
        )
        if (self.metadata_index is not None
                and METADATA_METHOD in ("embedding", "hybrid")):
            self.metadata_index.embed(self.provider, self.model_name)

    def search(self, query, k):
        hint, question = split_query(query)
        doc_subset = None
        if self.metadata_index is not None:
            hint_vec = None
            if hint and METADATA_METHOD in ("embedding", "hybrid"):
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
    app.state.retrieval_service = RetrievalService()
    yield


app = FastAPI(title="RAG Retrieval API", lifespan=lifespan)


@app.get("/search")
def search(
    request: Request,
    q: str = Query(..., min_length=1, max_length=4096),
    k: int = Query(TOP_K, ge=1, le=100),
):
    query = q.strip()
    if not query:
        raise HTTPException(status_code=422, detail="q must not be blank.")
    results = request.app.state.retrieval_service.search(query, k)
    return {"query": query, "count": len(results), "results": results}
