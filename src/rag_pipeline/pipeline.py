import logging
logger = logging.getLogger(__name__)

from .config import settings
from .data_loader import list_first_n_documents, load_benchmark, load_benchmark_fixed_docs
from .chunking import _structure_boundaries, chunk_documents, fixed_chunk, structure_chunk
from .embeddings import ProviderEmbeddings, _check_vectors, _embed_queries_raw
from .sanity_checks import spot_check_offsets, check_chunk_overlaps
from .retrieval import (
    DocumentMetadataIndex,
    _doc_to_chunk,
    build_chroma_collection,
    build_vector_store,
    chroma_search,
    split_query,
)
from .reranking import llm_rerank
from .evaluation import (
    _merged_intervals_by_file,
    chunk_is_hit,
    evaluate_query,
    intersect_intervals,
    interval_set_len,
    merge_intervals,
    micro_prf,
)


def run():
    if settings.use_fixed_document_subset:
        doc_subset = list_first_n_documents(
            settings.corpus_root, settings.fixed_document_subdir, settings.max_documents)
        documents, selected_queries = load_benchmark_fixed_docs(
        settings.benchmark_path, settings.corpus_root, doc_subset, settings.num_queries
    )
    else:
        documents, selected_queries = load_benchmark(
        settings.benchmark_path, settings.corpus_root,
        settings.max_documents, settings.num_queries
    )
    if not documents or not selected_queries:
        raise RuntimeError(f"Nothing to evaluate: {len(documents)} documents, "
                           f"{len(selected_queries)} queries. Check MAX_DOCUMENTS and the data paths.")
    logger.info("Loaded %d document(s), %d quer%s.", len(documents), len(selected_queries),
                "y" if len(selected_queries) == 1 else "ies")
    for fp in documents:
        logger.debug("  - %s", fp)

    chunk_fn = {"fixed": fixed_chunk, "structure": structure_chunk}[settings.chunking_scheme]
    chunks_by_doc = chunk_documents(documents, chunk_fn)
    pct, _ = spot_check_offsets(chunks_by_doc, documents)
    if pct < 90:
        raise RuntimeError(f"Offset spot-check below the 90% success criterion: {pct:.1f}%")
    check_chunk_overlaps(chunks_by_doc)
    logger.info("Chunked %d document(s) into %d chunks (%s chunking).", len(chunks_by_doc),
                sum(len(c) for c in chunks_by_doc.values()), settings.chunking_scheme)
    for fp, chunks in chunks_by_doc.items():
        logger.debug("%s: %d chunks (%s chunking)", fp, len(chunks), settings.chunking_scheme)
        if settings.chunking_scheme == "structure":
            struct_boundaries, method = _structure_boundaries(documents[fp])
            n_boundaries = max(0, len(struct_boundaries) - 2)
            logger.debug("  %d structural boundaries detected (method: %s)", n_boundaries, method)
            if method == "none (fixed-size fallback)":
                logger.warning("%s: no headings, blank-line paragraphs, line breaks, or sentence "
                               "punctuation patterns were found -- it is being split with the "
                               "fixed-size fallback inside structure_chunk. Inspect the raw "
                               "extracted text; here 'structure' chunking is no better than 'fixed'.", fp)

    all_query_texts = [q["query"] for q in selected_queries]
    parsed_queries = [split_query(t) for t in all_query_texts]
    meta_index = (
        DocumentMetadataIndex(documents) if settings.metadata_retrieval_enabled else None
    )
    if settings.metadata_retrieval_enabled:
        n_with_hint = sum(1 for h, _ in parsed_queries if h)
        logger.info("Two-stage retrieval ON (metadata method: %s, top %d docs). %d/%d queries "
                    "have a '%s' hint; the rest search all documents.", settings.metadata_method,
                    settings.metadata_top_docs, n_with_hint, len(parsed_queries),
                    settings.metadata_query_separator)
    else:
        logger.info("Two-stage retrieval OFF (full query, whole corpus).")

    summary = {}
    failed_models = []

    for model_cfg in settings.models:
        provider, model_name = model_cfg.provider, model_cfg.name
        label = f"{provider}/{model_name}"
        logger.info("=" * 20 + " %s " + "=" * 20, label)

        try:
            if settings.use_chroma:
                vector_store = build_chroma_collection(provider, model_name, chunks_by_doc)
            else:
                embeddings_model = ProviderEmbeddings(provider, model_name)
                vector_store = build_vector_store(embeddings_model, chunks_by_doc)

            all_metrics = {"char_precision@k": [], "char_recall@k": [], "char_f1@k": [],
                           "hit_rate": [], "top1_hit_rate": [], "mrr": []}   # added top1_hit_rate
            all_metrics_rerank = (
                {m: [] for m in all_metrics} if settings.rerank_enabled else None
            )
            rerank_failures = 0
            char_totals = {"overlap_chars": 0, "retrieved_chars": 0, "gt_chars": 0}
            char_totals_rerank = dict.fromkeys(char_totals, 0)
            doc_recalls, subset_sizes = [], []   

            query_texts = all_query_texts
            sim_texts = ([q for _, q in parsed_queries]
                         if settings.metadata_retrieval_enabled else query_texts)
            n_batches = (len(sim_texts) + 89) // 90
            logger.info("Embedding %d quer%s in %d batch call(s)...", len(sim_texts),
                        "y" if len(sim_texts) == 1 else "ies", n_batches)
            query_vectors = _check_vectors(
                _embed_queries_raw(provider, model_name, sim_texts), len(sim_texts), "query embedding")


            if settings.metadata_retrieval_enabled:
                hint_vecs = {}
                if settings.metadata_method in ("embedding", "hybrid"):
                    meta_index.embed(provider, model_name)
                    hint_idx = [i for i, (h, _) in enumerate(parsed_queries) if h]
                    if hint_idx:
                        vecs = _embed_queries_raw(
                            provider, model_name, [parsed_queries[i][0] for i in hint_idx])
                        hint_vecs = dict(zip(hint_idx, vecs))
                subsets = [meta_index.select(h, hint_vecs.get(i))
                           for i, (h, _) in enumerate(parsed_queries)]
            else:
                subsets = [(list(documents), None)] * len(query_texts)

            consecutive_failures = 0
            failed_queries = []
            rerank_successes = 0

            for qi, q in enumerate(selected_queries):
                gt_spans = q["spans"]
                subset_docs, subset_note = subsets[qi]
                subset_set = set(subset_docs)
                gt_docs = {s["file_path"] for s in gt_spans}
                missed_docs = gt_docs - subset_set
                total_candidates = sum(len(chunks_by_doc[fp]) for fp in subset_docs)

                try:
                    subset_filter = (None if len(subset_docs) == len(documents) else
                                     (lambda doc, _refs=subset_set: doc.metadata["file_path"] in _refs))
                    if settings.use_chroma:
                        ranked = chroma_search(
                        vector_store, query_vectors[qi], total_candidates,
                        None if len(subset_docs) == len(documents) else subset_docs)
                    else:
                        ranked = vector_store.similarity_search_with_score_by_vector(
                        query_vectors[qi].tolist(),
                        k=total_candidates,
                        filter=subset_filter,
                    )
                    full_order_chunks = [_doc_to_chunk(doc) for doc, _ in ranked]
                    full_order_scores = [score for _, score in ranked]
                    retrieved = full_order_chunks[:settings.top_k]

                    gt_by_file_full = _merged_intervals_by_file(gt_spans)
                    first_hit_rank = None
                    for rank, c in enumerate(full_order_chunks, start=1):
                        if chunk_is_hit(c, gt_by_file_full):
                            first_hit_rank = rank
                            break

                    metrics = evaluate_query(retrieved, gt_spans, k=settings.top_k)
                    for m in all_metrics:
                        all_metrics[m].append(metrics[m])
                    for key in char_totals:
                        char_totals[key] += metrics[key]
                except Exception as e:
                    failed_queries.append(qi)
                    consecutive_failures += 1
                    logger.error("Query %d/%d failed (%s: %s): %.80s", qi + 1, len(selected_queries),
                                 type(e).__name__, e, query_texts[qi])
                    logger.debug("Traceback for query %d", qi + 1, exc_info=True)
                    if consecutive_failures >= settings.max_consecutive_query_failures:
                        raise RuntimeError(
                            f"{consecutive_failures} consecutive query failures; aborting {label}. "
                            f"Last error: {e}") from e
                    continue
                consecutive_failures = 0
                doc_recalls.append(1 - len(missed_docs) / len(gt_docs))
                subset_sizes.append(len(subset_docs))

                reranked_retrieved, metrics_rerank = None, None
                if settings.rerank_enabled:
                    candidate_pool = full_order_chunks[:settings.rerank_candidate_pool]
                    try:
                        reranked_chunks, _rerank_scores = llm_rerank(sim_texts[qi], candidate_pool)
                        reranked_retrieved = reranked_chunks[:settings.top_k]
                        metrics_rerank = evaluate_query(
                            reranked_retrieved, gt_spans, k=settings.top_k)
                        rerank_successes += 1
                    except Exception as e:
                        rerank_failures += 1
                        logger.warning("Rerank failed for query %d (%s: %s); using cosine-only "
                                       "metrics for it", qi + 1, type(e).__name__, e)
                        logger.debug("Rerank traceback for query %d", qi + 1, exc_info=True)
                        reranked_retrieved, metrics_rerank = retrieved, metrics
                        if (rerank_successes == 0
                                and rerank_failures >= settings.max_consecutive_query_failures):
                            raise RuntimeError(
                                f"Reranker failed on the first {rerank_failures} queries; check "
                                f"RERANK_PROVIDER, RERANK_MODEL and the API key.") from e
                    for m in all_metrics_rerank:
                        all_metrics_rerank[m].append(metrics_rerank[m])
                    for key in char_totals_rerank:
                        char_totals_rerank[key] += metrics_rerank[key]

                gt_by_file = _merged_intervals_by_file(gt_spans)

                print(f"\n  Query: {query_texts[qi]}")
                if settings.metadata_retrieval_enabled:
                    hint_q, question_q = parsed_queries[qi]
                    shown = (subset_docs if len(subset_docs) <= max(settings.metadata_top_docs, 1)
                             else f"all {len(subset_docs)} documents")
                    print(f"  Stage 1 (metadata/{settings.metadata_method}) hint: {hint_q!r} -> "
                          f"{len(subset_docs)}/{len(documents)} doc(s): {shown}")
                    if subset_note:
                        print(f"    [{subset_note}]")
                    if missed_docs:
                        print(f"    [metadata miss] ground-truth doc(s) not in subset: "
                              f"{sorted(missed_docs)}")
                    print(f"  Stage 2 (similarity) question: {question_q!r}")
                print(f"  Ground truth: {[(s['file_path'], s['start'], s['end']) for s in gt_spans]}"
                f" ({metrics['gt_chars']} chars total)")
                # for s in gt_spans:
                #  print(f"    >>> {documents[s['file_path']][s['start']:s['end']]}")
                if first_hit_rank is None and missed_docs:
                    print(f"  [diagnostic] stage 1 dropped the ground-truth document, so none of "
                          f"the {len(full_order_chunks)} chunks searched could contain the answer "
                          f"(a metadata-retrieval miss, not a chunking/ranking one).")
                elif first_hit_rank is None:
                    print(f"  [diagnostic] NO chunk among all {len(full_order_chunks)} candidate "
                          f"chunks overlaps the ground truth at all — the answer text isn't "
                          f"captured by any generated chunk.")
                elif first_hit_rank > settings.top_k:
                    print(f"  [diagnostic] first semantic hit ranked #{first_hit_rank} of "
                          f"{len(full_order_chunks)}; "
                          f"plain top_k={settings.top_k} retrieval missed it.")
                for rank, c in enumerate(retrieved, start=1):
                    c_gt = gt_by_file.get(c["file_path"], [])
                    c_overlap = interval_set_len(intersect_intervals(
                        merge_intervals([(c["start"], c["end"])]), c_gt))
                    preview = c["text"][:settings.answer_preview_chars].replace("\n", " ").strip()
                    print(f"    [{rank}] {c_overlap:4d} chars overlap  "
                          f"{c['file_path']} [{c['start']}:{c['end']}] score={full_order_scores[rank - 1]:.3f}")
                    print(f"         {preview}...")

                if (settings.rerank_enabled and reranked_retrieved is not None
                        and reranked_retrieved is not retrieved):
                    print(f"    -- after LLM rerank (pool of {len(candidate_pool)} cosine candidates) --")
                    for rank, c in enumerate(reranked_retrieved, start=1):
                        c_gt = gt_by_file.get(c["file_path"], [])
                        c_overlap = interval_set_len(intersect_intervals(
                            merge_intervals([(c["start"], c["end"])]), c_gt))
                        preview = c["text"][:settings.answer_preview_chars].replace("\n", " ").strip()
                        print(f"    [{rank}] {c_overlap:4d} chars overlap  "
                              f"{c['file_path']} [{c['start']}:{c['end']}]")
                        print(f"         {preview}...")

                if settings.rerank_enabled:
                    print(f"  Metrics (cosine only):   {metrics}")
                    print(f"  Metrics (+ LLM rerank):  {metrics_rerank}")
                else:
                    print(f"  Metrics: {metrics}")

            if failed_queries:
                logger.warning("%s: %d of %d queries failed and are excluded from the averages "
                               "(first indices: %s)", label, len(failed_queries),
                               len(selected_queries), failed_queries[:20])
            if not all_metrics["hit_rate"]:
                raise RuntimeError(f"{label}: every query failed")

            avg = {m: round(sum(v) / len(v), 3) for m, v in all_metrics.items()}
            avg.update(micro_prf(**char_totals)) 
            doc_stats = {
                "doc_recall": round(sum(doc_recalls) / len(doc_recalls), 3),
                "avg_docs": round(sum(subset_sizes) / len(subset_sizes), 1),
            }
            print(f"\n  --- {label} (cosine only) averages over {len(all_metrics['hit_rate'])} queries: {avg} ---")
            print(f"  --- stage-1 document recall: {doc_stats['doc_recall']} "
                  f"(avg {doc_stats['avg_docs']} of {len(documents)} docs searched per query) ---")
            summary[label] = {**avg, **doc_stats}

            if settings.rerank_enabled:
                avg_rerank = {m: round(sum(v) / len(v), 3) for m, v in all_metrics_rerank.items()}
                avg_rerank.update(micro_prf(**char_totals_rerank))   
                rerank_label = f"{label} + LLM rerank"
                print(f"  --- {rerank_label} averages over {len(all_metrics_rerank['hit_rate'])} queries: {avg_rerank} ---")
                if rerank_failures:
                    logger.warning("%d of %d queries fell back to cosine-only metrics in the "
                                   "reranked row above (the rerank call failed).",
                                   rerank_failures, len(selected_queries))
                summary[rerank_label] = {**avg_rerank, **doc_stats}

        except Exception as e:
            logger.error("[SKIPPED] %s failed: %s: %s", label, type(e).__name__, e)
            logger.debug("Traceback for %s", label, exc_info=True)
            failed_models.append(label)
            continue
        
    ws = sum(1 for cs in chunks_by_doc.values() for c in cs if not c["text"].strip())
    logger.info("Whitespace-only chunks: %d", ws)
    if failed_models:
        logger.error("Models that did not complete: %s", failed_models)
    print(f"\n{'=' * 60}\nSUMMARY (avg over all {len(selected_queries)} queries)\n{'=' * 60}")
    print(f"{'model':56s} {'char_prec@k':>11s} {'char_rec@k':>11s} {'char_f1@k':>10s} "
          f"{'hit_rate':>9s} {'mrr':>6s} {'top1_hit':>9s} {'doc_rec':>8s} {'avg_docs':>9s}"
          f"{'mic_prec':>9s} {'mic_rec':>8s} {'mic_f1':>7s}")
    for label, avg in summary.items():
        print(f"{label:56s} {avg['char_precision@k']:11.3f} {avg['char_recall@k']:11.3f} "
              f"{avg['char_f1@k']:10.3f} {avg['hit_rate']:9.3f} {avg['mrr']:6.3f} {avg['top1_hit_rate']:9.3f} "
              f"{avg['doc_recall']:8.3f} {avg['avg_docs']:9.1f}"
              f"{avg['micro_precision@k']:9.3f} {avg['micro_recall@k']:8.3f} "
              f"{avg['micro_f1@k']:7.3f}")
