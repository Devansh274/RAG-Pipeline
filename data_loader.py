import json
import random
import logging
logger = logging.getLogger(__name__)

def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise FileNotFoundError(f"Benchmark file not found: {path.resolve()}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"Benchmark file is not valid JSON: {path} ({e})") from e

def load_benchmark(benchmark_path, corpus_root, max_documents, num_queries, shuffle_seed=0):
    raw = _read_json(benchmark_path)
    tests = raw["tests"] if "tests" in raw else raw
    tests = list(tests)
    random.Random(shuffle_seed).shuffle(tests)

    selected_docs = []      
    selected_queries = []   
    missing_files = set()   

    for test in tests:
        if len(selected_queries) >= num_queries:
            break
        snippet_docs = {s["file_path"] for s in test["snippets"]}
        new_docs = snippet_docs - set(selected_docs)
        if len(selected_docs) + len(new_docs) > max_documents:
            continue  
        unavailable = {d for d in new_docs if not (corpus_root / d).exists()}
        if unavailable:
            missing_files |= unavailable
            continue
        selected_docs.extend(sorted(new_docs))
        spans = [{"file_path": s["file_path"], "start": s["span"][0], "end": s["span"][1]}
                 for s in test["snippets"]]
        selected_queries.append({"query": test["query"], "spans": spans})

    for f in sorted(missing_files):
        logger.warning("corpus file not found, skipped every query needing it: %s", corpus_root / f)

    documents = {
        file_path: (corpus_root / file_path).read_text(encoding="utf-8") for file_path in selected_docs
    }

    return documents, selected_queries

def list_first_n_documents(corpus_root, subdir, n):
    files = sorted((corpus_root / subdir).glob("*.txt"))
    return [f"{subdir}/{f.name}" for f in files[:n]]

def load_benchmark_fixed_docs(benchmark_path, corpus_root, doc_subset, num_queries):
    raw = _read_json(benchmark_path)
    tests = raw["tests"] if "tests" in raw else raw
    doc_subset = set(doc_subset)

    selected_queries = []
    for test in tests:
        if len(selected_queries) >= num_queries:
            break
        snippet_docs = {s["file_path"] for s in test["snippets"]}
        if not snippet_docs <= doc_subset:
            continue  
        spans = [{"file_path": s["file_path"], "start": s["span"][0], "end": s["span"][1]}
                 for s in test["snippets"]]
        selected_queries.append({"query": test["query"], "spans": spans})

    missing = {d for d in doc_subset if not (corpus_root / d).exists()}
    for f in sorted(missing):
        logger.warning("corpus file not found: %s", corpus_root / f)
    documents = {
        d: (corpus_root / d).read_text(encoding="utf-8")
        for d in sorted(doc_subset) if d not in missing
    }
    if not selected_queries:
        logger.warning("no queries found whose ground truth lies entirely within "
                       "the %d fixed documents -- try more documents.", len(doc_subset))
    return documents, selected_queries
