import random
import logging
logger = logging.getLogger(__name__)
from config import FIXED_CHUNK_OVERLAP, STRUCTURE_CHUNK_OVERLAP


def spot_check_offsets(chunks_by_doc, documents, sample_size=200, seed=0, show=5):

    all_chunks = [c for chunks in chunks_by_doc.values() for c in chunks]
    sample = random.Random(seed).sample(all_chunks, min(sample_size, len(all_chunks)))

    failures, ambiguous = [], 0
    for c in sample:
        doc = documents[c["file_path"]]
        in_bounds = 0 <= c["start"] < c["end"] <= len(doc)
        if not in_bounds or doc[c["start"]:c["end"]] != c["text"]:
            failures.append(c)
        elif doc.count(c["text"]) > 1:
            ambiguous += 1   

    pct = 100 * (len(sample) - len(failures)) / len(sample) if sample else 0.0
    logger.info("Offset spot-check: %d/%d correct (%.1f%%)  [%d correct but with repeated text]",
                len(sample) - len(failures), len(sample), pct, ambiguous)
    for c in failures[:show]:
        doc = documents[c["file_path"]]
        logger.error("Offset FAIL %s [%d:%d]\n    chunk : %r\n    source: %r",
                     c['file_path'], c['start'], c['end'],
                     c['text'][:80], doc[c['start']:c['end']][:80])
    return pct, failures

def check_chunk_overlaps(chunks_by_doc, show=5):

    max_ov = max(FIXED_CHUNK_OVERLAP, STRUCTURE_CHUNK_OVERLAP)
    bad = 0
    for fp, chunks in chunks_by_doc.items():
        for a, b in zip(chunks, chunks[1:]):
            if b["start"] < a["end"] - max_ov:
                bad += 1
                if bad <= show:
                    logger.warning("SUSPECT %s: %s -> %s  len=%d text=%r", fp[:40],
                                   (a['start'], a['end']), (b['start'], b['end']),
                                   len(b['text']), b['text'][:30])
    log = logger.warning if bad else logger.info
    log("Chunk-overlap check: %d chunk(s) overlap their predecessor by more than %d chars",
        bad, max_ov)
    return bad
