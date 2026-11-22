import re
import logging
logger = logging.getLogger(__name__)

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    FIXED_CHUNK_SIZE,
    FIXED_CHUNK_OVERLAP,
    STRUCTURE_MAX_CHUNK_SIZE,
    STRUCTURE_CHUNK_OVERLAP,
)

def _split_with_offsets(splitter, text):
    pieces = splitter.split_text(text)
    chunks, search_from = [], 0
    for piece in pieces:
        if not piece.strip():      
            continue
        idx = text.find(piece, search_from)
        if idx == -1:
            raise ValueError(
                "Could not locate a chunk's text back in its source document "
                f"during offset recovery (chunk starts: {piece[:50]!r}). This "
                "should not happen with strip_whitespace=False — check the "
                "splitter configuration."
            )
        start, end = idx, idx + len(piece)
        chunks.append({"text": piece, "start": start, "end": end})
        search_from = start + 1  
    return chunks

def fixed_chunk(text, chunk_size=FIXED_CHUNK_SIZE, overlap=FIXED_CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        strip_whitespace=False,
    )
    return _split_with_offsets(splitter, text)

def _looks_like_heading(line):
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False

    cleaned = re.sub(r'^[#>*\-\u2022\s]+', '', stripped)
    cleaned = re.sub(r'[:;,.]+$', '', cleaned).strip()
    if not cleaned:
        return False

    if re.match(r'^\d+(?:[.)]|(?:\.\d+)*\.)\s+\S', cleaned):
        return True

    if re.match(r'^(?:[IVXLCDM]+|[A-Z])[.)]\s+\S', cleaned):
        return True

    words = cleaned.split()
    alpha = re.sub(r'[^A-Za-z]', '', cleaned)
    if not alpha:
        return False

    lower = cleaned.lower()

    letters = [ch for ch in cleaned if ch.isalpha()]
    if letters and sum(ch.isupper() for ch in letters) / len(letters) >= 0.85:
        return len(words) <= 12

    if 1 <= len(words) <= 10 and cleaned[-1] not in '.?!,' and cleaned.count(',') == 0:
        title_like = sum(1 for w in words if w[:1].isupper()) / len(words)
        if title_like >= 0.6:
            return True

    return False

def _structure_boundaries(text):
    boundaries = []
    offset = 0
    for line in text.splitlines(keepends=True):
        line_no_nl = line.rstrip('\r\n')
        if offset > 0 and _looks_like_heading(line_no_nl):
            boundaries.append(offset)
        offset += len(line)

    if boundaries:
        return sorted(set([0, *boundaries, len(text)])), "headings"

    # Tier 2: blank-line paragraphs.
    paragraph_boundaries = [0] + [m.end() for m in re.finditer(r'\n\s*\n+', text)] + [len(text)]
    paragraph_boundaries = sorted(set(paragraph_boundaries))
    if len(paragraph_boundaries) > 2:
        return paragraph_boundaries, "blank-line paragraphs"

    # Tier 3: single-newline lines. 
    lines = text.splitlines(keepends=True)
    non_blank = [l.strip() for l in lines if l.strip()]
    if non_blank:
        end_punct_frac = sum(1 for l in non_blank if l[-1] in '.!?:;') / len(non_blank)
        avg_len = sum(len(l) for l in non_blank) / len(non_blank)
        if end_punct_frac >= 0.6 and avg_len >= 30:
            line_boundaries, off = [0], 0
            for line in lines:
                off += len(line)
                if line.strip() and off < len(text):
                    line_boundaries.append(off)
            line_boundaries = sorted(set([*line_boundaries, len(text)]))
            if len(line_boundaries) > 2:
                return line_boundaries, "line breaks"

    # Tier 4: sentence boundaries.
    sentence_boundaries = [0]
    for m in re.finditer(r'(?<=[.!?])["\'\u201d\u2019\)\]]*(?:\s+|\n)(?=["\'\u201c\u2018\(\[]?[A-Z\d])', text):
        sentence_boundaries.append(m.end())
    sentence_boundaries = sorted(set([*sentence_boundaries, len(text)]))
    if len(sentence_boundaries) > 2:
        return sentence_boundaries, "sentence boundaries"

    # Tier 5: nothing structural found anywhere 
    return [0, len(text)], "none (fixed-size fallback)"

def structure_chunk(text, max_size=STRUCTURE_MAX_CHUNK_SIZE, overlap=STRUCTURE_CHUNK_OVERLAP):
    boundaries, _method = _structure_boundaries(text)
    chunks = []

    for s, e in zip(boundaries, boundaries[1:]):
        raw_s, raw_e = s, e
        while raw_s < raw_e and text[raw_s].isspace():
            raw_s += 1
        while raw_e > raw_s and text[raw_e - 1].isspace():
            raw_e -= 1
        if raw_s >= raw_e:
            continue

        seg = text[raw_s:raw_e]
        if len(seg) <= max_size:
            chunks.append({"text": seg, "start": raw_s, "end": raw_e})
            continue

        for c in fixed_chunk(seg, max_size, overlap):
            chunks.append({
                "text": c["text"],
                "start": raw_s + c["start"],
                "end": raw_s + c["end"],
            })

    return chunks

def chunk_documents(documents, chunk_fn):
    chunks_by_doc = {}
    for file_path, text in documents.items():
        chunks = chunk_fn(text)
        for c in chunks:
            c["file_path"] = file_path
        chunks_by_doc[file_path] = chunks
    return chunks_by_doc
