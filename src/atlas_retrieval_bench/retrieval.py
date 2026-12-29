"""Sentence-to-paragraph hit-centered retrieval with exact match-offset tracking
and strict separator-inclusive budgets (covering joined paragraph_text)."""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")
SENT_DELIM_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


def _iter_sentence_spans(paragraph_text: str) -> list[tuple[str, int, int]]:
    """Split paragraph_text into sentences while preserving each occurrence's exact
    trimmed (start, end) character offsets inside paragraph_text."""
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for m in SENT_DELIM_RE.finditer(paragraph_text):
        seg_start, seg_end = cursor, m.start()
        if seg_end > seg_start:
            raw = paragraph_text[seg_start:seg_end]
            stripped = raw.strip()
            if stripped:
                lead_ws = len(raw) - len(raw.lstrip())
                s_start = seg_start + lead_ws
                s_end = s_start + len(stripped)
                spans.append((stripped, s_start, s_end))
        cursor = m.end()
    if cursor < len(paragraph_text):
        raw = paragraph_text[cursor:]
        stripped = raw.strip()
        if stripped:
            lead_ws = len(raw) - len(raw.lstrip())
            s_start = cursor + lead_ws
            s_end = s_start + len(stripped)
            spans.append((stripped, s_start, s_end))
    return spans


def split_paragraphs_full_doc(text: str) -> list[dict[str, Any]]:
    lines = text.splitlines()
    paragraphs: list[dict[str, Any]] = []
    buf: list[str] = []
    start_line = 1
    for idx, line in enumerate(lines, start=1):
        if line.strip():
            if not buf:
                start_line = idx
            buf.append(line)
        elif buf:
            paragraphs.append({
                "para_idx": len(paragraphs),
                "start_line": start_line,
                "end_line": idx - 1,
                "text": "\n".join(buf),
            })
            buf = []
    if buf:
        paragraphs.append({
            "para_idx": len(paragraphs),
            "start_line": start_line,
            "end_line": len(lines),
            "text": "\n".join(buf),
        })
    return paragraphs


def window_around_hit(
    paragraph_text: str,
    matched_sentence: str,
    max_chars: int,
    match_start: int | None = None,
    match_end: int | None = None,
) -> str:
    """Anchor a slice of at most max_chars around the exact winning occurrence
    (match_start, match_end). Always reserves room for the complete matched occurrence
    whenever it fits. Reserves up to 20% of max_chars as lead-in before an interior match,
    favoring text following the match when budget is tight."""
    if max_chars <= 0:
        return ""
    if len(paragraph_text) <= max_chars:
        return paragraph_text

    if match_start is not None and match_end is not None and 0 <= match_start <= match_end <= len(paragraph_text):
        pos = match_start
        match_len = match_end - match_start
    else:
        pos = paragraph_text.find(matched_sentence)
        if pos < 0:
            return paragraph_text[:max_chars]
        match_len = len(matched_sentence)

    spare = max(0, max_chars - match_len)
    lead = min(pos, max_chars // 5, spare)
    start = pos - lead
    end = start + max_chars
    if end > len(paragraph_text):
        end = len(paragraph_text)
        start = max(0, end - max_chars)
    return paragraph_text[start:end]


def retrieve_line_only(
    documents: list[dict[str, Any]],
    query: str,
    top_k: int = 3,
    max_chars: int = 400,
) -> list[dict[str, Any]]:
    """Baseline line-only TF-IDF retrieval."""
    if top_k <= 0 or max_chars <= 0:
        return []
    q_toks = Counter(tokenize(query))
    if not q_toks:
        return []
    entries: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    for doc in documents:
        full_text = str(doc.get("full_text") or "")
        for idx, line in enumerate(full_text.splitlines(), start=1):
            clean = line.strip()
            if not clean:
                continue
            toks = tokenize(clean)
            if not toks:
                continue
            for t in set(toks):
                df[t] += 1
            entries.append({
                "doc_id": doc["doc_id"],
                "line_no": idx,
                "text": clean[:max_chars],
                "tokens": toks,
            })
    n = max(len(entries), 1)
    idf = {t: math.log((n + 1) / (c + 1)) + 1.0 for t, c in df.items()}

    def _vec(counts: Counter[str]) -> dict[str, float]:
        v = {t: c * idf.get(t, 1.0) for t, c in counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    qv = _vec(q_toks)
    scored: list[tuple[float, dict[str, Any]]] = []
    for e in entries:
        sv = _vec(Counter(e["tokens"]))
        sim = sum(v * sv[k] for k, v in qv.items() if k in sv)
        if sim > 0.0:
            scored.append((sim, e))
    scored.sort(key=lambda x: (-x[0], x[1]["doc_id"], x[1]["line_no"]))
    return [
        {"score": round(sim, 5), "doc_id": e["doc_id"], "line_no": e["line_no"], "text": e["text"]}
        for sim, e in scored[:top_k]
    ]


def retrieve_sentence_to_paragraph(
    documents: list[dict[str, Any]],
    query: str,
    top_k: int = 3,
    max_chars: int = 400,
    total_budget_chars: int | None = None,
    separator: str = "\n\n",
) -> list[dict[str, Any]]:
    """Score every sentence across full documents against query, preserving exact
    winning sentence offsets, then expand each winner to a hit-windowed slice of its
    enclosing paragraph while honoring total_budget_chars across joined paragraph_text."""
    if top_k <= 0 or max_chars <= 0:
        return []
    if total_budget_chars is not None and total_budget_chars <= 0:
        return []
    q_toks = Counter(tokenize(query))
    if not q_toks:
        return []

    sent_entries: list[dict[str, Any]] = []
    df: Counter[str] = Counter()
    for doc in documents:
        full_text = str(doc.get("full_text") or "")
        for p in split_paragraphs_full_doc(full_text):
            for s_clean, s_start, s_end in _iter_sentence_spans(p["text"]):
                st = tokenize(s_clean)
                if not st:
                    continue
                for tok in set(st):
                    df[tok] += 1
                sent_entries.append({
                    "doc_id": doc["doc_id"],
                    "para_idx": p["para_idx"],
                    "start_line": p["start_line"],
                    "end_line": p["end_line"],
                    "matched_sentence": s_clean,
                    "match_start": s_start,
                    "match_end": s_end,
                    "full_paragraph": p["text"],
                    "tokens": st,
                })

    n = max(len(sent_entries), 1)
    idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}

    def _vec(tok_counts: Counter[str]) -> dict[str, float]:
        v = {t: c * idf.get(t, 1.0) for t, c in tok_counts.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {t: x / norm for t, x in v.items()}

    q_vec = _vec(q_toks)
    scored: list[tuple[float, dict[str, Any]]] = []
    for entry in sent_entries:
        s_vec = _vec(Counter(entry["tokens"]))
        sim = sum(v * s_vec[k] for k, v in q_vec.items() if k in s_vec)
        if sim > 0.0:
            scored.append((sim, entry))

    scored.sort(key=lambda x: (-x[0], x[1]["doc_id"], x[1]["para_idx"], x[1]["match_start"]))
    seen_paras: set[tuple[str, int]] = set()
    results: list[dict[str, Any]] = []
    used_chars = 0
    sep_len = len(separator)

    for sim, entry in scored:
        if len(results) >= top_k:
            break
        key = (entry["doc_id"], entry["para_idx"])
        if key in seen_paras:
            continue
        seen_paras.add(key)
        allowed = max_chars
        sep_cost = sep_len if results else 0
        if total_budget_chars is not None:
            rem = total_budget_chars - used_chars - sep_cost
            if rem <= 0:
                break
            allowed = min(allowed, rem)
        windowed = window_around_hit(
            entry["full_paragraph"],
            entry["matched_sentence"],
            allowed,
            match_start=entry["match_start"],
            match_end=entry["match_end"],
        )
        if not windowed:
            continue
        used_chars += sep_cost + len(windowed)
        results.append({
            "score": round(sim, 5),
            "doc_id": entry["doc_id"],
            "start_line": entry["start_line"],
            "end_line": entry["end_line"],
            "matched_sentence": entry["matched_sentence"],
            "match_start": entry["match_start"],
            "match_end": entry["match_end"],
            "paragraph_text": windowed,
        })
    return results
