"""Lightweight BM25 search over chunks.json with sub-part indexing for huge sections."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

CHUNKS_PATH = Path("data/processed/chunks.json")

# Only split very long sections so normal sections (e.g. BNSS 35, BNS 303) stay whole.
SPLIT_THRESHOLD_CHARS = 7500
TARGET_PART_CHARS = 1800

TOKEN_RE = re.compile(r"[a-z0-9]+|[\u0900-\u097f]+|[\u0a80-\u0aff]+")
CLAUSE_START_RE = re.compile(r"(?m)^(?=\(\d{1,2}\)\s)")
CLAUSE_NUM_RE = re.compile(r"^\((\d{1,2})\)")

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "that", "the", "this", "to", "under", "was", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
        "please", "tell", "explain", "about", "indian", "law", "act",
    }
)

ACT_ALIASES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bbnss\b|bharatiya\s+nagarik\s+suraksha", re.I), "bnss"),
    (re.compile(r"\bbns\b|bharatiya\s+nyaya", re.I), "bns"),
    (re.compile(r"\bconsumer(?:\s+protection)?\b|\bcpa\b", re.I), "consumer"),
    (re.compile(r"\brti\b|right\s+to\s+information", re.I), "rti"),
]
SECTION_REF_RE = re.compile(
    r"(?:section|sec\.?|s\.?|धारा|કલમ)\s*(\d{1,3})\b"
    r"|\b(?:bnss|bns|rti|cpa|consumer(?:\s+protection(?:\s+act)?)?)\s*[-:]?\s*(\d{1,3})\b",
    re.I,
)


@dataclass(frozen=True)
class IndexedPart:
    id: str
    act_id: str
    act_name: str
    short_name: str
    section: str
    title: str
    chapter: str
    page_start: int
    page_end: int
    part: str
    text: str
    is_whole: bool


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def _split_long_section(chunk: dict) -> list[IndexedPart]:
    """Split an oversized section along top-level '(n) ' clause boundaries."""
    text = chunk["text"]
    segments = [seg.strip() for seg in CLAUSE_START_RE.split(text) if seg.strip()]

    # If there are no numbered clause boundaries, keep the section whole.
    if len(segments) <= 2:
        return [_to_part(chunk, text=text, part="", is_whole=True)]

    # Leading intro line (e.g. "2. Definitions.—In this Act, unless the context otherwise requires,—")
    header = segments[0] if not CLAUSE_NUM_RE.match(segments[0]) else ""
    clauses = segments[1:] if header else segments

    # Group consecutive small clauses up to TARGET_PART_CHARS.
    groups: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    for clause in clauses:
        if current and current_len + len(clause) > TARGET_PART_CHARS:
            groups.append(current)
            current = [clause]
            current_len = len(clause)
        else:
            current.append(clause)
            current_len += len(clause)
    if current:
        groups.append(current)

    parts: list[IndexedPart] = []
    for grp in groups:
        first_m = CLAUSE_NUM_RE.match(grp[0])
        last_m = CLAUSE_NUM_RE.match(grp[-1])
        if first_m and last_m:
            label = (
                f"clause ({first_m.group(1)})"
                if first_m.group(1) == last_m.group(1)
                else f"clauses ({first_m.group(1)})-({last_m.group(1)})"
            )
        else:
            label = "part"
        part_text = f"{header}\n" + "\n".join(grp) if header else "\n".join(grp)
        parts.append(_to_part(chunk, text=part_text.strip(), part=label, is_whole=False))

    return parts


def _to_part(chunk: dict, text: str, part: str, is_whole: bool) -> IndexedPart:
    return IndexedPart(
        id=chunk["id"],
        act_id=chunk["act_id"],
        act_name=chunk["act_name"],
        short_name=chunk["short_name"],
        section=chunk["section"],
        title=chunk["title"],
        chapter=chunk["chapter"],
        page_start=chunk["page_start"],
        page_end=chunk["page_end"],
        part=part,
        text=text,
        is_whole=is_whole,
    )


def _extract_explicit_refs(query: str) -> tuple[set[str], set[str]]:
    """Detect explicit Act names and section numbers mentioned in a query."""
    acts = {act_id for pattern, act_id in ACT_ALIASES if pattern.search(query)}
    sections = set()
    for m in SECTION_REF_RE.finditer(query):
        num = m.group(1) or m.group(2)
        if num and 1 <= int(num) <= 531:
            sections.add(num)
    return acts, sections


class LawSearchIndex:
    """In-memory BM25 index built from chunks.json."""

    def __init__(self, chunks_path: Path = CHUNKS_PATH) -> None:
        with open(chunks_path, encoding="utf-8") as f:
            raw_chunks: list[dict] = json.load(f)

        self.parts: list[IndexedPart] = []
        for chunk in raw_chunks:
            if len(chunk["text"]) > SPLIT_THRESHOLD_CHARS:
                self.parts.extend(_split_long_section(chunk))
            else:
                self.parts.append(_to_part(chunk, text=chunk["text"], part="", is_whole=True))

        corpus_tokens = [
            tokenize(
                f"{p.act_name} {p.short_name} section {p.section} "
                f"{p.title} {p.title} {p.title} {p.part} {p.text}"
            )
            for p in self.parts
        ]
        self._bm25 = BM25Okapi(corpus_tokens, b=0.4)

    def search(self, query: str, top_k: int = 5, raw_query: str = "") -> list[dict]:
        """Return top matching whole sections or relevant sub-parts of long sections."""
        combined = f"{raw_query} {query}".strip()
        q_tokens = tokenize(combined)
        explicit_acts, explicit_sections = _extract_explicit_refs(combined)

        if not q_tokens and not explicit_sections:
            return []

        scores = list(self._bm25.get_scores(q_tokens)) if q_tokens else [0.0] * len(self.parts)
        ranked_indices = sorted(range(len(self.parts)), key=lambda i: scores[i], reverse=True)

        # Boost explicit Act + section mentions first, then matching Act hits, then other hits.
        exact_hits: list[int] = []
        act_hits: list[int] = []
        other_hits: list[int] = []
        for idx in ranked_indices:
            part = self.parts[idx]
            is_exact = part.section in explicit_sections and (
                not explicit_acts or part.act_id in explicit_acts
            )
            if is_exact and (explicit_acts or scores[idx] > 0):
                exact_hits.append(idx)
            elif explicit_acts and part.act_id in explicit_acts and scores[idx] > 0:
                act_hits.append(idx)
            elif scores[idx] > 0:
                other_hits.append(idx)

        results: list[dict] = []
        for idx in (exact_hits + act_hits + other_hits)[:top_k]:
            p = self.parts[idx]
            results.append(
                {
                    "id": p.id,
                    "act_id": p.act_id,
                    "act_name": p.act_name,
                    "short_name": p.short_name,
                    "section": p.section,
                    "title": p.title,
                    "chapter": p.chapter,
                    "page_start": p.page_start,
                    "page_end": p.page_end,
                    "part": p.part,
                    "is_whole": p.is_whole,
                    "score": round(float(scores[idx]), 3),
                    "text": p.text,
                }
            )
        return results
