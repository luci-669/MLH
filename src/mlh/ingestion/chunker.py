"""Parse the four Indian Act PDFs into validated section chunks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from mlh.ingestion.pdf_extractor import extract_pdf

SOURCE_DIR = Path("data/source_documents")
OUTPUT_PATH = Path("data/processed/chunks.json")


@dataclass(frozen=True)
class ActSpec:
    act_id: str
    filename: str
    act_name: str
    short_name: str
    expected_sections: int
    start_page: int
    end_page: int | None
    title_above_number: bool = False


ACT_SPECS: list[ActSpec] = [
    ActSpec(
        act_id="bnss",
        filename="bnss.pdf",
        act_name="Bharatiya Nagarik Suraksha Sanhita, 2023",
        short_name="BNSS",
        expected_sections=531,
        start_page=18,
        end_page=174,
    ),
    ActSpec(
        act_id="bns",
        filename="bns.pdf",
        act_name="Bharatiya Nyaya Sanhita, 2023",
        short_name="BNS",
        expected_sections=358,
        start_page=74,
        end_page=237,
        title_above_number=True,
    ),
    ActSpec(
        act_id="consumer",
        filename="consumer.pdf",
        act_name="Consumer Protection Act, 2019",
        short_name="Consumer Protection Act",
        expected_sections=107,
        start_page=4,
        end_page=39,
    ),
    ActSpec(
        act_id="rti",
        filename="rti.pdf",
        act_name="Right to Information Act, 2005",
        short_name="RTI",
        expected_sections=31,
        start_page=6,
        end_page=24,
    ),
]

CHAPTER_RE = re.compile(r"^CHAP(?:T|I['’])ER\s+([IVXLC]+[A-Z]?)\b(.*)$")
SUBCHAPTER_RE = re.compile(r"^[A-Z]\.\s*[—–-]\s*\S")
SECTION_START_RE = re.compile(r"^(\d{1,3})\.\s*(.+)$")
INLINE_TITLE_RE = re.compile(r"^\d{1,3}\.\s*(.+?)\s*(?:\.\s*[—–-]|[—–])\s*")
PAGE_NUM_RE = re.compile(r"^\d{1,3}$")
RTI_HEADER_RE = re.compile(r"^Right to Information\s+(?:Act|\.4ct|4ct)\b", re.I)
BNS_SUBHEAD_RE = re.compile(r"^Of\s+[a-z]")
RULE_LINE_RE = re.compile(r"^[_—–\-]{3,}$")
SOLITARY_CHAR_RE = re.compile(r"^[a-zA-Z]$")


def _clean_page_lines(spec: ActSpec, page_number: int, text: str) -> list[str]:
    """Strip recurring headers, footers, page numbers, and known footnotes."""
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned: list[str] = []

    skip_consumer_footnote = False
    for idx, line in enumerate(raw_lines):
        if idx == 0 and PAGE_NUM_RE.match(line):
            continue

        if spec.act_id == "bnss" and line == "IndiaCode":
            continue

        if spec.act_id == "consumer" and page_number == 4:
            if line.startswith("*. Vide notification No.") or line.startswith("1. 20th July, 2020."):
                skip_consumer_footnote = True
            if skip_consumer_footnote:
                continue

        if spec.act_id == "rti" and page_number >= 7:
            if idx <= 4 and (
                RTI_HEADER_RE.match(line)
                or (line.startswith("(") and ("Chapter " in line or "Commissions, appeal" in line))
                or line == "Commissions, appeal and penalties.)"
            ):
                continue
            if idx == len(raw_lines) - 1 and SOLITARY_CHAR_RE.match(line):
                continue

        cleaned.append(line)

    return cleaned


def _is_section_start(spec: ActSpec, line: str, expected_num: int) -> bool:
    """Match the exact next sequential section number to skip footnotes/lists."""
    m = SECTION_START_RE.match(line)
    if not m or int(m.group(1)) != expected_num:
        return False

    rest = m.group(2).strip()
    if not rest:
        return False

    if spec.act_id == "consumer":
        if re.match(r"^\d{1,2}(?:st|nd|rd|th)\s+[A-Z][a-z]+,\s+\d{4}", rest):
            return False

    return True


def _extract_inline_title(section_text: str) -> str:
    """Extract section heading from 'N. Title.—Body' style text."""
    head = " ".join(section_text.split())[:350]
    m = INLINE_TITLE_RE.match(head)
    if m:
        return m.group(1).strip(" .")

    m2 = re.match(r"^\d{1,3}\.\s*([^.]{2,140})", head)
    return m2.group(1).strip(" .") if m2 else ""


def _is_all_caps_heading(line: str) -> bool:
    letters = [ch for ch in line if ch.isalpha()]
    return bool(letters) and all(ch.isupper() for ch in letters)


def _strip_trailing_headings(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop trailing chapter/sub-chapter headers belonging to the next section."""
    end = len(lines)
    while end > 0 and (
        SUBCHAPTER_RE.match(lines[end - 1][1])
        or BNS_SUBHEAD_RE.match(lines[end - 1][1])
        or lines[end - 1][1] == "SECTIONS"
    ):
        end -= 1

    probe = end
    while probe > 0 and _is_all_caps_heading(lines[probe - 1][1]):
        if CHAPTER_RE.match(lines[probe - 1][1]):
            end = probe - 1
            break
        probe -= 1

    return lines[:end]


def _extract_bns_lines_with_style(spec: ActSpec, pdf_path: Path) -> list[tuple[int, str, str]]:
    """Read BNS body lines tagged as 'bold', 'bold_italic', or 'body'."""
    styled_lines: list[tuple[int, str, str]] = []

    with pymupdf.open(pdf_path) as doc:
        last = spec.end_page or doc.page_count
        for p_idx in range(spec.start_page - 1, last):
            page_num = p_idx + 1
            data = doc[p_idx].get_text("dict")
            for block in data["blocks"]:
                for ln in block.get("lines", []):
                    spans = [s for s in ln.get("spans", []) if s["text"].strip()]
                    if not spans:
                        continue
                    text = "".join(s["text"] for s in ln["spans"]).strip()
                    if not text:
                        continue
                    if text in ("Chapters and Sections", "HomePage", "Note: For Reference only."):
                        continue
                    if RULE_LINE_RE.match(text):
                        continue
                    word_spans = [s for s in spans if any(ch.isalnum() for ch in s["text"])] or spans
                    all_bold = all(s["flags"] & 16 for s in word_spans)
                    has_italic = any(s["flags"] & 2 for s in word_spans)
                    if all_bold and not has_italic:
                        style = "bold"
                    elif all_bold and has_italic:
                        style = "bold_italic"
                    else:
                        style = "body"
                    styled_lines.append((page_num, text, style))

    return styled_lines


def _extract_bns_chunks(spec: ActSpec, source_dir: Path) -> list[dict]:
    """Parse BNS using font style so titles above 'N.' never swallow body text."""
    styled = _extract_bns_lines_with_style(spec, source_dir / spec.filename)

    starts: list[tuple[int, int]] = []
    expected = 1
    for i, (_, line, _) in enumerate(styled):
        if _is_section_start(spec, line, expected):
            starts.append((expected, i))
            expected += 1

    chapter_at: list[str] = []
    current_chapter = ""
    for i, (_, line, _) in enumerate(styled):
        m = CHAPTER_RE.match(line)
        if m:
            label = f"CHAPTER {m.group(1)}"
            parts: list[str] = []
            rest = m.group(2).strip(" -—:")
            if rest:
                parts.append(rest)
            j = i + 1
            while j < len(styled) and _is_all_caps_heading(styled[j][1]) and not CHAPTER_RE.match(styled[j][1]):
                parts.append(styled[j][1])
                j += 1
            current_chapter = f"{label} - {' '.join(parts)}" if parts else label
        chapter_at.append(current_chapter)

    def _pop_next_header(lines: list[tuple[int, str, str]]) -> tuple[list[tuple[int, str, str]], str]:
        """Pop the next section's bold title plus any preceding sub-head/chapter block."""
        idx = len(lines) - 1
        title_parts: list[str] = []
        while idx >= 0:
            _, text, style = lines[idx]
            if style != "bold" or CHAPTER_RE.match(text) or _is_all_caps_heading(text):
                break
            title_parts.insert(0, text)
            idx -= 1

        # Drop any bold-italic sub-group heading (e.g. "Of theft", "helpless person")
        # and trailing CHAPTER block that introduce the next section.
        while idx >= 0:
            _, text, style = lines[idx]
            if style == "bold_italic" or BNS_SUBHEAD_RE.match(text):
                idx -= 1
                continue
            break

        cleaned_pairs = _strip_trailing_headings([(pg, txt) for pg, txt, _ in lines[: idx + 1]])
        return lines[: len(cleaned_pairs)], " ".join(title_parts).strip(" .")

    preamble = styled[: starts[0][1]] if starts else []
    _, first_title = _pop_next_header(preamble)
    titles: list[str] = [first_title]
    cleaned_bodies: list[list[tuple[int, str]]] = []

    for pos, (_, start_idx) in enumerate(starts):
        end_idx = starts[pos + 1][1] if pos + 1 < len(starts) else len(styled)
        raw_body = styled[start_idx:end_idx]
        if pos < len(starts) - 1:
            trimmed, next_title = _pop_next_header(raw_body)
            titles.append(next_title)
            cleaned_bodies.append([(pg, txt) for pg, txt, _ in trimmed])
        else:
            cleaned_bodies.append([(pg, txt) for pg, txt, _ in raw_body])

    chunks: list[dict] = []
    for pos, (sec_num, start_idx) in enumerate(starts):
        body_lines = cleaned_bodies[pos]
        text = "\n".join(line for _, line in body_lines).strip()
        chunks.append(
            {
                "id": f"{spec.act_id}:{sec_num}",
                "act_id": spec.act_id,
                "act_name": spec.act_name,
                "short_name": spec.short_name,
                "section": str(sec_num),
                "title": titles[pos],
                "chapter": chapter_at[start_idx],
                "page_start": body_lines[0][0],
                "page_end": body_lines[-1][0],
                "text": text,
            }
        )
    return chunks


def _extract_inline_chunks(spec: ActSpec, all_lines: list[tuple[int, str]]) -> list[dict]:
    """Parse Acts where each section starts with 'N. Title.—Body'."""
    starts: list[tuple[int, int, str]] = []
    expected = 1
    current_chapter = ""

    for i, (_, line) in enumerate(all_lines):
        m = CHAPTER_RE.match(line)
        if m:
            label = f"CHAPTER {m.group(1)}"
            parts: list[str] = []
            rest = m.group(2).strip(" -—:")
            if rest:
                parts.append(rest)
            j = i + 1
            while j < len(all_lines) and _is_all_caps_heading(all_lines[j][1]) and not CHAPTER_RE.match(all_lines[j][1]):
                parts.append(all_lines[j][1])
                j += 1
            current_chapter = f"{label} - {' '.join(parts)}" if parts else label

        if _is_section_start(spec, line, expected):
            starts.append((expected, i, current_chapter))
            expected += 1

    chunks: list[dict] = []
    for pos, (sec_num, start_idx, chapter) in enumerate(starts):
        end_idx = starts[pos + 1][1] if pos + 1 < len(starts) else len(all_lines)
        body_lines = _strip_trailing_headings(all_lines[start_idx:end_idx])
        text = "\n".join(line for _, line in body_lines).strip()
        chunks.append(
            {
                "id": f"{spec.act_id}:{sec_num}",
                "act_id": spec.act_id,
                "act_name": spec.act_name,
                "short_name": spec.short_name,
                "section": str(sec_num),
                "title": _extract_inline_title(text),
                "chapter": chapter,
                "page_start": body_lines[0][0],
                "page_end": body_lines[-1][0],
                "text": text,
            }
        )
    return chunks


def parse_act(spec: ActSpec, source_dir: Path = SOURCE_DIR) -> list[dict]:
    """Extract and chunk a single Act PDF."""
    if spec.title_above_number:
        return _extract_bns_chunks(spec, source_dir)

    data = extract_pdf(str(source_dir / spec.filename))
    end_page = spec.end_page or data["page_count"]

    all_lines: list[tuple[int, str]] = []
    for page in data["pages"]:
        pg = page["page_number"]
        if pg < spec.start_page or pg > end_page:
            continue
        for line in _clean_page_lines(spec, pg, page["text"]):
            all_lines.append((pg, line))

    return _extract_inline_chunks(spec, all_lines)


def validate_chunks(chunks: list[dict]) -> dict[str, int]:
    """Verify exact section counts, contiguous numbering, and non-empty fields."""
    by_act: dict[str, list[dict]] = {}
    seen_ids: set[str] = set()
    for chunk in chunks:
        cid = chunk["id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate chunk id: {cid}")
        seen_ids.add(cid)
        if not chunk["text"].strip():
            raise ValueError(f"Empty text in {cid}")
        by_act.setdefault(chunk["act_id"], []).append(chunk)

    counts: dict[str, int] = {}
    for spec in ACT_SPECS:
        items = by_act.get(spec.act_id, [])
        nums = [int(c["section"]) for c in items]
        expected_nums = list(range(1, spec.expected_sections + 1))
        if nums != expected_nums:
            missing = sorted(set(expected_nums) - set(nums))
            raise ValueError(
                f"{spec.act_id}: got {len(items)} sections, expected "
                f"{spec.expected_sections}. Missing: {missing[:10]}"
            )
        counts[spec.act_id] = len(items)
    return counts


def build_chunks(source_dir: Path = SOURCE_DIR, output_path: Path = OUTPUT_PATH) -> list[dict]:
    """Build and validate chunks for all four Acts and write chunks.json."""
    all_chunks: list[dict] = []
    for spec in ACT_SPECS:
        all_chunks.extend(parse_act(spec, source_dir))

    validate_chunks(all_chunks)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    return all_chunks


def main() -> None:
    chunks = build_chunks()
    counts = validate_chunks(chunks)
    print(f"Wrote {len(chunks)} chunks to {OUTPUT_PATH}")
    for act_id, count in counts.items():
        print(f"  {act_id}: {count}")


if __name__ == "__main__":
    main()
