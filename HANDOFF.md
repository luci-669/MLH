# HANDOFF — Know Your Rights (Lucii)

Last updated: after Commit 5 (`Dockerfile` and `.dockerignore`).

## Done
- **Task 1 (committed `7a54d7d`):**
  - PDF ingestion & chunking in `src/mlh/ingestion/chunker.py` for all four Acts.
  - Exact counts validated in `data/processed/chunks.json` (**1,027 sections**, 1.42 MB):
    - BNSS: **531**
    - BNS: **358** (title-above-number parsed via PyMuPDF font flags)
    - Consumer Protection Act: **107** (Section 2 intact with 47/47 clauses)
    - RTI: **31** (OCR spacing/heading quirks handled; original OCR typos inside text left untouched)
  - `.gitignore` ignores `.env`, `.venv/`, `data/processed/extracted_pdf.json`, and `_reference/`.
- **Commit 1 (done):**
  - Added `rank-bm25`, `google-genai`, `python-dotenv`; removed stale `my-app` workspace member from `pyproject.toml`.
  - `src/mlh/search.py`: BM25 index (`b=0.4`, title 3×) keeping normal sections whole (`bnss:35`, `bns:303`, `rti:6`) and splitting only oversized sections (`>7500` chars) in memory along top-level `(n)` clauses.
  - `src/mlh/llm.py`: `google-genai` client using **only** `gemma-4-26b-a4b-it` (fallback `gemma-4-31b-it`), `store=False`, `HttpOptions(timeout=30_000, retry_options=HttpRetryOptions(attempts=1))`, raises `GemmaBusyError` cleanly on 503/timeout without SDK retry loops.
  - `src/mlh/api.py`: `GET /health` and `POST /ask` (returns HTTP 503 on `GemmaBusyError`/`MissingAPIKeyError`). `src/api.py` re-exports `mlh.api:app`.
  - Verified with mocked 503/fallback tests (zero live Gemma calls).

- **Commit 2 (done):**
  - Identity constants (`Lucii`, `"Know your rights, Apni Bhasha mai."`, `Junaid`) added to `ANSWER_SYSTEM_PROMPT` (introduce only when asked).
  - Direct identity matcher in `src/mlh/api.py` replies instantly in English, Hindi, or Gujarati for identity questions without spending a Gemma call.

- **Commit 3 (done):**
  - Added `python-multipart` dependency.
  - `src/mlh/uploads.py`: in-memory magic-byte validation (`PDF`, `JPEG`, `PNG`, `WebP`), 5 MB & 10-page limits, rejects encrypted/corrupt/empty files, extracts text from typed PDFs, renders scanned PDF pages to JPEG in memory for Gemma 4 (never writes to disk).
  - `POST /upload` in `src/mlh/api.py` + `DOCUMENT_SYSTEM_PROMPT` in `src/mlh/llm.py` treating document text/images as untrusted data and ignoring embedded instructions.

- **Commit 4 (done):**
  - `src/mlh/static/index.html`: single plain HTML/CSS/JS page served at `GET /` (phone & PC responsive, chat thread, Auto/English/Hindi/Gujarati language choice, file + camera upload with 5 MB client check, citation pills, loading & error states, XSS-safe `textContent` rendering, dark-mode support, "not legal advice" disclaimer with clickable `tel:15100` & `tel:112`).

- **Commit 5 (done):**
  - `Dockerfile` (`ghcr.io/astral-sh/uv:python3.13-bookworm-slim`, single uvicorn worker for Render 512 MB free tier, copies only `src/` and `data/processed/chunks.json`).
  - `.dockerignore` excludes `.env`, `.git`, `.venv`, `_reference`, `tests`, `data/source_documents`, and `data/processed/extracted_pdf.json`.

## Left (in commit order)
6. Size & rate limits, basic tests (`pytest`), honest `README.md`.

## How to Run
```bash
uv sync --frozen
uv run uvicorn mlh.api:app --reload
# Rebuild chunks only if source PDFs change:
uv run python -m mlh.ingestion.chunker
```
Requires `GEMINI_API_KEY` in `.env` or environment variables. Never commit `.env`.

## Untested
- Live end-to-end Gemma 4 `/ask` answers (blocked by HTTP 503 "high demand" on both `gemma-4-26b-a4b-it` and `gemma-4-31b-it` during testing; `GET /v1beta/models` returned 200 and two short probes succeeded after 74s/94s retries).
- Hindi/Gujarati/Hinglish live LLM query rewriting and response quality.
- Observed OCR errors in `rti.pdf` (e.g., `(/)` for `(1)`, `Ftight`, `tiansfer`, `Govemment`, `judisdiction`) are intentionally left unedited in `chunks.json`.
- `bnss.pdf` body omits the `CHAPTER V` heading on p.29, so `bnss:35` inherits `CHAPTER IV` from the preceding body heading.
