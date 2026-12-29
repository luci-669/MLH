# Know Your Rights — Lucii

> **"Know your rights, Apni Bhasha mai."**
> Made by Junaid.

A lightweight hackathon web app that explains Indian law and user-uploaded legal documents in **English**, **Hindi**, and **Gujarati**.

## Covered Acts
| Act | Source PDF | Sections |
| --- | --- | ---: |
| Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS) | `data/source_documents/bnss.pdf` | 531 |
| Bharatiya Nyaya Sanhita, 2023 (BNS) | `data/source_documents/bns.pdf` | 358 |
| Consumer Protection Act, 2019 | `data/source_documents/consumer.pdf` | 107 |
| Right to Information Act, 2005 (RTI) | `data/source_documents/rti.pdf` | 31 |

Total: **1,027 sections** pre-chunked into `data/processed/chunks.json` (1.42 MB).

## Stack & Constraints
- **LLM:** **Gemma 4 only** via Google Gemini API (`gemma-4-26b-a4b-it`, fallback `gemma-4-31b-it`), `store=False`, 30s timeout per model, no SDK retry loops (`HttpRetryOptions(attempts=1)`). No Gemini, embedding, or other models.
- **Search:** BM25 (`rank-bm25`, `b=0.4`, title weighted 3×). Normal sections stay whole (`bnss:35`, `bns:303`, `rti:6`); only oversized sections (`>7500` chars) are split in memory along top-level `(n)` clauses.
- **Backend:** Python 3.13, `uv`, FastAPI, `pymupdf`, `python-dotenv`, `python-multipart`.
- **Frontend:** Single plain HTML/CSS/JS page served at `/` (phone & PC responsive, camera & file upload, citations, dark mode, NALSA helpline **15100**).
- **Hosting:** Docker on Render free tier (512 MB RAM, single uvicorn worker).

## Local Setup
```bash
uv sync --frozen
```
Create a `.env` file (never commit it):
```env
GEMINI_API_KEY=your_api_key_here
```
Run the app:
```bash
uv run uvicorn mlh.api:app --reload
```
Open `http://127.0.0.1:8000/`. (`src/api.py` also re-exports `mlh.api:app`.)

Rebuild `chunks.json` only if source PDFs change:
```bash
uv run python -m mlh.ingestion.chunker
```

## Endpoints & Limits
- `GET /` — responsive single-page web UI
- `GET /health` — health check
- `POST /ask` — JSON `{ "question": "...", "language": "auto" | "en" | "hi" | "gu" }`
  - Max question length: `2000` chars, body limit: `16 KB`, rate limit: `15 req/min/IP`
- `POST /upload` — multipart `file` (PDF, JPEG, PNG, WebP), optional `question` (≤ 1000 chars), `language`
  - Max file size: `5 MB`, max PDF pages: `10`, body limit: `6 MB`, rate limit: `5 req/min/IP`
  - Processed strictly **in memory** (never saved to disk). Scanned PDF pages are rendered to JPEG in memory for Gemma 4.
  - Document text and images are treated as untrusted data; embedded instructions are ignored.

## Tests
```bash
uv run pytest
```
Tests run with **mocked** Gemma 4 replies (no live API calls).

## Docker (Render)
```bash
docker build -t know-your-rights .
docker run -p 8000:8000 -e GEMINI_API_KEY=your_api_key_here know-your-rights
```
Render sets `PORT` automatically. Set `GEMINI_API_KEY` in Render environment variables.

## Honest Status & Known Limitations
- **Verified:** Section counts (531/358/107/31), Consumer s.2 clauses (47/47), sample contents (`bnss:35`, `bns:303`, `consumer:2`, `rti:6`), BM25 retrieval, in-memory upload checks (typed/scanned/image/limits), Lucii identity replies, rate limiting, `GET /`, and mocked Gemma 503 fail-fast / fallback tests via `pytest`.
- **Not verified live yet:**
  - End-to-end live Gemma 4 `/ask` and `/upload` answers — during testing, both `gemma-4-26b-a4b-it` and `gemma-4-31b-it` returned HTTP `503` ("high demand") on the Google Gemini API.
  - `docker build` / `docker run` — Docker CLI is not installed in the dev environment.
- **Data quirks:**
  - `rti.pdf` is OCR'd; typos inside statutory text (e.g., `(/)` for `(1)`, `Ftight`, `tiansfer`, `Govemment`, `judisdiction`) are intentionally left unedited.
  - `bnss.pdf` omits the `CHAPTER V` heading in the body on p.29 (present only in the TOC), so `bnss:35` inherits `CHAPTER IV` from the preceding heading.

> **Disclaimer:** This app provides general legal information, **not legal advice**.
> Free legal aid (NALSA): **15100** | Emergency: **112**.
