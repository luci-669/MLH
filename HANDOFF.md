# HANDOFF — Know Your Rights (Lucii)

Last updated: on branch `auth` — Supabase Auth + saved chats complete.

## Done
- **Task 1 (`7a54d7d`):**
  - PDF ingestion & chunking in `src/mlh/ingestion/chunker.py` for all four Acts.
  - Validated `data/processed/chunks.json` (**1,027 sections**, 1.42 MB): BNSS **531**, BNS **358**, Consumer Protection Act **107** (Section 2 intact with 47/47 clauses), RTI **31**.
  - `.gitignore` ignores `.env`, `.venv/`, `data/processed/extracted_pdf.json`, and `_reference/`.
- **Commit 1 (`a743bc8`):**
  - `src/mlh/search.py`: BM25 index (`b=0.4`, title 3×); keeps normal sections whole (`bnss:35`, `bns:303`, `rti:6`), splits only oversized sections (`>7500` chars) in memory along top-level `(n)` clauses.
  - `src/mlh/llm.py`: **Gemma 4 only** (`gemma-4-26b-a4b-it`, fallback `gemma-4-31b-it`), `store=False`, `HttpOptions(timeout=30_000, retry_options=HttpRetryOptions(attempts=1))` (fail fast on 503/timeout, no SDK retries).
  - `src/mlh/api.py` (`GET /health`, `POST /ask`) and `src/api.py` re-export.
- **Commit 2 (`39d355a`):**
  - Identity: **Lucii**, `"Know your rights, Apni Bhasha mai."`, made by **Junaid** — introduced only when asked (EN/HI/GU instant replies + system prompt rule).
- **Commit 3 (`f814038`):**
  - `src/mlh/uploads.py` & `POST /upload`: in-memory magic-byte validation (PDF, JPEG, PNG, WebP), max 5 MB & 10 pages, typed PDF text extraction, scanned PDF rendered to JPEG in memory, never saved to disk, prompt-injection guard ignoring embedded instructions.
- **Commit 4 (`40ec082`):**
  - `src/mlh/static/index.html` at `GET /`: responsive phone/PC chat UI, Auto/English/Hindi/Gujarati selector, file + camera upload, citation pills, loading/error states, XSS-safe rendering, dark mode, "not legal advice" note with **15100** & **112**.
- **Commit 5 (`c7f3e0f`):**
  - `Dockerfile` (`ghcr.io/astral-sh/uv:python3.13-bookworm-slim`, single uvicorn worker for Render 512 MB free tier) and `.dockerignore`.
- **Commit 6 (`6ff5b90`):**
  - `src/mlh/security.py`: bounded per-IP sliding-window rate limits (`/ask`: 15/min, `/upload`: 5/min), body size guards (`/ask`: 16 KB, `/upload`: 6 MB), security headers (`nosniff`, `DENY`, `no-referrer`).
  - `tests/test_app.py` (`pytest` + `httpx` dev deps): chunking counts/spot checks, search whole-vs-split, upload validation/limits, rate limiter, `GET /`, identity, mocked Gemma 503 fail-fast, mocked `/upload` injection guard & 429.
  - Honest `README.md`.
- **UI redesign & Gemma 503 retries (`65c264e`, `86fd6a0`):**
  - `src/mlh/static/index.html`: full-window modern chat layout (navy `#0B1F4D` left sidebar / mobile slide-in drawer, centered 800px column, floating composer sliding from hero to bottom, unboxed answers with citations & Copy button).
  - `src/mlh/llm.py`: `/ask` and `/upload` retry Gemma 4 only on HTTP 503 (`gemma-4-26b-a4b-it` → `gemma-4-31b-it`, wait 5s, repeat, wait 15s, repeat; 90s per call, 180s total; query rewrite stays single-round).
- **Supabase accounts & saved chats (branch `auth`):**
  - `supabase/schema.sql`: `chats` and `messages` tables, `ON DELETE CASCADE`, strict RLS policies (own data only), concurrency-safe `pg_advisory_xact_lock` triggers for 10 chats/user and 20 user questions/chat, `updated_at` bump trigger. No `service_role`.
  - `src/mlh/supabase.py`: stdlib HTTP client for Supabase Auth + PostgREST using only `SUPABASE_URL` and `SUPABASE_ANON_KEY`; always forwards the user's Bearer token for DB calls.
  - `src/mlh/api.py`: `/auth/signup`, `/auth/signin`, `/auth/refresh`, `/auth/signout`, `/auth/me`, `/chats`, `/chats/{chat_id}` (`GET`/`DELETE`), plus optional saving & server-side limit checks on `/ask` and `/upload` (never stores file bytes; passes last 6 messages for follow-ups; existing rate limits kept).
  - `src/mlh/llm.py`: optional `history` (last 6 messages) inside `<conversation>` for follow-ups.
  - `src/mlh/static/index.html`: Sign in / Sign up / Sign out modal + "Continue as guest", sidebar saved chats list (newest first, delete with confirm), `3/10 chats` & `5/20 questions` counts, guest follow-up history, token refresh.
  - `tests/test_app.py`: added tests for schema security/limits, unauthenticated 401s, invalid token 401, guest mode + history, 10-chat & 20-question limits before Gemma, and cross-user 404.

## Left
- Run `supabase/schema.sql` in Supabase SQL Editor and set `SUPABASE_URL` + `SUPABASE_ANON_KEY` in `.env` / Render env vars.
- Live end-to-end test of Supabase signup/signin/RLS/saved chats on branch `auth` before merging to `main`.

## How to Run
```bash
uv sync --frozen
# Create .env with GEMINI_API_KEY=... (never commit .env)
uv run uvicorn mlh.api:app --reload
uv run pytest
```
Open `http://127.0.0.1:8000/`.

## Untested
- Live end-to-end Gemma 4 `/ask` and `/upload` replies (both `gemma-4-26b-a4b-it` and `gemma-4-31b-it` returned HTTP 503 "high demand" during earlier testing; subsequent tests used mocked replies per user request).
- Hindi/Gujarati/Hinglish live query rewriting and multimodal image/scanned-PDF accuracy with Gemma 4.
- `docker build` / `docker run` (Docker CLI is not installed in this environment).
- Known source data quirks: `rti.pdf` OCR typos left unedited in `chunks.json`; `bnss.pdf` omits `CHAPTER V` heading in body p.29 (so `bnss:35` inherits `CHAPTER IV`).
