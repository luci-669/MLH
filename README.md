# Lucii: Know Your Rights
 
*Know your rights, Apni Bhasha mai.*
 
**Live app: https://mlh-zhg7.onrender.com**
 
> The app runs on a free server that sleeps when idle, so the first visit can take a minute. Gemma can also be busy at times; if so, try again shortly.
 
Lucii helps people understand Indian law and their own legal documents in simple language. Ask a question, or upload a notice or complaint, and get an explanation that points to the Act and section it relies on.
 
Built by **Mohammed Junaid Ansari** for the MLH "Best Use of Gemma 4" category.
 
## Why
 
Legal documents are hard to read, especially when they are not in your own language. Lucii aims to help someone understand what a document says, what their rights are and what they can do next.
 
## Features
 
- Questions in English, Hindi, Gujarati or mixed language
- Answers that cite Act names and section numbers
- Upload of PDF, scanned PDF or photo (JPEG, PNG, WebP), up to 5 MB and 10 pages
- Sign up and saved chats (10 chats per user, 20 questions per chat), or guest mode with nothing saved
- A chat interface for phone and desktop
 
## Laws covered
 
| Act | Sections |
|---|---|
| Bharatiya Nagarik Suraksha Sanhita, 2023 | 531 |
| Bharatiya Nyaya Sanhita, 2023 | 358 |
| Consumer Protection Act, 2019 | 107 |
| Right to Information Act, 2005 | 31 |
 
## How it works
 
```text
Question or document
  -> Gemma 4 understands it (and reads images)
  -> BM25 keyword search finds matching sections
  -> Gemma 4 explains them in the user's language
```
 
**Gemma 4 is the only AI model used** (`gemma-4-26b-a4b-it`, with `gemma-4-31b-it` as fallback), through the Google Gemini API. Search uses BM25, a ranking formula rather than a model.
 
## Tech stack
 
Python 3.13, FastAPI, uv, PyMuPDF, rank-bm25, Supabase (login and database), plain HTML/CSS/JavaScript, Docker, Render.
 
## Project layout
 
```text
src/mlh/
  api.py            routes
  llm.py            Gemma calls and retries
  search.py         BM25 search
  uploads.py        document and image handling
  supabase.py       accounts and saved chats
  security.py       rate and size limits
  ingestion/        PDF to section chunks
  static/           web page
supabase/schema.sql database, access rules and limits
data/               Act PDFs and processed chunks
tests/              tests
```
 
## Run it yourself
 
```bash
git clone https://github.com/luci-669/MLH.git
cd MLH
uv sync
```
 
Create a `.env` file (never commit it):
 
```text
GEMINI_API_KEY=your_key
SUPABASE_URL=your_project_url
SUPABASE_ANON_KEY=your_publishable_key
```
 
For accounts, run `supabase/schema.sql` in your Supabase SQL Editor. Then:
 
```bash
uv run uvicorn mlh.api:app --reload
uv run pytest
```
 
Open http://127.0.0.1:8000.
 
## Privacy and safety
 
- Uploaded files are processed in memory and are not saved by the app.
- Questions and document contents are sent to Google's API. On the free tier, Google may use them to improve its products, so **do not upload real sensitive documents**.
- If you sign in, your questions and the answers are stored in Supabase.
 
## Limitations
 
- **This is legal information, not legal advice.** Answers can be wrong or incomplete. Check the official text or ask a lawyer.
- Only the four Acts above are covered, and the copies used may not include the latest amendments.
- The RTI source PDF has some text-recognition errors.
- Hindi, Gujarati and photo reading need more testing.
 
**Free legal aid (NALSA): 15100. Emergency: 112.**
 