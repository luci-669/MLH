"""FastAPI application for Know Your Rights."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from mlh.llm import (
    APP_CREATOR,
    APP_NAME,
    APP_TAGLINE,
    GemmaBusyError,
    MissingAPIKeyError,
    explain_document,
    generate_legal_answer,
    rewrite_query_for_search,
)
from mlh.search import LawSearchIndex, _extract_explicit_refs
from mlh.security import (
    MAX_ASK_BODY_BYTES,
    MAX_UPLOAD_BODY_BYTES,
    RateLimiter,
    get_client_ip,
)
from mlh.uploads import MAX_UPLOAD_BYTES, UploadValidationError, prepare_upload

LEGAL_NOTE = "Legal information, not legal advice. Free legal aid: 15100. Emergency: 112."

IDENTITY_RE = re.compile(
    r"^\s*(?:"
    r"who\s+(?:are|r)\s+you|what(?:'s|\s+is)\s+your\s+name|tell\s+me\s+about\s+yourself|"
    r"who\s+(?:made|built|created)\s+you|introduce\s+yourself|"
    r"tum\s+kaun\s+ho|aap\s+kaun\s+ho|tera\s+naam\s+kya\s+hai|tumhara\s+naam\s+kya\s+hai|"
    r"tumhe\s+kisne\s+banaya|aapko\s+kisne\s+banaya|"
    r"आप\s*कौन\s*(?:हैं|हो)|तुम\s*कौन\s*हो|तुम्हारा\s*नाम\s*क्या\s*है|आपका\s*नाम\s*क्या\s*है|"
    r"आपको\s*किसने\s*बनाया|तुम्हें\s*किसने\s*बनाया|"
    r"તમે\s*કોણ\s*છો|તારું\s*નામ\s*શું\s*છે|તમારું\s*નામ\s*શું\s*છે|તમને\s*કોણે\s*બનાવ્યા"
    r")\s*[?!।.]*\s*$",
    re.I,
)

IDENTITY_REPLIES = {
    "en": (
        f'I am {APP_NAME}. "{APP_TAGLINE}" '
        f"I was made by {APP_CREATOR} to explain Indian law and legal documents "
        "(BNSS, BNS, Consumer Protection Act, and RTI) in simple English, Hindi, and Gujarati."
    ),
    "hi": (
        f'मैं {APP_NAME} हूँ। "{APP_TAGLINE}" '
        f"मुझे {APP_CREATOR} ने बनाया है ताकि मैं भारतीय कानून (BNSS, BNS, Consumer Protection Act और RTI) "
        "और कानूनी दस्तावेजों को सरल हिंदी, अंग्रेजी और गुजराती में समझा सकूँ।"
    ),
    "gu": (
        f'હું {APP_NAME} છું. "{APP_TAGLINE}" '
        f"મને {APP_CREATOR} એ બનાવ્યો છે જેથી હું ભારતીય કાયદા (BNSS, BNS, Consumer Protection Act અને RTI) "
        "અને કાનૂની દસ્તાવેજો સરળ ગુજરાતી, હિન્દી અને અંગ્રેજીમાં સમજાવી શકું."
    ),
}


def _detect_identity_lang(question: str, requested: str) -> str:
    if requested in IDENTITY_REPLIES:
        return requested
    if re.search(r"[\u0a80-\u0aff]", question):
        return "gu"
    if re.search(r"[\u0900-\u097f]", question):
        return "hi"
    return "en"


STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Know Your Rights")
ask_limiter = RateLimiter(max_requests=15, window_seconds=60)
upload_limiter = RateLimiter(max_requests=5, window_seconds=60)


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit():
        size = int(content_length)
        if request.url.path == "/ask" and size > MAX_ASK_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "Request body too large."})
        if request.url.path == "/upload" and size > MAX_UPLOAD_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "File exceeds the 5 MB limit."})

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@lru_cache(maxsize=1)
def get_index() -> LawSearchIndex:
    return LawSearchIndex()


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=2, max_length=2000)
    language: Literal["auto", "en", "hi", "gu"] = "auto"


class Citation(BaseModel):
    id: str
    act_name: str
    short_name: str
    section: str
    title: str
    page_start: int
    page_end: int
    part: str = ""
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    search_query: str
    model: str
    language: str
    note: str = LEGAL_NOTE


class UploadResponse(BaseModel):
    answer: str
    doc_type: str
    page_count: int
    citations: list[Citation]
    model: str
    language: str
    note: str = LEGAL_NOTE


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    ask_limiter.check(get_client_ip(request))
    question = payload.question.strip()
    if len(question) < 2:
        raise HTTPException(status_code=400, detail="Please enter a legal question.")

    if IDENTITY_RE.match(question):
        lang = _detect_identity_lang(question, payload.language)
        return AskResponse(
            answer=IDENTITY_REPLIES[lang],
            citations=[],
            search_query="",
            model="identity",
            language=payload.language,
        )

    try:
        acts, sections = _extract_explicit_refs(question)
        if acts and sections:
            search_query = question
        else:
            try:
                search_query, _ = rewrite_query_for_search(question)
            except MissingAPIKeyError:
                raise
            except Exception:  # noqa: BLE001
                search_query = question

        passages = get_index().search(query=search_query, top_k=5, raw_query=question)
        answer, model_used = generate_legal_answer(
            question=question,
            language=payload.language,
            passages=passages,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GemmaBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Unable to generate an answer right now.") from exc

    citations = [
        Citation(
            id=p["id"],
            act_name=p["act_name"],
            short_name=p["short_name"],
            section=p["section"],
            title=p["title"],
            page_start=p["page_start"],
            page_end=p["page_end"],
            part=p["part"],
            score=p["score"],
        )
        for p in passages
    ]
    return AskResponse(
        answer=answer,
        citations=citations,
        search_query=search_query,
        model=model_used,
        language=payload.language,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(
    request: Request,
    file: UploadFile = File(...),
    question: str = Form(default=""),
    language: Literal["auto", "en", "hi", "gu"] = Form(default="auto"),
) -> UploadResponse:
    upload_limiter.check(get_client_ip(request))
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Question is too long (max 1000 characters).")

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 5 MB limit.")

    try:
        prepared = prepare_upload(raw)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    # Pull matching statutory sections when the question or extracted text mentions an Act/section.
    lookup_text = f"{question} {prepared.text[:1500]}".strip()
    passages: list[dict] = []
    if lookup_text:
        acts, sections = _extract_explicit_refs(lookup_text)
        if acts or sections:
            passages = get_index().search(query=lookup_text, top_k=3)

    try:
        answer, model_used = explain_document(
            doc_text=prepared.text,
            images=prepared.images,
            question=question,
            language=language,
            passages=passages,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GemmaBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Unable to analyze document right now.") from exc

    citations = [
        Citation(
            id=p["id"],
            act_name=p["act_name"],
            short_name=p["short_name"],
            section=p["section"],
            title=p["title"],
            page_start=p["page_start"],
            page_end=p["page_end"],
            part=p["part"],
            score=p["score"],
        )
        for p in passages
    ]
    return UploadResponse(
        answer=answer,
        doc_type=prepared.doc_type,
        page_count=prepared.page_count,
        citations=citations,
        model=model_used,
        language=language,
    )
