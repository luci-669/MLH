"""FastAPI application for Know Your Rights."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from mlh import supabase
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


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class AuthCredentials(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=6, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(..., min_length=1, max_length=2048)


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=2, max_length=2000)
    language: Literal["auto", "en", "hi", "gu"] = "auto"
    chat_id: str | None = Field(default=None, max_length=64)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=6)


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
    chat_id: str | None = None
    chat_title: str | None = None
    chat_count: int | None = None
    question_count: int | None = None


class UploadResponse(BaseModel):
    answer: str
    doc_type: str
    page_count: int
    citations: list[Citation]
    model: str
    language: str
    note: str = LEGAL_NOTE
    chat_id: str | None = None
    chat_title: str | None = None
    chat_count: int | None = None
    question_count: int | None = None


def _bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "").strip()
    if not auth:
        return None
    parts = auth.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise HTTPException(status_code=401, detail="Invalid authorization header.")
    return parts[1].strip()


def _require_user(request: Request) -> tuple[str, dict]:
    token = _bearer_token(request)
    if not token:
        raise HTTPException(status_code=401, detail="Please sign in to access saved chats.")
    try:
        user = supabase.verify_user(token)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return token, user


def _optional_user(request: Request) -> tuple[str, dict] | None:
    token = _bearer_token(request)
    if not token:
        return None
    try:
        user = supabase.verify_user(token)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return token, user


def _build_citations(passages: list[dict]) -> list[Citation]:
    return [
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


def _prepare_saved_chat_turn(
    token: str,
    chat_id: str | None,
) -> tuple[dict | None, list[dict[str, str]], int, int]:
    """Validate ownership/limits BEFORE calling Gemma without creating an empty chat row yet."""
    try:
        if chat_id:
            chat = supabase.get_chat(token, chat_id)
            q_count = supabase.count_user_questions(token, chat["id"])
            if q_count >= supabase.MAX_QUESTIONS_PER_CHAT:
                raise HTTPException(status_code=409, detail=supabase.QUESTION_LIMIT_MSG)
            history = supabase.get_recent_history(token, chat["id"], limit=supabase.HISTORY_LIMIT)
            chat_count = supabase.count_chats(token)
            return chat, history, chat_count, q_count
        chat_count = supabase.count_chats(token)
        if chat_count >= supabase.MAX_CHATS_PER_USER:
            raise HTTPException(status_code=409, detail=supabase.CHAT_LIMIT_MSG)
        return None, [], chat_count, 0
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


def _persist_chat_turn(
    token: str,
    user_id: str,
    saved_chat: dict | None,
    first_question: str,
    chat_count: int,
    user_text: str,
    answer: str,
    citations: list[Citation],
) -> tuple[str, str, int, int]:
    """Create the chat (if new) only after an answer succeeds, then persist both messages."""
    try:
        if saved_chat is None:
            saved_chat = supabase.create_chat(token, user_id, first_question)
            chat_count += 1
        chat_id = saved_chat["id"]
        supabase.add_message(token, chat_id, "user", user_text)
        supabase.add_message(
            token,
            chat_id,
            "assistant",
            answer,
            citations=[c.model_dump() for c in citations],
        )
        q_count = supabase.count_user_questions(token, chat_id)
        return chat_id, saved_chat["title"], chat_count, q_count
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "auth_enabled": supabase.is_configured()}


# ── Auth routes (proxied to Supabase Auth using only anon key) ────────────────

@app.post("/auth/signup")
def auth_signup(payload: AuthCredentials) -> dict:
    try:
        data = supabase.sign_up(payload.email, payload.password)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token"),
        "user": data.get("user"),
        "needs_email_confirmation": not bool(data.get("access_token")),
    }


@app.post("/auth/signin")
def auth_signin(payload: AuthCredentials) -> dict:
    try:
        data = supabase.sign_in(payload.email, payload.password)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token"),
        "user": data.get("user"),
    }


@app.post("/auth/refresh")
def auth_refresh(payload: RefreshRequest) -> dict:
    try:
        data = supabase.refresh_session(payload.refresh_token)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "access_token": data.get("access_token"),
        "refresh_token": data.get("refresh_token"),
        "user": data.get("user"),
    }


@app.post("/auth/signout")
def auth_signout(request: Request) -> dict[str, str]:
    token = _bearer_token(request)
    if token:
        supabase.sign_out(token)
    return {"status": "ok"}


@app.get("/auth/me")
def auth_me(request: Request) -> dict:
    token, user = _require_user(request)
    try:
        chat_count = supabase.count_chats(token)
    except supabase.SupabaseError:
        chat_count = 0
    return {
        "user": {"id": user.get("id"), "email": user.get("email")},
        "chat_count": chat_count,
        "max_chats": supabase.MAX_CHATS_PER_USER,
        "max_questions": supabase.MAX_QUESTIONS_PER_CHAT,
    }


# ── Saved chats routes ────────────────────────────────────────────────────────

@app.get("/chats")
def list_user_chats(request: Request) -> dict:
    token, _ = _require_user(request)
    try:
        chats = supabase.list_chats(token)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "chats": chats,
        "chat_count": len(chats),
        "max_chats": supabase.MAX_CHATS_PER_USER,
        "max_questions": supabase.MAX_QUESTIONS_PER_CHAT,
    }


@app.get("/chats/{chat_id}")
def get_user_chat(chat_id: str, request: Request) -> dict:
    token, _ = _require_user(request)
    try:
        chat = supabase.get_chat(token, chat_id)
        messages = supabase.list_messages(token, chat_id)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    q_count = sum(1 for m in messages if m.get("role") == "user")
    return {
        "chat": chat,
        "messages": messages,
        "question_count": q_count,
        "max_questions": supabase.MAX_QUESTIONS_PER_CHAT,
    }


@app.delete("/chats/{chat_id}")
def delete_user_chat(chat_id: str, request: Request) -> dict:
    token, _ = _require_user(request)
    try:
        supabase.delete_chat(token, chat_id)
        chat_count = supabase.count_chats(token)
    except supabase.SupabaseError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    return {
        "status": "deleted",
        "chat_count": chat_count,
        "max_chats": supabase.MAX_CHATS_PER_USER,
    }


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    ask_limiter.check(get_client_ip(request))
    question = payload.question.strip()
    if len(question) < 2:
        raise HTTPException(status_code=400, detail="Please enter a legal question.")

    auth_ctx = _optional_user(request)
    saved_chat: dict | None = None
    chat_count: int | None = None
    q_count: int | None = None
    history: list[dict[str, str]] = [m.model_dump() for m in payload.history[-supabase.HISTORY_LIMIT :]]

    if auth_ctx:
        token, user = auth_ctx
        saved_chat, history, chat_count, q_count = _prepare_saved_chat_turn(
            token=token,
            chat_id=payload.chat_id,
        )

    if IDENTITY_RE.match(question):
        lang = _detect_identity_lang(question, payload.language)
        answer = IDENTITY_REPLIES[lang]
        citations: list[Citation] = []
        resp_chat_id = saved_chat["id"] if saved_chat else None
        resp_chat_title = saved_chat["title"] if saved_chat else None
        if auth_ctx:
            resp_chat_id, resp_chat_title, chat_count, q_count = _persist_chat_turn(
                auth_ctx[0], auth_ctx[1]["id"], saved_chat, question, chat_count or 0, question, answer, citations
            )
        return AskResponse(
            answer=answer,
            citations=citations,
            search_query="",
            model="identity",
            language=payload.language,
            chat_id=resp_chat_id,
            chat_title=resp_chat_title,
            chat_count=chat_count,
            question_count=q_count,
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
            history=history,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GemmaBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Unable to generate an answer right now.") from exc

    citations = _build_citations(passages)
    resp_chat_id = saved_chat["id"] if saved_chat else None
    resp_chat_title = saved_chat["title"] if saved_chat else None
    if auth_ctx:
        resp_chat_id, resp_chat_title, chat_count, q_count = _persist_chat_turn(
            auth_ctx[0], auth_ctx[1]["id"], saved_chat, question, chat_count or 0, question, answer, citations
        )

    return AskResponse(
        answer=answer,
        citations=citations,
        search_query=search_query,
        model=model_used,
        language=payload.language,
        chat_id=resp_chat_id,
        chat_title=resp_chat_title,
        chat_count=chat_count,
        question_count=q_count,
    )


@app.post("/upload", response_model=UploadResponse)
async def upload(
    request: Request,
    file: UploadFile = File(...),
    question: str = Form(default=""),
    language: Literal["auto", "en", "hi", "gu"] = Form(default="auto"),
    chat_id: str | None = Form(default=None),
    history: str = Form(default="[]"),
) -> UploadResponse:
    upload_limiter.check(get_client_ip(request))
    if len(question) > 1000:
        raise HTTPException(status_code=400, detail="Question is too long (max 1000 characters).")

    auth_ctx = _optional_user(request)
    saved_chat: dict | None = None
    chat_count: int | None = None
    q_count: int | None = None
    parsed_history: list[dict[str, str]] = []
    if history.strip():
        try:
            raw_hist = json.loads(history)
            if isinstance(raw_hist, list):
                parsed_history = [
                    {"role": item["role"], "content": str(item["content"])[:4000]}
                    for item in raw_hist[-supabase.HISTORY_LIMIT :]
                    if isinstance(item, dict) and item.get("role") in ("user", "assistant") and item.get("content")
                ]
        except Exception:  # noqa: BLE001
            parsed_history = []

    raw = await file.read(MAX_UPLOAD_BYTES + 1)
    filename = file.filename or "document"
    await file.close()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds the 5 MB limit.")

    try:
        prepared = prepare_upload(raw)
    except UploadValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    user_label = question.strip() or f"Explain attached document: {filename}"
    if auth_ctx:
        token, user = auth_ctx
        saved_chat, parsed_history, chat_count, q_count = _prepare_saved_chat_turn(
            token=token,
            chat_id=chat_id or None,
        )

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
            history=parsed_history,
        )
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GemmaBusyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail="Unable to analyze document right now.") from exc

    citations = _build_citations(passages)
    resp_chat_id = saved_chat["id"] if saved_chat else None
    resp_chat_title = saved_chat["title"] if saved_chat else None
    if auth_ctx:
        # Never store uploaded file bytes — only the text prompt and answer.
        stored_q = f"[Document: {filename}] {question.strip() or 'Explain this document.'}"
        resp_chat_id, resp_chat_title, chat_count, q_count = _persist_chat_turn(
            auth_ctx[0], auth_ctx[1]["id"], saved_chat, user_label, chat_count or 0, stored_q, answer, citations
        )

    return UploadResponse(
        answer=answer,
        doc_type=prepared.doc_type,
        page_count=prepared.page_count,
        citations=citations,
        model=model_used,
        language=language,
        chat_id=resp_chat_id,
        chat_title=resp_chat_title,
        chat_count=chat_count,
        question_count=q_count,
    )
