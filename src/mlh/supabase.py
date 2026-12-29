"""Lightweight Supabase Auth + PostgREST client using only SUPABASE_URL and SUPABASE_ANON_KEY.

Never uses or requires the service_role key: every database call runs with the
verified user's Bearer access token so Postgres Row Level Security enforces ownership.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"

MAX_CHATS_PER_USER = 10
MAX_QUESTIONS_PER_CHAT = 20
HISTORY_LIMIT = 6
CHAT_LIMIT_MSG = "Delete a chat to start a new one"
QUESTION_LIMIT_MSG = "You reached the 20-question limit for this chat. Please start a new chat."
REQUEST_TIMEOUT_SECONDS = 15


class SupabaseError(RuntimeError):
    """Error raised for Supabase Auth / PostgREST failures."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


class SupabaseConfigError(SupabaseError):
    """Raised when SUPABASE_URL or SUPABASE_ANON_KEY is not configured."""

    def __init__(self) -> None:
        super().__init__(
            "Accounts are not configured on this server (missing SUPABASE_URL or SUPABASE_ANON_KEY).",
            status_code=503,
        )


def _config() -> tuple[str, str]:
    load_dotenv(dotenv_path=ENV_PATH)
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    anon_key = os.getenv("SUPABASE_ANON_KEY", "").strip()
    if not url or not anon_key:
        raise SupabaseConfigError()
    return url, anon_key


def is_configured() -> bool:
    load_dotenv(dotenv_path=ENV_PATH)
    return bool(os.getenv("SUPABASE_URL", "").strip() and os.getenv("SUPABASE_ANON_KEY", "").strip())


def _extract_error_message(raw_body: str, fallback: str) -> str:
    try:
        data = json.loads(raw_body)
    except Exception:  # noqa: BLE001
        return fallback
    if isinstance(data, dict):
        for key in ("msg", "error_description", "message", "error", "detail"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return fallback


def _request(
    method: str,
    path: str,
    *,
    token: str | None = None,
    json_body: Any = None,
    prefer: str | None = None,
    expect_count: bool = False,
) -> tuple[Any, dict[str, str]]:
    url, anon_key = _config()
    headers = {
        "apikey": anon_key,
        "Accept": "application/json",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if prefer:
        headers["Prefer"] = prefer
    elif expect_count:
        headers["Prefer"] = "count=exact"

    data_bytes: bytes | None = None
    if json_body is not None:
        headers["Content-Type"] = "application/json"
        data_bytes = json.dumps(json_body).encode("utf-8")

    req = urllib.request.Request(
        url=f"{url}{path}",
        data=data_bytes,
        headers=headers,
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
            raw = resp.read().decode("utf-8")
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            payload = json.loads(raw) if raw.strip() else None
            return payload, resp_headers
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        msg = _extract_error_message(raw, f"Supabase request failed (HTTP {exc.code}).")
        # Map known Postgres trigger messages cleanly to 409 Conflict.
        if CHAT_LIMIT_MSG.lower() in msg.lower():
            raise SupabaseError(CHAT_LIMIT_MSG, status_code=409) from exc
        if "20-question limit" in msg.lower():
            raise SupabaseError(QUESTION_LIMIT_MSG, status_code=409) from exc
        raise SupabaseError(msg, status_code=exc.code) from exc
    except urllib.error.URLError as exc:
        raise SupabaseError("Unable to reach Supabase right now. Please try again.", status_code=503) from exc


def _parse_total_count(headers: dict[str, str], fallback: int = 0) -> int:
    content_range = headers.get("content-range", "")
    if "/" in content_range:
        total = content_range.split("/")[-1].strip()
        if total.isdigit():
            return int(total)
    return fallback


def make_chat_title(first_question: str) -> str:
    cleaned = " ".join(first_question.strip().split())
    if not cleaned:
        return "New chat"
    if len(cleaned) <= 60:
        return cleaned
    return cleaned[:57].rstrip() + "..."


# ── Auth helpers ──────────────────────────────────────────────────────────────

def sign_up(email: str, password: str) -> dict[str, Any]:
    data, _ = _request("POST", "/auth/v1/signup", json_body={"email": email, "password": password})
    return data if isinstance(data, dict) else {}


def sign_in(email: str, password: str) -> dict[str, Any]:
    data, _ = _request(
        "POST",
        "/auth/v1/token?grant_type=password",
        json_body={"email": email, "password": password},
    )
    return data if isinstance(data, dict) else {}


def refresh_session(refresh_token: str) -> dict[str, Any]:
    data, _ = _request(
        "POST",
        "/auth/v1/token?grant_type=refresh_token",
        json_body={"refresh_token": refresh_token},
    )
    return data if isinstance(data, dict) else {}


def sign_out(access_token: str) -> None:
    try:
        _request("POST", "/auth/v1/logout", token=access_token)
    except SupabaseError:
        # Token may already be expired/revoked; treat sign-out as best-effort.
        pass


def verify_user(access_token: str) -> dict[str, Any]:
    if not access_token:
        raise SupabaseError("Authentication required.", status_code=401)
    data, _ = _request("GET", "/auth/v1/user", token=access_token)
    if not isinstance(data, dict) or not data.get("id"):
        raise SupabaseError("Invalid or expired session. Please sign in again.", status_code=401)
    return data


# ── Database helpers (always scoped by user's Bearer token + RLS) ─────────────

def list_chats(access_token: str) -> list[dict[str, Any]]:
    data, _ = _request(
        "GET",
        "/rest/v1/chats?select=id,user_id,title,created_at,updated_at&order=updated_at.desc",
        token=access_token,
    )
    return data if isinstance(data, list) else []


def count_chats(access_token: str) -> int:
    data, headers = _request(
        "GET",
        "/rest/v1/chats?select=id",
        token=access_token,
        expect_count=True,
    )
    fallback = len(data) if isinstance(data, list) else 0
    return _parse_total_count(headers, fallback=fallback)


def create_chat(access_token: str, user_id: str, title: str) -> dict[str, Any]:
    if count_chats(access_token) >= MAX_CHATS_PER_USER:
        raise SupabaseError(CHAT_LIMIT_MSG, status_code=409)
    data, _ = _request(
        "POST",
        "/rest/v1/chats",
        token=access_token,
        json_body={"user_id": user_id, "title": make_chat_title(title)},
        prefer="return=representation",
    )
    if isinstance(data, list) and data:
        return data[0]
    raise SupabaseError("Could not create chat.", status_code=502)


def get_chat(access_token: str, chat_id: str) -> dict[str, Any]:
    cid = urllib.parse.quote(chat_id, safe="")
    data, _ = _request(
        "GET",
        f"/rest/v1/chats?id=eq.{cid}&select=id,user_id,title,created_at,updated_at",
        token=access_token,
    )
    if isinstance(data, list) and data:
        return data[0]
    raise SupabaseError("Chat not found.", status_code=404)


def delete_chat(access_token: str, chat_id: str) -> None:
    cid = urllib.parse.quote(chat_id, safe="")
    # Ensure chat exists and belongs to the user under RLS first.
    get_chat(access_token, chat_id)
    _request("DELETE", f"/rest/v1/chats?id=eq.{cid}", token=access_token)


def list_messages(access_token: str, chat_id: str) -> list[dict[str, Any]]:
    # Confirm ownership via RLS before listing.
    get_chat(access_token, chat_id)
    cid = urllib.parse.quote(chat_id, safe="")
    data, _ = _request(
        "GET",
        f"/rest/v1/messages?chat_id=eq.{cid}&select=id,chat_id,role,content,citations,created_at&order=created_at.asc",
        token=access_token,
    )
    return data if isinstance(data, list) else []


def count_user_questions(access_token: str, chat_id: str) -> int:
    cid = urllib.parse.quote(chat_id, safe="")
    data, headers = _request(
        "GET",
        f"/rest/v1/messages?chat_id=eq.{cid}&role=eq.user&select=id",
        token=access_token,
        expect_count=True,
    )
    fallback = len(data) if isinstance(data, list) else 0
    return _parse_total_count(headers, fallback=fallback)


def add_message(
    access_token: str,
    chat_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if role == "user" and count_user_questions(access_token, chat_id) >= MAX_QUESTIONS_PER_CHAT:
        raise SupabaseError(QUESTION_LIMIT_MSG, status_code=409)
    data, _ = _request(
        "POST",
        "/rest/v1/messages",
        token=access_token,
        json_body={
            "chat_id": chat_id,
            "role": role,
            "content": content,
            "citations": citations or [],
        },
        prefer="return=representation",
    )
    if isinstance(data, list) and data:
        return data[0]
    raise SupabaseError("Could not save message.", status_code=502)


def get_recent_history(access_token: str, chat_id: str, limit: int = HISTORY_LIMIT) -> list[dict[str, str]]:
    msgs = list_messages(access_token, chat_id)
    tail = msgs[-limit:] if limit > 0 else []
    return [{"role": m["role"], "content": m["content"]} for m in tail if m.get("role") in ("user", "assistant")]
