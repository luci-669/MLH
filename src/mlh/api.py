"""FastAPI application for Know Your Rights."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from mlh.llm import (
    GemmaBusyError,
    MissingAPIKeyError,
    generate_legal_answer,
    rewrite_query_for_search,
)
from mlh.search import LawSearchIndex, _extract_explicit_refs

LEGAL_NOTE = "Legal information, not legal advice. Free legal aid: 15100. Emergency: 112."

app = FastAPI(title="Know Your Rights")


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


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    question = payload.question.strip()
    if len(question) < 2:
        raise HTTPException(status_code=400, detail="Please enter a legal question.")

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
