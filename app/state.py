"""LangGraph 상태 정의."""
from __future__ import annotations

import operator
from typing import Annotated, Optional, TypedDict


class Source(TypedDict):
    id: int
    title: str
    url: str


class Note(TypedDict):
    sub_question: str
    summary: str
    source_ids: list[int]


class ResearchState(TypedDict, total=False):
    question: str
    version: str
    plan: list[str]
    must_cover: list[list[str]]  # v3: 하위 질문별로 꼭 다룰 포인트 (plan과 같은 순서)
    notes: list[Note]
    sources: list[Source]
    draft: str
    critique: dict
    critiques: Annotated[list[dict], operator.add]  # 매 Critic 결과 기록
    revisions: int
    first_pass: Optional[bool]
    usage: Annotated[list[dict], operator.add]  # 모든 LLM 호출 사용량 누적
