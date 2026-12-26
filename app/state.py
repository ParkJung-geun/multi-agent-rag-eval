"""LangGraph 그래프 상태."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class Evidence(TypedDict):
    id: str        # "D12"(문서 청크) / "W3"(웹 인용)
    kind: str      # "doc" | "web"
    source: str    # 문서 파일명 또는 URL
    title: str
    text: str      # 문서 청크 본문 또는 웹 페이지에서 인용된 원문


class Claim(TypedDict):
    text: str
    evidence_ids: list[str]


class ResearchState(TypedDict, total=False):
    question: str
    version: str
    grade: int                     # 사용자 등급: 이 등급 이하 문서만 검색한다
    answer_model: str              # 화면에서 고른 답변 모델 (없으면 버전 설정)
    route: str                     # docs | web | both | none
    route_reason: str
    doc_query: str
    web_query: str
    evidence: Annotated[list[Evidence], operator.add]   # 문서·웹 노드가 병렬로 추가
    tool_calls: Annotated[list[dict], operator.add]
    answer: str
    claims: list[Claim]
    abstained: bool
    verdicts: Annotated[list[dict], operator.add]       # 검증 라운드마다 하나
    unsupported: list[int]          # 최종 판정에서 근거 없는 주장 번호
    feedback: str
    revisions: int
    usage: Annotated[list[dict], operator.add]
