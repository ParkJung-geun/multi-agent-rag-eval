"""LangGraph 상태 그래프.

router ─┬→ doc_retriever ─┐
        ├→ web_researcher ┼→ answerer → verifiers(Llama ∥ Haiku → 불일치 시 Sonnet) ─┬→ END
        └→ (none) ────────┘      ▲                                                 │
                                 └────────────── 근거 없는 주장 (최대 1회 수정) ─────┘
"""
from __future__ import annotations

import json

from langgraph.graph import END, START, StateGraph

from .access import ADMIN
from .config import VERSIONS
from .nodes import (answerer, doc_retriever, route_after_answer, route_after_router, route_after_verify,
                    router, verifiers, web_researcher)
from .state import ResearchState
from .tracing import Tracer


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("router", router)
    g.add_node("doc_retriever", doc_retriever)
    g.add_node("web_researcher", web_researcher)
    g.add_node("answerer", answerer)
    g.add_node("verifiers", verifiers)
    # 여러 답변 모델을 비교할 때는 첫 실행의 근거를 물려받아 분류·검색을 건너뛴다 (같은 근거로 비교).
    g.add_conditional_edges(START, lambda s: "answerer" if s.get("route") else "router", ["router", "answerer"])
    g.add_conditional_edges("router", route_after_router, ["doc_retriever", "web_researcher", "answerer"])
    g.add_edge("doc_retriever", "answerer")
    g.add_edge("web_researcher", "answerer")
    g.add_conditional_edges("answerer", route_after_answer, {"verifiers": "verifiers", "end": END})
    g.add_conditional_edges("verifiers", route_after_verify, {"revise": "answerer", "end": END})
    return g.compile()


def run(question: str, version: str = "base", run_id: str | None = None, meta: dict | None = None,
        grade: int = ADMIN, answer_model: str | None = None, reuse: dict | None = None):
    """그래프를 한 번 실행하고 (최종 상태, 트레이서)를 돌려준다."""
    if version not in VERSIONS:
        raise ValueError(f"알 수 없는 버전: {version}")
    graph = build_graph()
    with Tracer(run_id=run_id, meta={"question": question, "version": version, **(meta or {})}) as tracer:
        start = {"question": question, "version": version, "revisions": 0, "grade": grade,
                 "evidence": [], "verdicts": [], "usage": [], "tool_calls": []}
        if answer_model:
            start["answer_model"] = answer_model
        if reuse:
            start.update({k: reuse[k] for k in ("route", "route_reason", "evidence", "tool_calls")})
        state = graph.invoke(start,
                             {"recursion_limit": 25})
    # 대시보드에서 다시 볼 수 있게 최종 상태를 트레이스 옆에 저장한다
    tracer.path.with_suffix(".state.json").write_text(
        json.dumps(state, ensure_ascii=False, default=str), encoding="utf-8")
    return state, tracer
