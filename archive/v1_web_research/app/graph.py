"""LangGraph 상태 그래프: planner → researcher → writer → critic ⇄ writer."""
from __future__ import annotations

import json

from langgraph.graph import END, START, StateGraph

from .config import VERSIONS
from .nodes import critic, planner, researcher, writer
from .state import ResearchState
from .tracing import Tracer


def route_after_critic(state: ResearchState) -> str:
    version = VERSIONS[state.get("version", "v2")]
    if not version.critic_loop:
        return "end"
    if state["critique"]["passed"]:
        return "end"
    if state.get("revisions", 0) >= version.max_revisions:
        return "end"
    return "revise"


def build_graph():
    g = StateGraph(ResearchState)
    g.add_node("planner", planner)
    g.add_node("researcher", researcher)
    g.add_node("writer", writer)
    g.add_node("critic", critic)
    g.add_edge(START, "planner")
    g.add_edge("planner", "researcher")
    g.add_edge("researcher", "writer")
    g.add_edge("writer", "critic")
    g.add_conditional_edges("critic", route_after_critic, {"revise": "writer", "end": END})
    return g.compile()


def run(question: str, version: str = "v2", run_id: str | None = None, meta: dict | None = None):
    """그래프를 한 번 실행하고 (최종 상태, 트레이서)를 돌려준다."""
    if version not in VERSIONS:
        raise ValueError(f"알 수 없는 버전: {version}")
    graph = build_graph()
    with Tracer(run_id=run_id, meta={"question": question, "version": version, **(meta or {})}) as tracer:
        state = graph.invoke({"question": question, "version": version, "revisions": 0,
                              "first_pass": None, "usage": [], "critiques": []},
                             {"recursion_limit": 20})
    # 대시보드에서 다시 볼 수 있게 최종 상태를 트레이스 옆에 저장한다
    tracer.path.with_suffix(".state.json").write_text(
        json.dumps(state, ensure_ascii=False, default=str), encoding="utf-8")
    return state, tracer
