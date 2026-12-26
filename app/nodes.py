"""Planner / Researcher / Writer / Critic 노드."""
from __future__ import annotations

import contextvars
import importlib
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, Field

from . import config
from .llm import call_parsed, call_text, text_of
from .state import Note, ResearchState, Source
from .tracing import trace_node


def prompts(state: ResearchState):
    return importlib.import_module(f"app.prompts.{state.get('version', 'v2')}")


# ---------- Planner ----------
class Plan(BaseModel):
    sub_questions: list[str] = Field(description="조사할 하위 질문 3~5개")


@trace_node("planner")
def planner(state: ResearchState) -> dict:
    plan, usage = call_parsed(
        "planner", config.PLANNER, prompts(state).PLANNER,
        f"질문: {state['question']}", Plan,
    )
    return {"plan": plan.sub_questions[:5], "usage": usage}


# ---------- Researcher ----------
def _web_search_tool() -> dict:
    return {"type": "web_search_20260318", "name": "web_search",
            "max_uses": config.MAX_SEARCHES_PER_QUESTION}


def _research_one(system: str, question: str, sub_q: str):
    resp, usage, blocks = call_text(
        "researcher", config.RESEARCHER, system,
        [{"role": "user", "content": f"원래 질문: {question}\n하위 질문: {sub_q}\n\n"
                                     "웹에서 자료를 찾아 요약하세요. 요약은 핵심 사실 위주로 250단어 이내로 쓰세요.\n"
                                     "web_search 도구 입력은 반드시 {\"query\": \"검색어\"} 형태로만 보내세요."}],
        tools=[_web_search_tool()],
    )
    found: list[tuple[str, str]] = []
    for b in blocks:
        btype = getattr(b, "type", None)
        if btype == "web_search_tool_result" and isinstance(getattr(b, "content", None), list):
            for r in b.content:
                url = getattr(r, "url", None)
                if url:
                    found.append((getattr(r, "title", "") or url, url))
        if btype == "text":
            for c in getattr(b, "citations", None) or []:
                url = getattr(c, "url", None)
                if url:
                    found.append((getattr(c, "title", "") or url, url))
    summary = "\n".join(getattr(b, "text", "") for b in blocks if getattr(b, "type", None) == "text").strip()
    return sub_q, summary or text_of(resp), found, usage


@trace_node("researcher")
def researcher(state: ResearchState) -> dict:
    system = prompts(state).RESEARCHER
    plan = state["plan"]
    with ThreadPoolExecutor(max_workers=min(4, len(plan) or 1)) as pool:
        # 스레드에서도 같은 트레이스에 기록되도록 컨텍스트를 복사한다
        futures = [pool.submit(contextvars.copy_context().run, _research_one, system, state["question"], q)
                   for q in plan]
        results = [f.result() for f in futures]

    sources: list[Source] = []
    by_url: dict[str, int] = {}
    notes: list[Note] = []
    usage: list[dict] = []
    for sub_q, summary, found, u in results:
        ids: list[int] = []
        for title, url in found:
            if url not in by_url:
                by_url[url] = len(sources) + 1
                sources.append({"id": by_url[url], "title": title, "url": url})
            if by_url[url] not in ids:
                ids.append(by_url[url])
        notes.append({"sub_question": sub_q, "summary": summary, "source_ids": ids[:8]})
        usage.extend(u)
    return {"notes": notes, "sources": sources, "usage": usage}


def format_notes(state: ResearchState) -> str:
    parts = []
    for i, n in enumerate(state.get("notes", []), 1):
        refs = ", ".join(f"[{s}]" for s in n["source_ids"]) or "(출처 없음)"
        parts.append(f"### 노트 {i}: {n['sub_question']}\n관련 출처: {refs}\n{n['summary']}")
    src = "\n".join(f"[{s['id']}] {s['title']} - {s['url']}" for s in state.get("sources", []))
    return "\n\n".join(parts) + f"\n\n### 출처 목록\n{src}"


# ---------- Writer ----------
@trace_node("writer")
def writer(state: ResearchState) -> dict:
    user = (f"질문: {state['question']}\n\n{format_notes(state)}"
            "\n\n분량: 본문 900단어 이내.")
    if state.get("critique") and not state["critique"].get("passed"):
        user += (f"\n\n### 이전 초안\n{state['draft']}\n\n### 검토 의견\n{state['critique']['feedback']}"
                 "\n\n검토 의견을 반영해 리포트 전체를 다시 쓰세요.")
    resp, usage, _ = call_text("writer", config.WRITER, prompts(state).WRITER,
                               [{"role": "user", "content": user}])
    revisions = state.get("revisions", 0) + (1 if state.get("draft") else 0)
    return {"draft": text_of(resp), "revisions": revisions, "usage": usage}


# ---------- Critic ----------
class Critique(BaseModel):
    coverage: int = Field(ge=1, le=5)
    accuracy: int = Field(ge=1, le=5)
    citation: int = Field(ge=1, le=5)
    structure: int = Field(ge=1, le=5)
    passed: bool
    feedback: str


@trace_node("critic")
def critic(state: ResearchState) -> dict:
    user = (f"질문: {state['question']}\n\n## 조사 노트\n{format_notes(state)}\n\n"
            f"## 검토할 리포트\n{state['draft']}")
    c, usage = call_parsed("critic", config.CRITIC, prompts(state).CRITIC, user, Critique)
    scores = [c.coverage, c.accuracy, c.citation, c.structure]
    passed = c.passed and min(scores) >= config.CRITIC_PASS_SCORE
    critique = {**c.model_dump(), "passed": passed, "avg": sum(scores) / 4,
                "revision": state.get("revisions", 0)}
    out: dict = {"critique": critique, "critiques": [critique], "usage": usage}
    if state.get("first_pass") is None:
        out["first_pass"] = passed
    return out
