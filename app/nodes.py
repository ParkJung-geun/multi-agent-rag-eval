"""그래프 노드. 각 노드는 상태 일부를 반환하고, 모든 LLM·도구 호출은 트레이스에 남는다."""
from __future__ import annotations

import contextvars
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Literal

from pydantic import BaseModel, Field

from . import prompts
from .access import ADMIN
from .config import (ADJUDICATOR, DOC_AGENT, DOC_TOP_K, MAX_DOC_TOOL_ROUNDS, MAX_EVIDENCE_DOCS,
                     MAX_WEB_SEARCHES, ROUTER, VERIFIER_CLAUDE, VERIFIER_LOCAL, VERSIONS, WEB_AGENT,
                     PipelineVersion)
from .llm import call_parsed, call_structured, call_text, call_tools
from .rag.store import get_store
from .state import Evidence, ResearchState
from .tracing import trace_node


def version(state: ResearchState) -> PipelineVersion:
    return VERSIONS[state.get("version", "base")]


# ---------------- 스키마 (구조화 출력) ----------------

class Route(BaseModel):
    route: Literal["docs", "web", "both", "none"]
    reason: str
    doc_query: str = ""
    web_query: str = ""


class ClaimOut(BaseModel):
    text: str
    evidence_ids: list[str] = Field(default_factory=list)


class Answer(BaseModel):
    answer: str
    claims: list[ClaimOut] = Field(default_factory=list)
    abstained: bool = False


class Verdict(BaseModel):
    claim_index: int
    supported: bool
    reason: str = ""


class Verdicts(BaseModel):
    verdicts: list[Verdict] = Field(default_factory=list)


# ---------------- Router ----------------

@trace_node("router")
def router(state: ResearchState) -> dict:
    catalog = "\n".join(f"- {d}" for d in get_store().catalog(state.get("grade", ADMIN)))
    r, usage = call_parsed("router", ROUTER, prompts.ROUTER.format(catalog=catalog),
                           f"질문: {state['question']}", Route)
    return {"route": r.route, "route_reason": r.reason,
            "doc_query": r.doc_query or state["question"], "web_query": r.web_query or state["question"],
            "revisions": 0, "usage": usage}


def route_after_router(state: ResearchState) -> list[str]:
    return {"docs": ["doc_retriever"], "web": ["web_researcher"],
            "both": ["doc_retriever", "web_researcher"]}.get(state["route"], ["answerer"])


# ---------------- DocRetriever (Tool Calling + 벡터DB) ----------------

SEARCH_DOCS_TOOL = {
    "name": "search_docs",
    "description": "내부 교통 문서 벡터DB에서 질문과 비슷한 청크를 찾는다. 결과마다 청크 번호 [D번호], 문서명, 유사도, 본문을 돌려준다.",
    "input_schema": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "한국어 검색어"},
            "k": {"type": "integer", "description": f"돌려받을 청크 수 (1~8, 기본 {DOC_TOP_K})"},
        },
        "required": ["query"],
    },
}


@trace_node("doc_retriever")
def doc_retriever(state: ResearchState) -> dict:
    store = get_store()
    found: dict[int, tuple] = {}

    def handler(name: str, args: dict) -> str:
        if name != "search_docs":
            raise ValueError(f"알 수 없는 도구: {name}")
        k = max(1, min(int(args.get("k") or DOC_TOP_K), 8))
        hits = store.search(str(args["query"]), k, max_level=state.get("grade", ADMIN))
        for c, s in hits:
            if c.id not in found or found[c.id][1] < s:
                found[c.id] = (c, s)
        return "\n\n".join(f"[D{c.id}] (문서: {c.doc}, 유사도 {s:.3f})\n{c.text}" for c, s in hits)

    user = f"질문: {state['question']}\n첫 검색어: {state.get('doc_query') or state['question']}"
    _, usage, calls = call_tools("doc_retriever", DOC_AGENT, prompts.DOC_AGENT.format(rounds=MAX_DOC_TOOL_ROUNDS),
                                 user, [SEARCH_DOCS_TOOL], handler, max_rounds=MAX_DOC_TOOL_ROUNDS)
    best = sorted(found.values(), key=lambda x: -x[1])[:MAX_EVIDENCE_DOCS]
    evidence: list[Evidence] = [
        {"id": f"D{c.id}", "kind": "doc", "source": c.doc, "title": c.doc, "text": c.text} for c, _ in best
    ]
    return {"evidence": evidence, "usage": usage,
            "tool_calls": [{"tool": n, "input": i} for n, i in calls]}


# ---------------- WebResearcher (서버 웹 검색, 인용 원문 보존) ----------------

def web_evidence(blocks) -> list[Evidence]:
    """text 블록의 citation(웹 페이지에서 인용된 원문)을 근거 단위로 만든다. 같은 (URL, 원문)은 하나로 합친다."""
    out: list[Evidence] = []
    seen: dict[tuple[str, str], str] = {}
    for b in blocks:
        if getattr(b, "type", None) != "text":
            continue
        for c in getattr(b, "citations", None) or []:
            url = getattr(c, "url", None)
            cited = (getattr(c, "cited_text", "") or "").strip()
            if not url or not cited:
                continue
            key = (url, cited)
            if key in seen:
                continue
            eid = f"W{len(out) + 1}"
            seen[key] = eid
            out.append({"id": eid, "kind": "web", "source": url,
                        "title": getattr(c, "title", "") or url, "text": cited})
    return out


@trace_node("web_researcher")
def web_researcher(state: ResearchState) -> dict:
    tools = [{"type": "web_search_20250305", "name": "web_search", "max_uses": MAX_WEB_SEARCHES}]
    user = f"질문: {state['question']}\n검색어 후보: {state.get('web_query') or state['question']}"
    _, usage, blocks = call_text("web_researcher", WEB_AGENT, prompts.WEB_AGENT,
                                 [{"role": "user", "content": user}], tools=tools)
    return {"evidence": web_evidence(blocks), "usage": usage}


# ---------------- Answerer ----------------

def format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "(근거 없음)"
    parts = []
    for e in evidence:
        head = f"[{e['id']}] 문서: {e['source']}" if e["kind"] == "doc" else f"[{e['id']}] 웹: {e['title']} ({e['source']})"
        parts.append(f"{head}\n{e['text']}")
    return "\n\n".join(parts)


def claims_from_text(answer: str) -> list[dict]:
    """주장 목록이 비었을 때 답변 문장마다 하나씩 주장을 만든다. 근거 번호가 없는 문장은 근거 없음으로 걸린다."""
    sentences = [x.strip() for x in re.split(r"(?<=[.!?。])\s+|\n+", answer) if x.strip()]
    return [{"text": x, "evidence_ids": re.findall(r"\[([DW]\d+)\]", x)} for x in sentences[:8]]


@trace_node("answerer")
def answerer(state: ResearchState) -> dict:
    v = version(state)
    if state.get("answer_model"):
        v = replace(v, answer_model=state["answer_model"])
    system = prompts.ANSWER_V2 if v.answer_prompt == "v2" else prompts.ANSWER_V1
    user = f"## 질문\n{state['question']}\n\n## 근거\n{format_evidence(state.get('evidence', []))}"
    revisions = state.get("revisions", 0)
    if state.get("feedback"):
        user += f"\n\n## 이전 답변\n{state.get('answer', '')}" + prompts.ANSWER_REVISE.format(feedback=state["feedback"])
        revisions += 1
    a, usage = call_structured("answerer", v.answerer(), system, user, Answer)
    # 작은 모델은 답변 본문 뒤에 주장 목록을 글로 덧붙이곤 한다. 잘라 내고, 목록이 비었으면 문장에서 뽑는다.
    answer = re.split(r"\n?\s*claims\s*:", a.answer, maxsplit=1)[0].strip()
    claims = [c.model_dump() for c in a.claims]
    if not claims and not a.abstained:
        claims = claims_from_text(answer)
    return {"answer": answer, "claims": claims, "abstained": a.abstained,
            "revisions": revisions, "feedback": "", "usage": usage}


# ---------------- Verifiers (Llama ∥ Haiku) + Adjudicator ----------------

def claims_with_evidence(state: ResearchState, indices: list[int] | None = None) -> str:
    by_id = {e["id"]: e for e in state.get("evidence", [])}
    lines = []
    for i, c in enumerate(state.get("claims", [])):
        if indices is not None and i not in indices:
            continue
        ev = "\n".join(f"    [{eid}] {by_id[eid]['text']}" if eid in by_id else f"    [{eid}] (근거 목록에 없는 번호)"
                       for eid in c["evidence_ids"]) or "    (붙은 근거 없음)"
        lines.append(f"주장 {i}: {c['text']}\n  붙은 근거:\n{ev}")
    return "\n\n".join(lines)


def _normalize(verdicts: Verdicts, n: int) -> dict[int, dict]:
    """claim_index 범위 밖·중복을 정리한다. 판정이 빠진 주장은 None으로 둔다."""
    out: dict[int, dict] = {}
    for v in verdicts.verdicts:
        if 0 <= v.claim_index < n and v.claim_index not in out:
            out[v.claim_index] = {"supported": v.supported, "reason": v.reason}
    return {i: out.get(i) for i in range(n)}


def _run_verifier(name: str, cfg, user: str, n: int):
    try:
        v, usage = call_structured(name, cfg, prompts.VERIFIER, user, Verdicts)
        return _normalize(v, n), usage, None
    except Exception as e:  # noqa: BLE001 - 한 검증자가 실패해도 다른 검증자로 진행한다
        return {i: None for i in range(n)}, [], repr(e)


@trace_node("verifiers")
def verifiers(state: ResearchState) -> dict:
    claims = state.get("claims", [])
    n = len(claims)
    if n == 0:
        return {"verdicts": [{"round": state.get("revisions", 0), "llama": {}, "haiku": {}, "final": {},
                              "disputed": [], "errors": {}}], "unsupported": []}
    user = f"## 질문\n{state['question']}\n\n## 판정할 주장\n{claims_with_evidence(state)}"
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {name: pool.submit(contextvars.copy_context().run, _run_verifier, name, cfg, user, n)
                for name, cfg in (("llama", VERIFIER_LOCAL), ("haiku", VERIFIER_CLAUDE))}
        results = {k: f.result() for k, f in jobs.items()}
    usage = results["llama"][1] + results["haiku"][1]
    llama, haiku = results["llama"][0], results["haiku"][0]

    final: dict[int, dict] = {}
    disputed: list[int] = []
    for i in range(n):
        a, b = llama.get(i), haiku.get(i)
        if a is not None and b is not None and a["supported"] == b["supported"]:
            final[i] = {"supported": a["supported"], "by": "agree"}
        else:
            disputed.append(i)

    if disputed:
        user2 = f"## 질문\n{state['question']}\n\n## 판정할 주장\n{claims_with_evidence(state, disputed)}\n\n" \
                "## 두 검증자의 판정\n" + json.dumps(
                    {i: {"llama": llama.get(i), "haiku": haiku.get(i)} for i in disputed}, ensure_ascii=False)
        adj, u2 = call_parsed("adjudicator", ADJUDICATOR, prompts.ADJUDICATOR, user2, Verdicts)
        usage += u2
        decided = _normalize(adj, n)
        for i in disputed:
            d = decided.get(i)
            final[i] = {"supported": bool(d and d["supported"]), "by": "adjudicator",
                        "reason": (d or {}).get("reason", "판정 없음")}

    unsupported = [i for i in range(n) if not final[i]["supported"]]
    record = {"round": state.get("revisions", 0), "llama": llama, "haiku": haiku, "final": final,
              "disputed": disputed, "errors": {k: r[2] for k, r in results.items() if r[2]}}
    feedback = ""
    if unsupported:
        reasons = []
        for i in unsupported:
            why = (haiku.get(i) or llama.get(i) or {}).get("reason", "")
            if final[i].get("by") == "adjudicator":
                why = final[i].get("reason", why)
            reasons.append(f"- 주장 {i}: {claims[i]['text']} → {why}")
        feedback = "\n".join(reasons)
    return {"verdicts": [record], "unsupported": unsupported, "feedback": feedback, "usage": usage}


def route_after_answer(state: ResearchState) -> str:
    return "verifiers" if version(state).verify else "end"


def route_after_verify(state: ResearchState) -> str:
    if state.get("unsupported") and state.get("revisions", 0) < version(state).max_revisions:
        return "revise"
    return "end"
