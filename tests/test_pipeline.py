"""API·Ollama 없이 그래프·도구 루프·교차 검증·트레이싱을 검증한다 (가짜 클라이언트)."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from app import llm, tracing
from app.config import LLAMA
from app.graph import run
from app.nodes import Answer, ClaimOut, Route, Verdict, Verdicts, web_evidence
from app.rag import store as store_mod
from app.rag.store import Chunk, chunk_records


def usage(i=100, o=50, searches=0):
    return NS(input_tokens=i, output_tokens=o, server_tool_use=NS(web_search_requests=searches))


class FakeStore:
    def __init__(self):
        self.chunks = [Chunk(1, "교통사고_사고유형별_2025.txt", "사고유형 문서\n횡단중 사고 13,777건"),
                       Chunk(2, "휴게소_전기차충전소_2026.txt", "충전소 문서\n[안성휴게소] 충전기 총 10대")]
        self.queries: list[str] = []

    def search(self, query, k=4, max_level=3):
        self.queries.append(query)
        return [(c, 0.9 - 0.1 * i) for i, c in enumerate(self.chunks[:k])]

    def docs(self):
        return sorted({c.doc for c in self.chunks})

    def catalog(self, max_level=3):
        return [f"{d}: 설명" for d in self.docs()]


class FakeMessages:
    """route, Answer 순서, Haiku 검증 결과, 판정자 결과를 조정할 수 있는 가짜 Claude."""

    def __init__(self, route="docs", haiku_supported=(True,), adjudicator_supported=True, answers=None):
        self.route = route
        self.haiku_supported = list(haiku_supported)
        self.adjudicator_supported = adjudicator_supported
        self.answers = list(answers or [])
        self.calls: list[dict] = []

    def create(self, **kw):
        self.calls.append(kw)
        names = [t.get("name") for t in kw.get("tools", [])]
        if "search_docs" in names:
            if kw.get("tool_choice", {}).get("type") == "none" or len(kw["messages"]) > 1:
                return NS(content=[NS(type="text", text="D1 찾음")], stop_reason="end_turn", usage=usage(), model=kw["model"])
            return NS(content=[NS(type="tool_use", id="tu1", name="search_docs", input={"query": "횡단 사고", "k": 2})],
                      stop_reason="tool_use", usage=usage(), model=kw["model"])
        if "web_search" in names:
            cits = [NS(url="https://w.example/a", title="A", cited_text="2026년 전기차 50만 대"),
                    NS(url="https://w.example/a", title="A", cited_text="2026년 전기차 50만 대")]
            return NS(content=[NS(type="text", text="전기차가 늘었다", citations=cits)],
                      stop_reason="end_turn", usage=usage(searches=1), model=kw["model"])
        raise AssertionError(f"예상하지 못한 create 호출: {names}")

    def parse(self, **kw):
        self.calls.append(kw)
        fmt = kw["output_format"]
        if fmt is Route:
            out = Route(route=self.route, reason="테스트", doc_query="횡단 사고", web_query="전기차")
        elif fmt is Answer:
            out = self.answers.pop(0) if self.answers else Answer(
                answer="횡단중 사고는 13,777건입니다 [D1].",
                claims=[ClaimOut(text="횡단중 사고는 13,777건", evidence_ids=["D1"])])
        elif fmt is Verdicts:
            if "엇갈린" in kw["system"]:
                out = Verdicts(verdicts=[Verdict(claim_index=0, supported=self.adjudicator_supported, reason="판정")])
            else:
                ok = self.haiku_supported.pop(0) if self.haiku_supported else True
                out = Verdicts(verdicts=[Verdict(claim_index=0, supported=ok, reason="haiku")])
        else:
            raise AssertionError(fmt)
        return NS(parsed_output=out, stop_reason="end_turn", usage=usage(), model=kw["model"], content=[])


class FakeOllama:
    def __init__(self, supported=(True,)):
        self.supported = list(supported)
        self.calls: list[dict] = []

    def __call__(self, url, json=None, timeout=None):  # noqa: A002 - httpx.post 시그니처
        self.calls.append(json)
        props = json["format"].get("properties", {})
        if "verdicts" in props:
            ok = self.supported.pop(0) if self.supported else True
            content = Verdicts(verdicts=[Verdict(claim_index=0, supported=ok, reason="llama")]).model_dump_json()
        else:
            content = Answer(answer="라마 답변 [D1]", claims=[ClaimOut(text="라마 주장", evidence_ids=["D1"])]).model_dump_json()
        data = {"message": {"content": content}, "prompt_eval_count": 300, "eval_count": 40, "done_reason": "stop"}
        return NS(raise_for_status=lambda: None, json=lambda: data)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "TRACE_DIR", tmp_path)
    store_mod.set_store(FakeStore())
    yield
    store_mod.set_store(None)
    llm.set_client(None)


def setup(monkeypatch, msgs: FakeMessages, ollama: FakeOllama | None = None):
    llm.set_client(NS(beta=NS(messages=msgs)))
    ollama = ollama or FakeOllama()
    import httpx
    monkeypatch.setattr(httpx, "post", ollama)
    return msgs, ollama


def test_docs_route_uses_tool_loop_and_agreeing_verifiers(monkeypatch):
    msgs, ollama = setup(monkeypatch, FakeMessages(route="docs"))
    state, tracer = run("횡단 사고는 몇 건?", "base")
    assert state["route"] == "docs"
    assert [e["id"] for e in state["evidence"]] == ["D1", "D2"]
    assert state["tool_calls"] == [{"tool": "search_docs", "input": {"query": "횡단 사고", "k": 2}}]
    v = state["verdicts"][-1]
    assert v["disputed"] == [] and v["final"][0]["by"] == "agree"
    assert state["unsupported"] == [] and state["revisions"] == 0
    s = tracer.summary()
    assert s["nodes"] == ["router", "doc_retriever", "answerer", "verifiers"]
    spans = tracer.spans
    assert any(x["kind"] == "tool" and x["name"] == "search_docs" for x in spans)
    llama = [x for x in spans if x["kind"] == "llm" and x.get("model") == LLAMA]
    assert llama and llama[0]["cost_usd"] == 0.0 and llama[0]["input_tokens"] == 300


def test_tool_round_limit_forces_answer():
    msgs = FakeMessages()
    llm.set_client(NS(beta=NS(messages=msgs)))
    from app.config import DOC_AGENT
    from app.nodes import SEARCH_DOCS_TOOL
    calls = []
    resp, usages, recorded = llm.call_tools("t", DOC_AGENT, "s", "u", [SEARCH_DOCS_TOOL],
                                            lambda n, a: calls.append(a) or "결과", max_rounds=0)
    assert msgs.calls[0]["tool_choice"] == {"type": "none"} and calls == []


def test_web_citations_become_evidence_and_dedupe():
    blocks = [NS(type="text", text="x", citations=[
        NS(url="https://a", title="A", cited_text="원문1"), NS(url="https://a", title="A", cited_text="원문1"),
        NS(url="https://b", title="B", cited_text="원문2")]), NS(type="text", text="y", citations=None)]
    ev = web_evidence(blocks)
    assert [(e["id"], e["text"]) for e in ev] == [("W1", "원문1"), ("W2", "원문2")]


def test_both_route_runs_doc_and_web_in_parallel(monkeypatch):
    setup(monkeypatch, FakeMessages(route="both"))
    state, tracer = run("전기차와 충전기", "base")
    ids = sorted(e["id"] for e in state["evidence"])
    assert ids == ["D1", "D2", "W1"]
    assert set(tracer.summary()["nodes"]) >= {"doc_retriever", "web_researcher"}
    assert tracer.summary()["nodes"].count("answerer") == 1


def test_none_route_skips_retrieval(monkeypatch):
    msgs, _ = setup(monkeypatch, FakeMessages(route="none", answers=[
        Answer(answer="제공된 근거로는 답할 수 없습니다", claims=[], abstained=True)]))
    state, tracer = run("우리 회사 셔틀 이용객 수?", "base")
    assert state["evidence"] == [] and state["abstained"] is True
    assert tracer.summary()["nodes"] == ["router", "answerer", "verifiers"]


def test_disagreement_goes_to_adjudicator_then_revision(monkeypatch):
    # Llama는 통과, Haiku는 실패 → 판정자(Sonnet)가 실패로 결정 → 1회 수정 → 두 번째 검증은 둘 다 통과
    msgs, _ = setup(monkeypatch, FakeMessages(haiku_supported=[False, True], adjudicator_supported=False),
                    FakeOllama(supported=[True, True]))
    state, tracer = run("횡단 사고는 몇 건?", "base")
    first, second = state["verdicts"]
    assert first["disputed"] == [0] and first["final"][0]["by"] == "adjudicator"
    assert second["disputed"] == [] and state["unsupported"] == []
    assert state["revisions"] == 1
    answer_calls = [c for c in msgs.calls if c.get("output_format") is Answer]
    assert "검증 결과" in answer_calls[1]["messages"][0]["content"]


def test_revision_cap(monkeypatch):
    setup(monkeypatch, FakeMessages(haiku_supported=[False, False]), FakeOllama(supported=[False, False]))
    state, _ = run("횡단 사고는 몇 건?", "base")
    assert state["revisions"] == 1 and state["unsupported"] == [0] and len(state["verdicts"]) == 2


def test_no_verify_version_skips_verifiers(monkeypatch):
    _, ollama = setup(monkeypatch, FakeMessages())
    state, tracer = run("횡단 사고는 몇 건?", "no_verify")
    assert "verifiers" not in tracer.summary()["nodes"] and ollama.calls == []


def test_llama_answerer_version(monkeypatch):
    msgs, ollama = setup(monkeypatch, FakeMessages())
    state, _ = run("횡단 사고는 몇 건?", "ans_llama")
    assert state["answer"] == "라마 답변 [D1]"
    assert not any(c.get("output_format") is Answer for c in msgs.calls)
    assert len(ollama.calls) == 2  # 답변 1 + 검증 1


def test_verifier_failure_falls_back_to_adjudicator(monkeypatch):
    def broken(*a, **k):
        import httpx
        raise httpx.ConnectError("off")
    setup(monkeypatch, FakeMessages(adjudicator_supported=True))
    import httpx
    monkeypatch.setattr(httpx, "post", broken)
    state, _ = run("횡단 사고는 몇 건?", "base")
    v = state["verdicts"][-1]
    assert "llama" in v["errors"] and v["final"][0]["by"] == "adjudicator"


def test_sonnet_uses_fallback_haiku_does_not(monkeypatch):
    msgs, _ = setup(monkeypatch, FakeMessages())
    run("횡단 사고는 몇 건?", "base")
    for c in msgs.calls:
        if c["model"].startswith("claude-sonnet"):
            assert c["fallbacks"] == "default"
        else:
            assert "fallbacks" not in c


def test_chunk_records_keeps_records_whole():
    recs = [f"[지역{i}] " + "가" * 150 for i in range(6)]
    chunks = chunk_records("제목줄", recs, size=500)
    assert all(c.startswith("제목줄\n") for c in chunks)
    body = "\n".join(c.split("\n", 1)[1] for c in chunks).split("\n")
    assert body == recs  # 기록이 중간에 잘리지 않는다


def test_second_model_reuses_evidence_without_routing_again(monkeypatch):
    fake = FakeMessages(route="docs")
    setup(monkeypatch, fake)
    first, _ = run("횡단 사고 건수는?", grade=1)
    fake.calls.clear()
    second, _ = run("횡단 사고 건수는?", grade=1, reuse=first)
    assert second["evidence"] == first["evidence"]
    assert not any(c.get("output_format") is Route or c.get("tools") for c in fake.calls)


def test_answer_without_claim_list_is_still_verified(monkeypatch):
    """Llama가 주장 목록을 본문에 섞어 쓰면, 문장에서 주장을 뽑아 검증해야 한다."""
    messy = Answer(answer="횡단중 사고는 13,777건입니다 [D1]. 사망자는 13명입니다.\nclaims: 덧붙은 글 [W2]", claims=[])
    setup(monkeypatch, FakeMessages(route="docs", haiku_supported=(True,), answers=[messy, messy]))
    state, _ = run("횡단 사고 건수는?")
    assert state["answer"] == "횡단중 사고는 13,777건입니다 [D1]. 사망자는 13명입니다."
    assert [c["evidence_ids"] for c in state["claims"]] == [["D1"], []]
    assert state["verdicts"]
