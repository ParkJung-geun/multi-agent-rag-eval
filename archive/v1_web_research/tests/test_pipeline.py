"""API 없이 그래프·트레이싱·지표를 검증한다 (가짜 Anthropic 클라이언트)."""
from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from app import llm, tracing
from app.graph import build_graph, route_after_critic, run
from app.nodes import (Critique, CritiqueWithChecklist, KeyPoint, Plan, PlanRanked, PlanWithChecklist,
                       SubQuestion)
from eval.evaluators import Judgement, citation_metrics

REPORT = """# 제목

## 요약
이 리포트는 테스트용 요약 문단입니다. 충분히 긴 문장으로 씁니다 [1].

## 본론
첫 번째 본문 문단은 출처가 있습니다. 내용이 충분히 길어야 문단으로 셉니다 [1][2].

두 번째 본문 문단은 출처가 없습니다. 이 문단은 인용 비율을 낮추는 역할을 합니다.

세 번째 문단은 없는 출처 번호를 씁니다. 잘못된 인용으로 집계되어야 합니다 [9].

## 출처
[1] A - https://a.example
[2] B - https://b.example
"""


def usage(i=100, o=50, searches=0):
    return NS(input_tokens=i, output_tokens=o, server_tool_use=NS(web_search_requests=searches))


class FakeMessages:
    def __init__(self, critic_passes: list[bool]):
        self.critic_passes = list(critic_passes)
        self.calls: list[dict] = []

    def create(self, **kw):
        self.calls.append(kw)
        if kw.get("tools"):  # researcher
            content = [
                NS(type="web_search_tool_result", content=[NS(url="https://a.example", title="A"),
                                                           NS(url="https://b.example", title="B")]),
                NS(type="text", text="요약 내용", citations=None),
            ]
            return NS(content=content, stop_reason="end_turn", usage=usage(searches=1), model=kw["model"])
        return NS(content=[NS(type="text", text=REPORT)], stop_reason="end_turn", usage=usage(), model=kw["model"])

    def parse(self, **kw):
        self.calls.append(kw)
        fmt = kw["output_format"]
        if fmt is Plan:
            out = Plan(sub_questions=["하위1", "하위2", "하위3"])
        elif fmt is PlanRanked:
            out = PlanRanked(sub_questions=["하위1", "하위2", "하위3"],
                             key_points=[KeyPoint(point=f"포인트{i}", sub_question_index=(i % 4) + 1) for i in range(10)])
        elif fmt is PlanWithChecklist:
            out = PlanWithChecklist(sub_questions=[SubQuestion(question=f"하위{i}", must_cover=[f"포인트{i}"])
                                                   for i in range(1, 4)])
        elif fmt in (Critique, CritiqueWithChecklist):
            ok = self.critic_passes.pop(0) if self.critic_passes else True
            s = 5 if ok else 3
            extra = {"missing_points": [] if ok else ["포인트2"]} if fmt is CritiqueWithChecklist else {}
            out = fmt(coverage=s, accuracy=s, citation=s, structure=s, passed=ok, feedback="고칠 점", **extra)
        elif fmt is Judgement:
            out = Judgement(key_points=[], claims_total=4, claims_supported=3, unsupported_examples=[])
        return NS(parsed_output=out, stop_reason="end_turn", usage=usage(), model=kw["model"], content=[])


def fake_client(critic_passes):
    return NS(beta=NS(messages=FakeMessages(critic_passes)))


@pytest.fixture(autouse=True)
def tmp_traces(tmp_path, monkeypatch):
    monkeypatch.setattr(tracing, "TRACE_DIR", tmp_path)
    yield tmp_path
    llm.set_client(None)


def test_graph_has_expected_nodes():
    nodes = set(build_graph().get_graph().nodes)
    assert {"planner", "researcher", "writer", "critic"} <= nodes


def test_v2_revises_until_critic_passes():
    client = fake_client([False, True])
    llm.set_client(client)
    state, tracer = run("질문", version="v2")
    assert state["revisions"] == 1
    assert state["first_pass"] is False
    assert state["critique"]["passed"] is True
    names = [s["name"] for s in tracer.spans if s["kind"] == "node"]
    assert names == ["planner", "researcher", "writer", "critic", "writer", "critic"]


def test_v2_stops_at_max_revisions():
    llm.set_client(fake_client([False, False, False, False]))
    state, _ = run("질문", version="v2")
    assert state["revisions"] == 1
    assert state["critique"]["passed"] is False


def test_v1_has_no_loop():
    llm.set_client(fake_client([False]))
    state, tracer = run("질문", version="v1")
    assert state["revisions"] == 0
    assert [s["name"] for s in tracer.spans if s["kind"] == "node"][-1] == "critic"


def test_trace_file_records_usage_and_cost(tmp_traces):
    llm.set_client(fake_client([True]))
    _, tracer = run("질문", version="v2")
    records = [json.loads(l) for l in tracer.path.read_text().splitlines()]
    assert records[0]["type"] == "run_start" and records[-1]["type"] == "run_end"
    llm_spans = [r for r in records if r.get("kind") == "llm"]
    assert {s["name"] for s in llm_spans} == {"planner", "researcher", "writer", "critic"}
    # 리서처 LLM span은 노드 span을 부모로 가진다 (스레드에서도)
    node_ids = {r["span_id"]: r["name"] for r in records if r.get("kind") == "node"}
    assert all(node_ids.get(s["parent_id"]) == s["name"] for s in llm_spans)
    summary = records[-1]["summary"]
    assert summary["web_searches"] == 3 and summary["cost_usd"] > 0


def test_sources_are_deduplicated():
    llm.set_client(fake_client([True]))
    state, _ = run("질문", version="v2")
    assert [s["url"] for s in state["sources"]] == ["https://a.example", "https://b.example"]
    assert all(n["source_ids"] == [1, 2] for n in state["notes"])


def test_sonnet_calls_use_fallback_and_haiku_does_not():
    client = fake_client([True])
    llm.set_client(client)
    run("질문", version="v2")
    for kw in client.beta.messages.calls:
        if kw["model"] == "claude-sonnet-5-6":
            assert kw["fallbacks"] == "default"
        else:
            assert "fallbacks" not in kw
        assert kw["thinking"] == {"type": "adaptive"}


def test_route_after_critic():
    assert route_after_critic({"version": "v1", "critique": {"passed": False}, "revisions": 0}) == "end"
    assert route_after_critic({"version": "v2", "critique": {"passed": False}, "revisions": 0}) == "revise"
    assert route_after_critic({"version": "v2", "critique": {"passed": True}, "revisions": 0}) == "end"
    assert route_after_critic({"version": "v2", "critique": {"passed": False}, "revisions": 1}) == "end"


def test_citation_metrics():
    m = citation_metrics(REPORT, n_sources=2)
    assert m["paragraphs"] == 4
    assert m["citation_rate"] == 0.5  # 4문단 중 유효 인용 2문단
    assert m["invalid_citations"] == 1


def test_refusal_raises():
    class Refuser(FakeMessages):
        def create(self, **kw):
            return NS(content=[], stop_reason="refusal", usage=usage(), model=kw["model"],
                      stop_details=NS(category="cyber"))

    llm.set_client(NS(beta=NS(messages=Refuser([]))))
    from app import config
    with pytest.raises(llm.LLMError):
        llm.call_text("writer", config.WRITER, "s", [{"role": "user", "content": "x"}])


def test_tool_errors_are_detected():
    resp = NS(content=[NS(type="web_search_tool_result", content=NS(error_code="invalid_tool_input")),
                       NS(type="web_search_tool_result", content=[NS(url="u", title="t")])])
    assert llm.tool_errors(resp) == ["invalid_tool_input"]


def test_v3_checklist_flows_to_all_agents():
    client = fake_client([False, True])
    llm.set_client(client)
    state, _ = run("질문", version="v3")
    assert state["must_cover"] == [["포인트1"], ["포인트2"], ["포인트3"]]
    calls = client.beta.messages.calls
    research = [c for c in calls if c.get("tools")]
    assert all("꼭 확인할 포인트" in c["messages"][0]["content"] for c in research)
    writers = [c for c in calls if c["model"] == "claude-sonnet-5-6" and "output_format" not in c]
    assert "꼭 다룰 포인트" in writers[0]["messages"][0]["content"]
    assert "1300단어" in writers[0]["messages"][0]["content"]
    assert "빠진 포인트 (반드시 추가)" in writers[1]["messages"][0]["content"]  # 수정 시 Critic의 누락 목록 반영
    assert state["critique"]["passed"] and state["revisions"] == 1


def test_v2_prompt_unchanged_by_v3():
    client = fake_client([True])
    llm.set_client(client)
    run("질문", version="v2")
    writer = [c for c in client.beta.messages.calls if c["model"] == "claude-sonnet-5-6" and "output_format" not in c][0]
    assert "900단어" in writer["messages"][0]["content"] and "꼭 다룰 포인트" not in writer["messages"][0]["content"]


def test_v3_1_caps_checklist_and_routes_points():
    llm.set_client(fake_client([True]))
    state, _ = run("질문", version="v3_1")
    flat = [p for ps in state["must_cover"] for p in ps]
    assert sorted(flat) == [f"포인트{i}" for i in range(8)]  # 중요도 상위 8개만 남는다
    assert len(state["must_cover"]) == 3  # 하위 질문 수와 같다
    # sub_question_index 4는 범위를 벗어나므로 마지막 하위 질문으로 간다
    assert "포인트3" in state["must_cover"][2]


def test_v4_uses_basic_search_tool_and_v3_1_keeps_dynamic():
    for ver, expected in (("v4", "web_search_20250305"), ("v3_1", "web_search_20260318")):
        client = fake_client([True])
        llm.set_client(client)
        run("질문", version=ver)
        tools = [c["tools"][0]["type"] for c in client.beta.messages.calls if c.get("tools")]
        assert tools and set(tools) == {expected}


def test_failed_notes_heuristic():
    from eval.evaluators import failed_notes
    notes = [{"summary": "웹 검색 도구의 사용 한도가 초과되어 자료를 찾지 못했습니다."},
             {"summary": "CCS는 포집·수송·저장 단계로 나뉩니다. 일부 수치는 자료에서 확인되지 않음."}]
    assert failed_notes(notes) == 1
