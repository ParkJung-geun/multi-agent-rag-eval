"""로컬 대시보드: streamlit run dashboard.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from app import config  # noqa: E402
from app.tracing import list_traces, load_trace  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"

st.set_page_config(page_title="멀티 에이전트 리서치 · Eval 대시보드", page_icon="🧭", layout="wide")
st.title("멀티 에이전트 리서치 리포트 · 트레이싱 · 평가")
st.caption("LangGraph 상태 그래프 (Planner → Researcher → Writer ⇄ Critic) · Claude Haiku 5.5 + Sonnet 5.6 · 로컬 JSONL 트레이스 · 정량 Eval")

tab_run, tab_trace, tab_eval, tab_arch = st.tabs(["① 에이전트 실행", "② 트레이스 뷰어", "③ 평가 결과 (버전 비교)", "④ 아키텍처"])


# ---------------- ① 실행 ----------------
def show_result(state: dict, summary: dict, run_id: str) -> None:
    c = state["critique"]
    cols = st.columns(6)
    cols[0].metric("Critic 평균", f"{c['avg']:.2f} / 5")
    cols[1].metric("통과", "✅" if c["passed"] else "❌")
    cols[2].metric("수정 횟수", state.get("revisions", 0))
    cols[3].metric("지연", f"{summary['latency_s']}s")
    cols[4].metric("토큰", f"{summary['input_tokens'] + summary['output_tokens']:,}")
    cols[5].metric("비용", f"${summary['cost_usd']:.4f}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### 최종 리포트")
        with st.container(border=True, height=560):
            st.markdown(state["draft"])
    with right:
        st.markdown("#### 계획 (Planner)")
        for i, q in enumerate(state.get("plan", []), 1):
            st.write(f"{i}. {q}")
        st.markdown("#### Critic 이력")
        st.dataframe(pd.DataFrame([{k: h[k] for k in ("revision", "coverage", "accuracy", "citation", "structure", "passed")}
                                   for h in state.get("critiques", [])]), hide_index=True, width="stretch")
        st.markdown(f"#### 출처 ({len(state.get('sources', []))}개)")
        st.dataframe(pd.DataFrame(state.get("sources", [])), hide_index=True, width="stretch", height=200)
        st.caption(f"run_id: `{run_id}` → ② 트레이스 뷰어에서 확인")


with tab_run:
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    with st.form("run"):
        q = st.text_input("질문", value="소형 언어모델(SLM)이 온디바이스 AI에서 주목받는 이유와 한계는 무엇인가?")
        version = st.radio("파이프라인 버전", ["v4", "v3_1", "v3", "v2", "v1"], horizontal=True,
                           help="v1: 기준선, Critic 루프 없음 / v2: 인용·근거 규칙 + Critic 수정 / v3: v2 + 꼭 다룰 포인트 체크리스트 / v3_1: 체크리스트 중요도 순 6~8개 / v4: v3_1 + 기본 검색 도구")
        submitted = st.form_submit_button("실행", type="primary", disabled=not has_key)
    if not has_key:
        st.info("ANTHROPIC_API_KEY가 없어 실행은 꺼져 있습니다. 저장된 결과는 아래에서 볼 수 있습니다.")
    if submitted:
        from app.graph import run

        with st.status("에이전트 실행 중… (Planner → Researcher → Writer → Critic)", expanded=False) as status:
            state, tracer = run(q, version=version)
            status.update(label="완료", state="complete")
        st.session_state["last"] = (state, tracer.summary(), tracer.run_id)
    if "last" in st.session_state:
        show_result(*st.session_state["last"])
    else:
        saved = sorted((ROOT / "traces").glob("*.state.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if saved:
            pick = st.selectbox("저장된 실행 결과", [p.name.removesuffix(".state.json") for p in saved])
            state = json.loads((ROOT / "traces" / f"{pick}.state.json").read_text(encoding="utf-8"))
            tpath = ROOT / "traces" / f"{pick}.jsonl"
            end = next((r for r in load_trace(tpath) if r["type"] == "run_end"), None) if tpath.exists() else None
            if end:
                show_result(state, end["summary"], pick)


# ---------------- ② 트레이스 ----------------
with tab_trace:
    traces = list_traces()
    if not traces:
        st.info("traces/ 폴더에 트레이스가 없습니다.")
    else:
        names = [p.stem for p in traces]
        default = names.index(st.session_state["last"][2]) if "last" in st.session_state and st.session_state["last"][2] in names else 0
        pick = st.selectbox("트레이스 선택 (run_id)", names, index=default)
        records = load_trace(traces[names.index(pick)])
        spans = [r for r in records if r["type"] == "span"]
        start_rec = records[0]
        end_rec = next((r for r in records if r["type"] == "run_end"), None)
        t0 = min(s["start"] for s in spans)
        st.write(f"**질문:** {start_rec['meta'].get('question', '')}  ·  **버전:** {start_rec['meta'].get('version', '')}")
        if end_rec:
            s = end_rec["summary"]
            c = st.columns(5)
            c[0].metric("총 지연", f"{s['latency_s']}s")
            c[1].metric("LLM 호출", s["llm_calls"])
            c[2].metric("입력/출력 토큰", f"{s['input_tokens']:,} / {s['output_tokens']:,}")
            c[3].metric("웹 검색 (오류)", f"{s['web_searches']} ({s.get('tool_errors', 0)})")
            c[4].metric("비용", f"${s['cost_usd']:.4f}")
        df = pd.DataFrame([{
            "kind": sp["kind"], "name": sp["name"],
            "label": sp["name"] if sp["kind"] == "node" else f"  └ llm:{sp['name']}",
            "start_s": round(sp["start"] - t0, 2), "end_s": round(sp["end"] - t0, 2),
            "duration_s": sp["duration_s"], "model": sp.get("model", ""),
            "input_tokens": sp.get("input_tokens"), "output_tokens": sp.get("output_tokens"),
            "web_searches": sp.get("web_searches"), "tool_errors": ", ".join(sp.get("tool_errors") or []),
            "cost_usd": sp.get("cost_usd"),
            "stop_reason": sp.get("stop_reason") or sp.get("error") or "",
        } for sp in sorted(spans, key=lambda s: s["start"])])
        df["row"] = [f"{i:02d} {l}" for i, l in enumerate(df["label"])]
        st.markdown("#### 실행 타임라인")
        chart = alt.Chart(df).mark_bar(cornerRadius=3).encode(
            x=alt.X("start_s:Q", title="경과 시간 (s)"), x2="end_s:Q",
            y=alt.Y("row:N", sort=None, title=None),
            color=alt.Color("name:N", title="에이전트"),
            tooltip=["name", "kind", "model", "duration_s", "input_tokens", "output_tokens", "cost_usd", "stop_reason"],
        ).properties(height=max(220, 26 * len(df)))
        st.altair_chart(chart, width="stretch")
        st.markdown("#### span 상세")
        st.dataframe(df.drop(columns=["row", "label"]), hide_index=True, width="stretch")


# ---------------- ③ 평가 ----------------
def load_eval(v: str) -> pd.DataFrame | None:
    p = REPORTS / f"eval_{v}.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame([r for r in rows if "error" not in r])


with tab_eval:
    data = {v: d for v in ("v1", "v2", "v3", "v3_1", "v4") if (d := load_eval(v)) is not None}
    if "v1" not in data or len(data) < 2:
        st.info("reports/eval_v1.jsonl과 비교할 버전 결과가 필요합니다. `python -m eval.run_eval --version v1` 등으로 생성하세요.")
    else:
        vers = list(data)
        latest = vers[-1]
        quality = ["coverage", "faithfulness", "citation_rate"]  # 같은 judge·규칙으로 채점한 지표만 비교
        means = pd.DataFrame({v: d[quality].mean() for v, d in data.items()})
        cols = st.columns(len(quality))
        for col, k in zip(cols, quality):
            col.metric(f"{k} ({latest})", f"{means.loc[k, latest]:.2f}", f"{means.loc[k, latest] - means.loc[k, 'v1']:+.2f} vs v1")
        long = means.reset_index(names="metric").melt("metric", var_name="version", value_name="score")
        st.markdown(f"#### 품질 지표 평균 ({' / '.join(f'{v} {len(d)}문항' for v, d in data.items())})")
        palette = {"v1": "#9aa5b1", "v2": "#bfdbfe", "v3": "#93c5fd", "v3_1": "#60a5fa", "v4": "#1d4ed8"}
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("metric:N", title=None, sort=quality), xOffset="version:N",
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="점수 (0~1)"),
            color=alt.Color("version:N", scale=alt.Scale(domain=vers, range=[palette[v] for v in vers])),
            tooltip=["metric", "version", alt.Tooltip("score:Q", format=".3f")],
        ).properties(height=320), width="stretch")
        st.caption("참고(버전 간 비교 제외 — Critic 프롬프트가 버전마다 다름): Critic 첫 통과율 "
                   + " / ".join(f"{v} {d['critic_pass_at_1'].mean():.2f}" for v, d in data.items()))
        st.markdown("#### 운영 지표 (LLMOps)")
        ops = ["latency_s", "total_tokens", "cost_usd", "revisions", "invalid_citations", "failed_notes"]
        for d in data.values():
            if "failed_notes" not in d:  # v4 이전 결과는 저장된 상태에서 다시 센다
                from eval.evaluators import failed_notes as _fn
                d["failed_notes"] = [_fn(json.loads((ROOT / "traces" / f"{rid}.state.json").read_text(encoding="utf-8")).get("notes", []))
                                     for rid in d["run_id"]]
        opsdf = pd.DataFrame({f"{v} 평균": d[ops].mean() for v, d in data.items()}).round(4)
        opsdf.loc["cost_usd 합계"] = [round(d["cost_usd"].sum(), 4) for d in data.values()]
        st.dataframe(opsdf.rename_axis("지표").reset_index(), hide_index=True, width="stretch")
        st.markdown("#### 문항별 coverage / citation_rate")
        merged = None
        for v, d in data.items():
            part = d[["id", "coverage", "citation_rate"]].rename(columns={"coverage": f"coverage_{v}", "citation_rate": f"citation_{v}"})
            merged = part if merged is None else merged.merge(part, on="id", how="outer")
        st.dataframe(merged, hide_index=True, width="stretch")
        cmp = REPORTS / "comparison.md"
        if cmp.exists():
            with st.expander("comparison.md"):
                st.markdown(cmp.read_text(encoding="utf-8"))


# ---------------- ④ 아키텍처 ----------------
with tab_arch:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### LangGraph 상태 그래프")
        st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.35; edge [fontsize=11, fontname="Helvetica"];
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=13, margin="0.12,0.06", fillcolor="#eef2ff", color="#6366f1"];
  start [label="START", shape=circle, fillcolor="#e5e7eb", color="#9ca3af"];
  end [label="END", shape=doublecircle, fillcolor="#e5e7eb", color="#9ca3af"];
  planner [label="Planner\\nHaiku 5.5 · low\\n하위 질문 + 체크리스트(v3)"];
  researcher [label="Researcher ×N (병렬)\\nHaiku 5.5 · low\\nweb_search"];
  writer [label="Writer\\nSonnet 5.6 · medium\\n출처 표기 리포트"];
  critic [label="Critic\\nSonnet 5.6 · medium\\n루브릭 채점"];
  start -> planner -> researcher -> writer -> critic;
  critic -> writer [label="미통과 & 수정 0회 (v2)", style=dashed, color="#dc2626", fontcolor="#dc2626"];
  critic -> end [label="통과 / v1"];
}
""", width="stretch")
        st.markdown("""
**상태(State)**: `question · plan · notes · sources · draft · critique · critiques[] · revisions · first_pass · usage[]`
(`usage`·`critiques`는 reducer로 누적)

**트레이싱**: 노드 span + LLM 호출 span(부모-자식) → `traces/<run_id>.jsonl` (토큰·비용·stop_reason·오류)

**평가**: 12문항 데이터셋(이번 비교는 6문항) → coverage·faithfulness(LLM-as-judge, Sonnet 5.6) + citation_rate(규칙) + Critic 통과율 + 지연·토큰·비용
""")
    with right:
        st.markdown("#### 모델 배치")
        st.dataframe(pd.DataFrame([
            {"에이전트": "Planner", "모델": config.PLANNER.model, "effort": config.PLANNER.effort},
            {"에이전트": "Researcher", "모델": config.RESEARCHER.model, "effort": config.RESEARCHER.effort},
            {"에이전트": "Writer", "모델": config.WRITER.model, "effort": config.WRITER.effort},
            {"에이전트": "Critic", "모델": config.CRITIC.model, "effort": config.CRITIC.effort},
            {"에이전트": "Judge (eval)", "모델": config.JUDGE.model, "effort": config.JUDGE.effort},
        ]), hide_index=True, width="stretch")
        st.markdown("#### 버전")
        st.dataframe(pd.DataFrame([
            {"버전": "v1", "프롬프트": "기준선(단순 지시)", "Critic 루프": "없음"},
            {"버전": "v2", "프롬프트": "측면 점검·문단별 인용·근거 없는 주장 금지", "Critic 루프": "최대 1회 수정"},
            {"버전": "v3", "프롬프트": "v2 + 꼭 다룰 포인트 체크리스트 공유, 1300단어", "Critic 루프": "최대 1회 (누락 포인트 우선)"},
            {"버전": "v3_1", "프롬프트": "체크리스트 중요도 순 6~8개, 포인트 중심 섹션", "Critic 루프": "최대 1회 (누락 포인트 우선)"},
            {"버전": "v4", "프롬프트": "v3_1과 같음, 검색 도구만 web_search_20250305", "Critic 루프": "최대 1회 (누락 포인트 우선)"},
        ]), hide_index=True, width="stretch")
        st.markdown("#### 단가 (1M 토큰당)")
        st.dataframe(pd.DataFrame([{"모델": m, "input $": p[0], "output $": p[1]} for m, p in config.PRICES.items()]),
                     hide_index=True, width="stretch")
