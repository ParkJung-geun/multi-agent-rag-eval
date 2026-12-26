"""로컬 대시보드: streamlit run dashboard.py"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from app import config  # noqa: E402
from app.tracing import list_traces, load_trace  # noqa: E402

REPORTS = ROOT / "reports"
EXPERIMENTS = ["base", "base_r2", "prompt_v1", "ans_haiku", "ans_llama", "no_verify"]

st.set_page_config(page_title="RAG 멀티 에이전트 · 교차 검증 · Eval", page_icon="🧭", layout="wide")
st.title("문서 RAG + 웹 검색 멀티 에이전트 · AI 교차 검증 · 평가")
st.caption("LangGraph (Router → DocRetriever[벡터DB 도구 호출] ∥ WebResearcher → Answerer → Llama ∥ Haiku 검증 → Sonnet 판정) · "
           "Claude Haiku 5.5 / Sonnet 5.6 + 로컬 Llama 3.1 8B · JSONL 트레이스 · 정량 Eval")

tab_run, tab_trace, tab_eval, tab_arch = st.tabs(["① 질문 실행", "② 트레이스 뷰어", "③ 평가 결과 (실험 비교)", "④ 아키텍처"])


def _get(d: dict, i: int):
    return d.get(i) if i in d else d.get(str(i))


# ---------------- ① 실행 ----------------
def show_result(state: dict, summary: dict, run_id: str) -> None:
    rounds = state.get("verdicts") or []
    cols = st.columns(6)
    cols[0].metric("경로 (Router)", state.get("route", "-"))
    cols[1].metric("근거", f"문서 {sum(e['kind'] == 'doc' for e in state.get('evidence', []))} · 웹 {sum(e['kind'] == 'web' for e in state.get('evidence', []))}")
    cols[2].metric("수정 횟수", state.get("revisions", 0))
    cols[3].metric("지연", f"{summary['latency_s']}s")
    cols[4].metric("LLM 호출", summary["llm_calls"])
    cols[5].metric("비용", f"${summary['cost_usd']:.4f}")
    st.caption(f"Router 판단: {state.get('route_reason', '')}")
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### 최종 답변 (Answerer)")
        with st.container(border=True):
            st.markdown(state.get("answer", ""))
        st.markdown("#### 주장별 교차 검증")
        if rounds and rounds[-1].get("final"):
            last = rounds[-1]
            rows = []
            for i, c in enumerate(state.get("claims", [])):
                ll, hk, fn = _get(last["llama"], i), _get(last["haiku"], i), _get(last["final"], i)
                rows.append({"#": i, "주장": c["text"], "근거": ", ".join(c["evidence_ids"]),
                             "Llama 3.1": "-" if not ll else ("✔" if ll["supported"] else "✘"),
                             "Haiku 5.5": "-" if not hk else ("✔" if hk["supported"] else "✘"),
                             "최종": "-" if not fn else ("✔" if fn["supported"] else "✘") + (" (Sonnet 판정)" if fn.get("by") == "adjudicator" else "")})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if len(rounds) > 1:
                st.caption(f"검증 {len(rounds)}회: 첫 검증에서 근거 없는 주장 → Answerer 수정 → 재검증")
        else:
            st.caption("교차 검증을 끈 실험이거나 주장이 없습니다.")
    with right:
        st.markdown("#### 근거 (벡터DB 청크 · 웹 인용 원문)")
        for e in state.get("evidence", []):
            with st.expander(f"[{e['id']}] {e['title'][:60]}"):
                st.caption(e["source"])
                st.text(e["text"][:900])
        if state.get("tool_calls"):
            st.markdown("#### DocRetriever 도구 호출")
            st.dataframe(pd.DataFrame([{"도구": t["tool"], "입력": json.dumps(t["input"], ensure_ascii=False)}
                                       for t in state["tool_calls"]]), hide_index=True, width="stretch")
        st.caption(f"run_id: `{run_id}` → ② 트레이스 뷰어에서 확인")


with tab_run:
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    with st.form("run"):
        q = st.text_input("질문", value="2025년 대중교통 이용인원 합계는 서울 강남구가 부산 해운대구보다 몇 명 더 많나요?")
        version = st.radio("실험 설정", list(config.VERSIONS), horizontal=True,
                           help="base: Sonnet 답변 + v2 프롬프트 + 교차 검증 / prompt_v1: 단순 프롬프트 / ans_haiku·ans_llama: 답변 모델 교체 / no_verify: 교차 검증 끔")
        submitted = st.form_submit_button("실행", type="primary", disabled=not has_key)
    if not has_key:
        st.info("ANTHROPIC_API_KEY가 없어 실행은 꺼져 있습니다. 저장된 결과는 아래에서 볼 수 있습니다.")
    if submitted:
        from app.graph import run

        with st.status("에이전트 실행 중… (Router → 검색 → 답변 → 교차 검증)", expanded=False) as status:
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
        last_id = st.session_state["last"][2] if "last" in st.session_state else None
        pick = st.selectbox("트레이스 선택 (run_id)", names, index=names.index(last_id) if last_id in names else 0)
        records = load_trace(traces[names.index(pick)])
        spans = [r for r in records if r["type"] == "span"]
        end_rec = next((r for r in records if r["type"] == "run_end"), None)
        t0 = min(s["start"] for s in spans)
        st.write(f"**질문:** {records[0]['meta'].get('question', '')}  ·  **실험:** {records[0]['meta'].get('version', '')}")
        if end_rec:
            s = end_rec["summary"]
            c = st.columns(5)
            c[0].metric("총 지연", f"{s['latency_s']}s")
            c[1].metric("LLM 호출", s["llm_calls"])
            c[2].metric("입력/출력 토큰", f"{s['input_tokens']:,} / {s['output_tokens']:,}")
            c[3].metric("웹 검색", s["web_searches"])
            c[4].metric("비용", f"${s['cost_usd']:.4f}")
        df = pd.DataFrame([{
            "kind": sp["kind"], "name": sp["name"],
            "label": sp["name"] if sp["kind"] == "node" else f"  └ {sp['kind']}:{sp['name']}",
            "start_s": round(sp["start"] - t0, 2), "end_s": round(sp["end"] - t0, 2),
            "duration_s": sp["duration_s"], "model": sp.get("model", ""),
            "input_tokens": sp.get("input_tokens"), "output_tokens": sp.get("output_tokens"),
            "cost_usd": sp.get("cost_usd"),
            "stop_reason": sp.get("stop_reason") or sp.get("error") or "",
        } for sp in sorted(spans, key=lambda s: s["start"])])
        df["row"] = [f"{i:02d} {l}" for i, l in enumerate(df["label"])]
        df["provider"] = df["model"].map(lambda m: "로컬 Llama" if m == config.LLAMA else ("Claude" if m else "노드/도구"))
        st.markdown("#### 실행 타임라인")
        chart = alt.Chart(df).mark_bar(cornerRadius=3).encode(
            x=alt.X("start_s:Q", title="경과 시간 (s)"), x2="end_s:Q",
            y=alt.Y("row:N", sort=None, title=None),
            color=alt.Color("provider:N", title="실행 주체",
                            scale=alt.Scale(domain=["노드/도구", "Claude", "로컬 Llama"], range=["#cbd5e1", "#d97706", "#2563eb"])),
            tooltip=["name", "kind", "model", "duration_s", "input_tokens", "output_tokens", "cost_usd", "stop_reason"],
        ).properties(height=max(220, 24 * len(df)))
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
    data = {v: d for v in EXPERIMENTS if (d := load_eval(v)) is not None}
    if "base" not in data:
        st.info("reports/eval_base.jsonl이 필요합니다. `python -m eval.run_eval --version base`로 생성하세요.")
    else:
        quality = ["correctness", "citation_precision", "routing_acc", "retrieval_recall", "abstention_acc"]
        labels = {"correctness": "정답성", "citation_precision": "인용 정밀도", "routing_acc": "라우팅",
                  "retrieval_recall": "검색 재현율", "abstention_acc": "답불가 거절"}
        means = pd.DataFrame({v: d[quality].mean() for v, d in data.items()})
        cols = st.columns(len(quality))
        for col, k in zip(cols, quality):
            col.metric(f"{labels[k]} (base)", f"{means.loc[k, 'base']:.2f}")
        long = means.reset_index(names="metric").melt("metric", var_name="실험", value_name="score")
        long["metric"] = long["metric"].map(labels)
        st.markdown(f"#### 품질 지표 평균 ({' / '.join(f'{v} {len(d)}문항' for v, d in data.items())})")
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X("metric:N", title=None, sort=[labels[k] for k in quality]), xOffset="실험:N",
            y=alt.Y("score:Q", scale=alt.Scale(domain=[0, 1]), title="점수 (0~1)"),
            color=alt.Color("실험:N", sort=list(data)),
            tooltip=["metric", "실험", alt.Tooltip("score:Q", format=".3f")],
        ).properties(height=320), width="stretch")
        st.markdown("#### 교차 검증 · 운영 지표")
        ops = ["llama_haiku_agree", "disputed_rate", "final_unsupported_rate", "verifier_judge_agree",
               "latency_s", "cost_usd", "revisions", "invalid_citations"]
        opsdf = pd.DataFrame({v: d.reindex(columns=ops).mean() for v, d in data.items()}).round(4)
        opsdf.loc["cost_usd 합계"] = [round(d["cost_usd"].sum(), 4) for d in data.values()]
        st.dataframe(opsdf.rename_axis("지표").reset_index(), hide_index=True, width="stretch")
        st.markdown("#### 문항별 정답성")
        merged = None
        for v, d in data.items():
            part = d[["id", "type", "correctness"]].rename(columns={"correctness": v})
            merged = part if merged is None else merged.merge(part.drop(columns="type"), on="id", how="outer")
        st.dataframe(merged, hide_index=True, width="stretch")
        for name in ("comparison.md", "verifier_bench.md"):
            p = REPORTS / name
            if p.exists():
                with st.expander(name):
                    st.markdown(p.read_text(encoding="utf-8"))


# ---------------- ④ 아키텍처 ----------------
with tab_arch:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### LangGraph 상태 그래프")
        st.graphviz_chart("""
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.25; ranksep=0.3; edge [fontsize=10, fontname="Helvetica"];
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, margin="0.1,0.05", fillcolor="#fff7ed", color="#d97706"];
  start [label="START", shape=circle, fillcolor="#e5e7eb", color="#9ca3af"];
  end [label="END", shape=doublecircle, fillcolor="#e5e7eb", color="#9ca3af"];
  router [label="Router\\nHaiku 5.5\\ndocs/web/both/none"];
  doc [label="DocRetriever\\nHaiku 5.5 + search_docs 도구\\n벡터DB (e5-small)"];
  web [label="WebResearcher\\nHaiku 5.5 + web_search\\n인용 원문 보존"];
  ans [label="Answerer\\nSonnet 5.6 (실험: Haiku·Llama)\\n주장별 근거 ID"];
  llama [label="Verifier A\\nLlama 3.1 8B (로컬)", fillcolor="#eff6ff", color="#2563eb"];
  haiku [label="Verifier B\\nHaiku 5.5"];
  adj [label="Adjudicator\\nSonnet 5.6\\n불일치 주장만"];
  start -> router; router -> doc [label="docs/both"]; router -> web [label="web/both"]; router -> ans [label="none"];
  doc -> ans; web -> ans; ans -> llama; ans -> haiku; llama -> adj; haiku -> adj;
  adj -> ans [label="근거 없는 주장 (최대 1회)", style=dashed, color="#dc2626", fontcolor="#dc2626"];
  adj -> end [label="통과"];
}
""", width="stretch")
        st.markdown("""
| 주차 | 이 프로젝트에서 |
|---|---|
| 1주차 다중 LLM·프롬프트 비교 | Claude Haiku·Sonnet + 로컬 Llama, Answerer 모델·프롬프트 v1/v2 실험 |
| 2주차 RAG·벡터DB·Tool Calling·구조화 출력 | 교통 공공데이터 전처리 → SQLite 벡터DB, `search_docs` 도구 루프, Pydantic·JSON 스키마 출력 |
| 3~4주차 오케스트레이션·트레이싱·Eval·LLMOps | LangGraph 병렬 분기·수정 루프, JSONL 트레이스, 20문항 eval, 회귀 게이트 |
""")
    with right:
        st.markdown("#### 모델 배치")
        st.dataframe(pd.DataFrame([
            {"에이전트": n, "모델": c.model, "effort": c.effort} for n, c in [
                ("Router", config.ROUTER), ("DocRetriever", config.DOC_AGENT), ("WebResearcher", config.WEB_AGENT),
                ("Answerer", config.ANSWERER), ("Verifier A", config.VERIFIER_LOCAL),
                ("Verifier B", config.VERIFIER_CLAUDE), ("Adjudicator", config.ADJUDICATOR), ("Judge (eval)", config.JUDGE)]
        ]), hide_index=True, width="stretch")
        st.markdown("#### 실험")
        st.dataframe(pd.DataFrame([
            {"실험": v.name, "프롬프트": v.answer_prompt, "답변 모델": v.answer_model, "교차 검증": "켬" if v.verify else "끔"}
            for v in config.VERSIONS.values()]), hide_index=True, width="stretch")
        st.markdown("#### 단가 (1M 토큰당)")
        st.dataframe(pd.DataFrame([{"모델": m, "input $": p[0], "output $": p[1]} for m, p in config.PRICES.items()]),
                     hide_index=True, width="stretch")
