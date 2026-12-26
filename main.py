"""CLI 진입점.

    python main.py "질문" [--version base|prompt_v1|ans_haiku|ans_llama|no_verify]
    python main.py --show-trace <run_id | latest>
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

from app.config import VERSIONS  # noqa: E402
from app.graph import run  # noqa: E402
from app.tracing import TRACE_DIR, list_traces, load_trace  # noqa: E402


def show_trace(ref: str) -> None:
    path = list_traces()[0] if ref == "latest" else Path(ref)
    if not path.exists():
        path = TRACE_DIR / f"{ref}.jsonl"
    records = load_trace(path)
    spans = [r for r in records if r["type"] == "span"]
    t0 = min(s["start"] for s in spans)
    print(f"trace: {path.name}")
    print(f"{'종류':<5} {'이름':<16} {'시작(s)':>7} {'소요(s)':>7} {'모델':<18} {'in':>7} {'out':>6} {'비용($)':>8}  stop/오류")
    for s in sorted(spans, key=lambda s: (s["start"], s["kind"] != "node")):
        indent = "" if s["kind"] == "node" else "  "
        print(f"{s['kind']:<5} {indent + s['name']:<16} {s['start'] - t0:>7.1f} {s['duration_s']:>7.1f} "
              f"{s.get('model', ''):<18} {s.get('input_tokens', ''):>7} {s.get('output_tokens', ''):>6} "
              f"{s.get('cost_usd', ''):>8}  {s.get('stop_reason') or s.get('error') or ''}")
    end = next((r for r in records if r["type"] == "run_end"), None)
    if end:
        print("\n요약:", end["summary"])


def main() -> int:
    p = argparse.ArgumentParser(description="문서 RAG + 웹 검색 멀티 에이전트 (Claude + 로컬 Llama 교차 검증)")
    p.add_argument("question", nargs="?")
    p.add_argument("--version", default="base", choices=list(VERSIONS))
    p.add_argument("--show-trace", metavar="RUN_ID")
    args = p.parse_args()

    if args.show_trace:
        show_trace(args.show_trace)
        return 0
    if not args.question:
        p.error("질문을 입력하세요")

    state, tracer = run(args.question, version=args.version)
    print(f"[경로] {state['route']} — {state.get('route_reason', '')}")
    print(f"\n{state['answer']}\n")
    ev = {e["id"]: e for e in state.get("evidence", [])}
    final = (state.get("verdicts") or [{}])[-1].get("final", {})
    for i, c in enumerate(state.get("claims", [])):
        f = final.get(i) or final.get(str(i))
        mark = "-" if f is None else ("✔" if f["supported"] else "✘")
        print(f"  {mark} 주장 {i}: {c['text']}  {c['evidence_ids']}")
    print("\n근거:")
    for e in ev.values():
        print(f"  [{e['id']}] {e['source'][:80]}")
    print(f"\n수정 {state.get('revisions', 0)}회 · trace: {tracer.path}\n요약: {tracer.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
