"""CLI 진입점.

    python main.py "질문" [--version v1|v2]
    python main.py --show-trace <run_id | 경로>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.graph import run  # noqa: E402
from app.tracing import TRACE_DIR, list_traces, load_trace  # noqa: E402


def show_trace(ref: str) -> None:
    path = Path(ref)
    if not path.exists():
        path = TRACE_DIR / f"{ref}.jsonl"
    if ref == "latest":
        path = list_traces()[0]
    records = load_trace(path)
    spans = [r for r in records if r["type"] == "span"]
    t0 = min(s["start"] for s in spans)
    print(f"trace: {path.name}")
    print(f"{'종류':<5} {'이름':<11} {'시작(s)':>7} {'소요(s)':>7} {'모델':<18} {'in':>7} {'out':>6} {'검색':>4} {'비용($)':>8}  stop")
    for s in sorted(spans, key=lambda s: (s["start"], s["kind"] != "node")):
        indent = "" if s["kind"] == "node" else "  "
        print(f"{s['kind']:<5} {indent + s['name']:<11} {s['start'] - t0:>7.1f} {s['duration_s']:>7.1f} "
              f"{s.get('model', ''):<18} {s.get('input_tokens', ''):>7} {s.get('output_tokens', ''):>6} "
              f"{s.get('web_searches', ''):>4} {s.get('cost_usd', ''):>8}  {s.get('stop_reason') or s.get('error') or ''}")
    end = next((r for r in records if r["type"] == "run_end"), None)
    if end:
        print("\n요약:", end["summary"])


def main() -> int:
    p = argparse.ArgumentParser(description="멀티 에이전트 리서치 리포트 생성기")
    p.add_argument("question", nargs="?")
    p.add_argument("--version", default="v2", choices=["v1", "v2", "v3", "v3_1", "v4"])
    p.add_argument("--show-trace", metavar="RUN_ID")
    args = p.parse_args()

    if args.show_trace:
        show_trace(args.show_trace)
        return 0
    if not args.question:
        p.error("질문을 입력하세요")

    state, tracer = run(args.question, version=args.version)
    print(state["draft"])
    c = state["critique"]
    print("\n---")
    print(f"Critic: coverage={c['coverage']} accuracy={c['accuracy']} citation={c['citation']} "
          f"structure={c['structure']} passed={c['passed']} (수정 {state.get('revisions', 0)}회)")
    print(f"trace: {tracer.path}  요약: {tracer.summary()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
