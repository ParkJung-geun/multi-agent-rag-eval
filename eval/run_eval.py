"""로컬 평가 러너.

    python -m eval.run_eval --version v1 [--limit 3]
    python -m eval.run_eval --compare v1 v2
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.graph import run  # noqa: E402
from app.nodes import format_notes  # noqa: E402
from eval.evaluators import citation_metrics, judge  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "eval" / "dataset.jsonl"
REPORTS = ROOT / "reports"

QUALITY = ["coverage", "faithfulness", "citation_rate", "critic_pass_at_1", "critic_final_pass", "critic_avg"]
OPS = ["latency_s", "total_tokens", "cost_usd", "revisions", "invalid_citations"]
LOWER_IS_BETTER = {"latency_s", "total_tokens", "cost_usd", "total_cost_usd", "revisions", "invalid_citations"}


def load_dataset(limit: int | None = None) -> list[dict]:
    items = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    return items[:limit] if limit else items


def evaluate_item(item: dict, version: str) -> dict:
    run_id = f"eval-{version}-{item['id']}-{time.strftime('%H%M%S')}"
    try:
        state, tracer = run(item["question"], version=version, run_id=run_id,
                            meta={"eval_item": item["id"]})
    except Exception as e:  # noqa: BLE001 - 한 문항 실패가 전체를 멈추지 않게
        return {"id": item["id"], "version": version, "run_id": run_id, "error": repr(e)}
    summary = tracer.summary()
    cites = citation_metrics(state["draft"], len(state.get("sources", [])))
    try:
        j, judge_usage = judge(item["question"], item["key_points"], format_notes(state), state["draft"])
    except Exception as e:  # noqa: BLE001
        j, judge_usage = {"coverage": None, "faithfulness": None, "judge_error": repr(e)}, []
    critiques = state.get("critiques", [])
    return {
        "id": item["id"], "version": version, "run_id": run_id, "question": item["question"],
        **{k: j.get(k) for k in ("coverage", "faithfulness")},
        "citation_rate": cites["citation_rate"], "invalid_citations": cites["invalid_citations"],
        "critic_pass_at_1": 1.0 if state.get("first_pass") else 0.0,
        "critic_final_pass": 1.0 if state["critique"]["passed"] else 0.0,
        "critic_avg": state["critique"]["avg"],
        "revisions": state.get("revisions", 0),
        "latency_s": summary["latency_s"],
        "total_tokens": summary["input_tokens"] + summary["output_tokens"],
        "cost_usd": summary["cost_usd"],
        "web_searches": summary["web_searches"],
        "n_sources": len(state.get("sources", [])),
        "judge_cost_usd": round(sum(u.get("cost_usd", 0) for u in judge_usage), 5),
        "missed_points": j.get("missed_points", []),
        "unsupported_examples": j.get("unsupported_examples", []),
        "critic_history": [{k: c[k] for k in ("coverage", "accuracy", "citation", "structure", "passed")}
                           for c in critiques],
        "report": state["draft"],
    }


def mean(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    agg = {k: mean(ok, k) for k in QUALITY + OPS}
    agg["total_cost_usd"] = round(sum(r["cost_usd"] for r in ok), 4)
    agg["judge_cost_usd"] = round(sum(r["judge_cost_usd"] for r in ok), 4)
    agg["n"] = len(ok)
    agg["errors"] = len(rows) - len(ok)
    return agg


def write_version_report(version: str, rows: list[dict]) -> Path:
    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / f"eval_{version}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = aggregate(rows)
    lines = [f"# 평가 결과: {version}", "", f"- 문항 수: {agg['n']} (오류 {agg['errors']})",
             f"- 파이프라인 비용 합계: ${agg['total_cost_usd']} / 채점(judge) 비용: ${agg['judge_cost_usd']}", "",
             "| 지표 | 평균 |", "|---|---|"]
    lines += [f"| {k} | {agg[k]} |" for k in QUALITY + OPS]
    lines += ["", "## 문항별", "",
              "| id | coverage | faithfulness | citation_rate | pass@1 | 수정 | latency_s | cost_usd | run_id |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['id']} | 오류: {r['error'][:60]} |||||||{r['run_id']} |")
            continue
        lines.append(f"| {r['id']} | {r['coverage']} | {r['faithfulness']} | {r['citation_rate']} | "
                     f"{r['critic_pass_at_1']} | {r['revisions']} | {r['latency_s']} | {r['cost_usd']} | {r['run_id']} |")
    path = REPORTS / f"eval_{version}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_rows(version: str) -> list[dict]:
    path = REPORTS / f"eval_{version}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def compare(a: str, b: str) -> Path:
    ra, rb = aggregate(load_rows(a)), aggregate(load_rows(b))
    lines = [f"# {a} → {b} 비교", "", f"| 지표 | {a} | {b} | 변화 | 판정 |", "|---|---|---|---|---|"]
    for k in QUALITY + OPS + ["total_cost_usd"]:
        va, vb = ra.get(k), rb.get(k)
        if va is None or vb is None:
            lines.append(f"| {k} | {va} | {vb} | - | - |")
            continue
        diff = round(vb - va, 3)
        better = (diff < 0) if k in LOWER_IS_BETTER else (diff > 0)
        verdict = "개선" if better else ("동일" if diff == 0 else "악화")
        lines.append(f"| {k} | {va} | {vb} | {diff:+} | {verdict} |")
    lines += ["", "> critic_* 지표는 버전마다 Critic 프롬프트가 달라(v2가 더 엄격) 버전 간 직접 비교용이 아니라 참고용입니다.",
              "> 버전 간 비교는 같은 judge로 채점한 coverage·faithfulness·citation_rate와 운영 지표를 기준으로 합니다."]
    path = REPORTS / "comparison.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=["v1", "v2"])
    p.add_argument("--compare", nargs=2, metavar=("A", "B"))
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()

    if args.compare:
        path = compare(*args.compare)
        print(path.read_text(encoding="utf-8"))
        return 0
    if not args.version:
        p.error("--version 또는 --compare가 필요합니다")

    items = load_dataset(args.limit)
    print(f"{args.version}: {len(items)}문항 평가 시작 (동시 {args.workers})")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda it: evaluate_item(it, args.version), items))
    for r in rows:
        status = r.get("error") or f"coverage={r['coverage']} faith={r['faithfulness']} cite={r['citation_rate']}"
        print(f"  {r['id']}: {status}")
    path = write_version_report(args.version, rows)
    print(path.read_text(encoding="utf-8").split("## 문항별")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
