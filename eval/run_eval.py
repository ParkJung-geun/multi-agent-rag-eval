"""로컬 평가 러너.

    python -m eval.run_eval --version base [--limit 3] [--suffix _r2]
    python -m eval.run_eval --compare base prompt_v1 ans_haiku ans_llama no_verify
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from app.config import VERSIONS  # noqa: E402
from app.graph import run  # noqa: E402
from eval.evaluators import (citation_rules, judge, retrieval_recall, routing_ok,  # noqa: E402
                             verification_stats, verifier_judge_agree)

DATASET = ROOT / "eval" / "dataset.jsonl"
REPORTS = ROOT / "reports"

QUALITY = ["correctness", "citation_precision", "claims_cited_rate", "routing_acc", "retrieval_recall",
           "abstention_acc", "false_abstain"]
VERIFY = ["llama_haiku_agree", "disputed_rate", "final_unsupported_rate", "verifier_judge_agree"]
OPS = ["latency_s", "total_tokens", "cost_usd", "revisions", "invalid_citations", "verifier_errors"]
LOWER_IS_BETTER = {"latency_s", "total_tokens", "cost_usd", "total_cost_usd", "revisions", "invalid_citations",
                   "false_abstain", "final_unsupported_rate", "disputed_rate", "verifier_errors"}
LABELS = {
    "correctness": "정답성 (judge)", "citation_precision": "인용 정밀도 (judge)",
    "claims_cited_rate": "근거 달린 주장 비율", "routing_acc": "라우팅 정확도",
    "retrieval_recall": "검색 재현율 (정답 문서)", "abstention_acc": "답불가 문항 거절률",
    "false_abstain": "답할 수 있는데 거절한 비율", "llama_haiku_agree": "Llama·Haiku 판정 일치율",
    "disputed_rate": "판정자(Sonnet)로 간 주장 비율", "final_unsupported_rate": "최종 근거 없음 주장 비율",
    "verifier_judge_agree": "교차 검증 ↔ judge 일치율", "latency_s": "지연 (초)", "total_tokens": "토큰",
    "cost_usd": "비용 ($/문항)", "revisions": "수정 횟수", "invalid_citations": "없는 근거 번호 인용",
    "verifier_errors": "검증자 오류", "total_cost_usd": "파이프라인 비용 합계 ($)",
}


def load_dataset(limit: int | None = None, ids: list[str] | None = None) -> list[dict]:
    items = [json.loads(l) for l in DATASET.read_text(encoding="utf-8").splitlines() if l.strip()]
    if ids:
        items = [i for i in items if i["id"] in ids]
    return items[:limit] if limit else items


def evaluate_item(item: dict, version: str, tag: str) -> dict:
    run_id = f"eval-{tag}-{item['id']}-{time.strftime('%H%M%S')}"
    try:
        state, tracer = run(item["question"], version=version, run_id=run_id, meta={"eval_item": item["id"]})
    except Exception as e:  # noqa: BLE001 - 한 문항 실패가 전체를 멈추지 않게
        return {"id": item["id"], "version": version, "run_id": run_id, "error": repr(e)}
    summary = tracer.summary()
    try:
        j, judge_usage = judge(item, state)
    except Exception as e:  # noqa: BLE001
        j, judge_usage = {"correctness": None, "citation_precision": None, "judge_claims": {},
                          "judge_error": repr(e)}, []
    abstained = bool(state.get("abstained")) or bool(j.get("judge_abstained"))
    must = bool(item.get("must_abstain"))
    return {
        "id": item["id"], "type": item["type"], "version": version, "run_id": run_id, "question": item["question"],
        "route": state.get("route"),
        "correctness": j.get("correctness"), "correctness_reason": j.get("correctness_reason"),
        "citation_precision": j.get("citation_precision"),
        "routing_acc": routing_ok(item, state),
        "retrieval_recall": retrieval_recall(item, state),
        "abstention_acc": (1.0 if abstained else 0.0) if must else None,
        "false_abstain": None if must else (1.0 if abstained else 0.0),
        **citation_rules(state),
        **verification_stats(state),
        "verifier_judge_agree": verifier_judge_agree(state, j.get("judge_claims") or {}),
        "revisions": state.get("revisions", 0),
        "latency_s": summary["latency_s"],
        "total_tokens": summary["input_tokens"] + summary["output_tokens"],
        "cost_usd": summary["cost_usd"],
        "web_searches": summary["web_searches"],
        "n_evidence": len(state.get("evidence", [])),
        "judge_cost_usd": round(sum(u.get("cost_usd", 0) for u in judge_usage), 5),
        "answer": state.get("answer", ""),
    }


def mean(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def aggregate(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    agg = {k: mean(ok, k) for k in QUALITY + VERIFY + OPS}
    agg["total_cost_usd"] = round(sum(r["cost_usd"] for r in ok), 4)
    agg["judge_cost_usd"] = round(sum(r["judge_cost_usd"] for r in ok), 4)
    agg["n"] = len(ok)
    agg["errors"] = len(rows) - len(ok)
    return agg


def write_version_report(name: str, rows: list[dict]) -> Path:
    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / f"eval_{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    agg = aggregate(rows)
    lines = [f"# 평가 결과: {name}", "", f"- 문항 수: {agg['n']} (오류 {agg['errors']})",
             f"- 파이프라인 비용 합계: ${agg['total_cost_usd']} / 채점(judge) 비용: ${agg['judge_cost_usd']}", "",
             "| 지표 | 평균 |", "|---|---|"]
    lines += [f"| {LABELS[k]} (`{k}`) | {agg[k]} |" for k in QUALITY + VERIFY + OPS]
    lines += ["", "## 문항별", "",
              "| id | 유형 | 경로 | 정답성 | 인용 정밀도 | 검색 | 거절 | 수정 | 지연 | 비용 | run_id |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['id']} | 오류: {r['error'][:80]} |||||||||{r['run_id']} |")
            continue
        refusal = r["abstention_acc"] if r["abstention_acc"] is not None else r["false_abstain"]
        lines.append(f"| {r['id']} | {r['type']} | {r['route']} | {r['correctness']} | {r['citation_precision']} | "
                     f"{r['retrieval_recall']} | {refusal} | {r['revisions']} | {r['latency_s']} | {r['cost_usd']} | "
                     f"{r['run_id']} |")
    path = REPORTS / f"eval_{name}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def load_rows(name: str) -> list[dict]:
    path = REPORTS / f"eval_{name}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def compare(*names: str, out: str = "comparison.md") -> Path:
    """첫 결과를 기준으로 나머지 결과의 차이를 적는다."""
    aggs = {v: aggregate(load_rows(v)) for v in names}
    base = names[0]
    head = "| 지표 | " + " | ".join(names) + " |"
    sep = "|---|" + "---|" * len(names)
    lines = [f"# 실험 비교 (기준: {base})", "", head, sep]
    for k in QUALITY + VERIFY + OPS + ["total_cost_usd"]:
        cells = []
        b = aggs[base].get(k)
        for v in names:
            x = aggs[v].get(k)
            if v == base or x is None or b is None:
                cells.append("-" if x is None else str(x))
            else:
                d = round(x - b, 3)
                cells.append(f"{x} ({d:+})")
        lines.append(f"| {LABELS[k]} | " + " | ".join(cells) + " |")
    path = REPORTS / out
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--version", choices=list(VERSIONS))
    p.add_argument("--compare", nargs="+", metavar="NAME")
    p.add_argument("--out", default="comparison.md")
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--suffix", default="", help="결과 이름 접미사 (예: _r2 → reports/eval_base_r2.*)")
    args = p.parse_args()

    if args.compare:
        print(compare(*args.compare, out=args.out).read_text(encoding="utf-8"))
        return 0
    if not args.version:
        p.error("--version 또는 --compare가 필요합니다")

    name = args.version + args.suffix
    items = load_dataset(args.limit, args.ids)
    print(f"{name}: {len(items)}문항 평가 시작 (동시 {args.workers})", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda it: evaluate_item(it, args.version, name), items))
    for r in rows:
        status = r.get("error") or f"route={r['route']} correct={r['correctness']} cite_p={r['citation_precision']}"
        print(f"  {r['id']}: {status}")
    path = write_version_report(name, rows)
    print(path.read_text(encoding="utf-8").split("## 문항별")[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
