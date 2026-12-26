"""교차 검증자 벤치마크: 일부러 틀린 주장을 심어 Llama·Haiku가 잡아내는지 잰다.

base 실행에서 최종 검증을 통과한 '숫자가 있는 주장'을 골라, 숫자 하나를 바꾼 오류 주장을 만든다.
원래 주장(정답: 통과)과 오류 주장(정답: 실패)을 섞어 두 검증자에게 똑같이 보낸다.

    python -m eval.verifier_bench --source base
"""
from __future__ import annotations

import argparse
import contextvars
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from app.config import VERIFIER_CLAUDE, VERIFIER_LOCAL  # noqa: E402
from app.nodes import _run_verifier, claims_with_evidence  # noqa: E402
from app.tracing import Tracer  # noqa: E402

REPORTS = ROOT / "reports"
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


def corrupt(text: str, rng: random.Random) -> str | None:
    """주장의 숫자 하나를 그럴듯하게 다른 값으로 바꾼다. 숫자가 없으면 None."""
    nums = [m for m in NUM_RE.finditer(text) if len(m.group().replace(",", "")) >= 2]
    if not nums:
        return None
    m = rng.choice(nums)
    raw = m.group()
    value = float(raw.replace(",", ""))
    new = value * rng.choice([0.7, 0.8, 1.2, 1.3]) + rng.choice([1, 3, 7])
    if "." in raw:
        new_s = f"{new:.1f}"
    else:
        new_s = f"{int(new):,}" if "," in raw else str(int(new))
    if new_s == raw:
        return None
    return text[:m.start()] + new_s + text[m.end():]


def build_cases(source: str, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    rows = [json.loads(l) for l in (REPORTS / f"eval_{source}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cases = []
    for r in rows:
        if "error" in r:
            continue
        state = json.loads((ROOT / "traces" / f"{r['run_id']}.state.json").read_text(encoding="utf-8"))
        final = (state.get("verdicts") or [{}])[-1].get("final") or {}
        claims, labels = [], []
        for i, c in enumerate(state.get("claims", [])):
            f = final.get(str(i)) or final.get(i)
            if not (f and f["supported"]):
                continue
            bad = corrupt(c["text"], rng)
            if bad is None:
                continue
            claims += [c, {"text": bad, "evidence_ids": c["evidence_ids"]}]
            labels += [True, False]
        if claims:
            order = list(range(len(claims)))
            rng.shuffle(order)
            cases.append({"id": r["id"], "question": state["question"], "evidence": state["evidence"],
                          "claims": [claims[k] for k in order], "labels": [labels[k] for k in order]})
    return cases


def run_case(case: dict) -> dict:
    user = f"## 질문\n{case['question']}\n\n## 판정할 주장\n{claims_with_evidence(case)}"
    n = len(case["claims"])
    out = {}
    for name, cfg in (("llama", VERIFIER_LOCAL), ("haiku", VERIFIER_CLAUDE)):
        verdicts, usage, err = _run_verifier(name, cfg, user, n)
        out[name] = {"pred": [None if verdicts.get(i) is None else verdicts[i]["supported"] for i in range(n)],
                     "error": err, "cost": sum(u.get("cost_usd", 0) for u in usage)}
    return {"id": case["id"], "labels": case["labels"], **out}


def score(results: list[dict]) -> dict:
    stats = {}
    for name in ("llama", "haiku", "either"):
        caught = missed = false_alarm = kept = none = 0
        for r in results:
            for i, label in enumerate(r["labels"]):
                if name == "either":
                    a, b = r["llama"]["pred"][i], r["haiku"]["pred"][i]
                    pred = None if a is None and b is None else not ((a is False) or (b is False))
                else:
                    pred = r[name]["pred"][i]
                if pred is None:
                    none += 1
                    continue
                if label:
                    kept += pred is True
                    false_alarm += pred is False
                else:
                    caught += pred is False
                    missed += pred is True
        stats[name] = {
            "catch_rate": round(caught / (caught + missed), 3) if caught + missed else None,
            "false_alarm_rate": round(false_alarm / (false_alarm + kept), 3) if false_alarm + kept else None,
            "no_verdict": none,
        }
    stats["n_cases"] = len(results)
    stats["n_planted"] = sum(r["labels"].count(False) for r in results)
    stats["haiku_cost_usd"] = round(sum(r["haiku"]["cost"] for r in results), 4)
    return stats


def render(source: str, stats: dict) -> str:
    names = {"llama": "Llama 3.1 8B (로컬)", "haiku": "Claude Haiku 5.5", "either": "둘 중 하나라도 실패 판정 (교차 검증)"}
    lines = [f"# 교차 검증자 벤치마크 (출처: eval_{source})", "",
             f"- 문항 {stats['n_cases']}개, 심은 오류 주장 {stats['n_planted']}개 (원래 주장과 같은 수)",
             f"- Haiku 비용 ${stats['haiku_cost_usd']} / Llama 비용 $0", "",
             "| 검증자 | 오류 적발률 (높을수록 좋음) | 오탐률: 맞는 주장을 틀렸다고 함 (낮을수록 좋음) | 판정 누락 |",
             "|---|---|---|---|"]
    for k in ("llama", "haiku", "either"):
        s = stats[k]
        lines.append(f"| {names[k]} | {s['catch_rate']} | {s['false_alarm_rate']} | {s['no_verdict']} |")
    lines += ["", "> 파이프라인에서는 두 검증자가 엇갈리면 Sonnet이 최종 판정하므로, '둘 중 하나라도'는 Sonnet에게 넘어가는 비율의 상한입니다."]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="base")
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    cases = build_cases(args.source)
    print(f"{len(cases)}문항, 심은 오류 {sum(c['labels'].count(False) for c in cases)}개", flush=True)
    with Tracer(run_id=f"verifier-bench-{args.source}", meta={"kind": "verifier_bench"}):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(lambda c: contextvars.copy_context().run(run_case, c), cases))
    stats = score(results)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"verifier_bench_{args.source}.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")
    text = render(args.source, stats)
    (REPORTS / "verifier_bench.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
