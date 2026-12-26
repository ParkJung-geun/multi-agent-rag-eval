"""회귀 게이트: 후보 버전이 기준 버전보다 나빠졌으면 실패(exit 1)한다.

    python -m eval.gate --baseline v3_1 --candidate v4
    python -m eval.gate --baseline v4 --candidate v4_12q     # 같은 버전 재실행 편차 확인

API를 호출하지 않는다. reports/eval_<이름>.jsonl에 저장된 평가 결과만 읽는다.
두 결과에 공통으로 있는 문항만 짝지어 비교한다.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"


@dataclass(frozen=True)
class Thresholds:
    # 품질: 후보 평균이 기준 평균보다 이만큼 넘게 떨어지면 실패
    max_drop: dict
    # 운영: 후보 평균이 기준 평균의 (1 + 비율)을 넘으면 실패
    max_increase_ratio: dict
    # 절대 기준: 후보 값이 이 값을 넘으면 실패
    max_abs: dict
    min_questions: int = 5


DEFAULT = Thresholds(
    max_drop={"coverage": 0.05, "faithfulness": 0.02, "citation_rate": 0.05},
    max_increase_ratio={"cost_usd": 0.20, "latency_s": 0.30},
    max_abs={"error_rate": 0.0, "invalid_citations": 0.5, "failed_note_rate": 0.10},
)


def load(name: str) -> list[dict]:
    path = REPORTS / f"eval_{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} 가 없습니다. 먼저 python -m eval.run_eval --version ... 로 평가를 실행하세요.")
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _failed_note_rate(rows: list[dict]) -> float | None:
    notes = sum(r.get("n_notes", 0) for r in rows)
    if not notes or any("failed_notes" not in r for r in rows):
        return None
    return sum(r["failed_notes"] for r in rows) / notes


def evaluate(baseline: list[dict], candidate: list[dict], th: Thresholds = DEFAULT) -> dict:
    """게이트 판정. 반환: {"passed": bool, "checks": [...], "n": 공통 문항 수, ...}"""
    b_ok = {r["id"]: r for r in baseline if "error" not in r}
    c_all = {r["id"]: r for r in candidate}
    common = sorted(set(b_ok) & set(c_all))
    c_errors = [i for i in common if "error" in c_all[i]]
    pairs_b = [b_ok[i] for i in common if i not in c_errors]
    pairs_c = [c_all[i] for i in common if i not in c_errors]

    checks: list[dict] = []

    def add(name: str, kind: str, base, cand, limit, ok: bool, note: str = "") -> None:
        checks.append({"metric": name, "kind": kind, "baseline": base, "candidate": cand,
                       "limit": limit, "passed": ok, "note": note})

    add("questions", "표본", None, len(common), f">= {th.min_questions}", len(common) >= th.min_questions,
        "공통 문항 수")
    add("error_rate", "절대", None, round(len(c_errors) / len(common), 3) if common else None,
        f"<= {th.max_abs['error_rate']}", (len(c_errors) / len(common) if common else 1) <= th.max_abs["error_rate"])

    for k, drop in th.max_drop.items():
        b, c = _mean(pairs_b, k), _mean(pairs_c, k)
        if b is None or c is None:
            add(k, "품질", b, c, f"하락 <= {drop}", False, "값 없음")
            continue
        add(k, "품질", round(b, 3), round(c, 3), f"하락 <= {drop}", c >= b - drop, f"{c - b:+.3f}")

    for k, ratio in th.max_increase_ratio.items():
        b, c = _mean(pairs_b, k), _mean(pairs_c, k)
        if b is None or c is None or b == 0:
            add(k, "운영", b, c, f"증가 <= {ratio:.0%}", False, "값 없음")
            continue
        change = c / b - 1
        add(k, "운영", round(b, 4), round(c, 4), f"증가 <= {ratio:.0%}", change <= ratio, f"{change:+.1%}")

    inv = _mean(pairs_c, "invalid_citations")
    add("invalid_citations", "절대", None, None if inv is None else round(inv, 3),
        f"<= {th.max_abs['invalid_citations']}", inv is not None and inv <= th.max_abs["invalid_citations"])
    fnr = _failed_note_rate(pairs_c)
    add("failed_note_rate", "절대", None, None if fnr is None else round(fnr, 3),
        f"<= {th.max_abs['failed_note_rate']}", fnr is not None and fnr <= th.max_abs["failed_note_rate"],
        "검색 실패 노트 비율")

    return {"passed": all(c["passed"] for c in checks), "checks": checks, "n": len(common),
            "only_in_baseline": sorted(set(b_ok) - set(c_all)), "only_in_candidate": sorted(set(c_all) - set(b_ok))}


def render(base_name: str, cand_name: str, result: dict) -> str:
    verdict = "✅ 통과" if result["passed"] else "❌ 실패"
    lines = [f"# 회귀 게이트: {base_name} → {cand_name}  {verdict}", "",
             f"공통 문항 {result['n']}개로 짝지어 비교했습니다.", "",
             "| 검사 | 종류 | 기준 | 후보 | 조건 | 변화 | 결과 |", "|---|---|---|---|---|---|---|"]
    for c in result["checks"]:
        lines.append(f"| {c['metric']} | {c['kind']} | {'' if c['baseline'] is None else c['baseline']} | "
                     f"{'' if c['candidate'] is None else c['candidate']} | {c['limit']} | {c['note']} | "
                     f"{'통과' if c['passed'] else '**실패**'} |")
    if result["only_in_candidate"]:
        lines += ["", f"후보에만 있는 문항(비교 제외): {', '.join(result['only_in_candidate'])}"]
    if result["only_in_baseline"]:
        lines += ["", f"기준에만 있는 문항(비교 제외): {', '.join(result['only_in_baseline'])}"]
    return "\n".join(lines) + "\n"


def main() -> int:
    p = argparse.ArgumentParser(description="평가 결과로 회귀 여부를 판정한다 (API 호출 없음)")
    p.add_argument("--baseline", required=True, help="기준 결과 이름 (reports/eval_<이름>.jsonl)")
    p.add_argument("--candidate", required=True, help="후보 결과 이름")
    args = p.parse_args()

    result = evaluate(load(args.baseline), load(args.candidate))
    text = render(args.baseline, args.candidate, result)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"gate_{args.baseline}_vs_{args.candidate}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
