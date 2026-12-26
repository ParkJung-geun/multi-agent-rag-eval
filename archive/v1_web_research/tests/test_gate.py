"""회귀 게이트 판정 테스트 (API 없음)."""
from eval.gate import evaluate


def row(i, coverage=0.9, faith=1.0, cite=0.9, cost=0.3, latency=80.0, invalid=0, failed=0, notes=5):
    return {"id": f"q{i:02d}", "coverage": coverage, "faithfulness": faith, "citation_rate": cite,
            "cost_usd": cost, "latency_s": latency, "invalid_citations": invalid,
            "failed_notes": failed, "n_notes": notes}


def checks(result):
    return {c["metric"]: c["passed"] for c in result["checks"]}


def test_same_results_pass():
    rows = [row(i) for i in range(6)]
    assert evaluate(rows, rows)["passed"]


def test_coverage_drop_fails():
    base = [row(i) for i in range(6)]
    cand = [row(i, coverage=0.8) for i in range(6)]
    r = evaluate(base, cand)
    assert not r["passed"] and checks(r)["coverage"] is False


def test_cost_increase_over_20_percent_fails():
    base = [row(i, cost=0.30) for i in range(6)]
    cand = [row(i, cost=0.37) for i in range(6)]
    r = evaluate(base, cand)
    assert checks(r)["cost_usd"] is False and checks(r)["coverage"] is True


def test_failed_note_rate_absolute_limit():
    base = [row(i) for i in range(6)]
    cand = [row(i, failed=2) for i in range(6)]  # 12/30 = 0.4
    assert checks(evaluate(base, cand))["failed_note_rate"] is False


def test_only_common_questions_are_compared():
    base = [row(i) for i in range(6)]
    cand = [row(i) for i in range(12)] + []
    cand[8]["coverage"] = 0.0  # 기준에 없는 문항은 비교에서 빠진다
    r = evaluate(base, cand)
    assert r["passed"] and r["n"] == 6 and "q08" in r["only_in_candidate"]


def test_candidate_error_fails_and_small_sample_fails():
    base = [row(i) for i in range(6)]
    cand = [row(i) for i in range(5)] + [{"id": "q05", "error": "boom"}]
    assert checks(evaluate(base, cand))["error_rate"] is False
    assert checks(evaluate(base[:3], cand[:3]))["questions"] is False
