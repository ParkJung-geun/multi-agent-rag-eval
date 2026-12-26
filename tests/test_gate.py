"""회귀 게이트 판정 테스트 (API 없음)."""
from eval.gate import calibrate, evaluate


def row(i, correct=0.9, cite=0.9, route=1.0, abst=None, cost=0.05, latency=30.0, invalid=0):
    return {"id": f"d{i:02d}", "correctness": correct, "citation_precision": cite, "routing_acc": route,
            "abstention_acc": abst, "cost_usd": cost, "latency_s": latency, "invalid_citations": invalid}


def rows(n=8, **kw):
    out = [row(i, **kw) for i in range(n)]
    out[0]["abstention_acc"] = 1.0  # 답불가 문항 하나
    return out


def checks(result):
    return {c["metric"]: c["passed"] for c in result["checks"]}


def test_same_results_pass():
    r = rows()
    assert evaluate(r, r)["passed"]


def test_correctness_drop_fails():
    r = evaluate(rows(), rows(correct=0.8))
    assert not r["passed"] and checks(r)["correctness"] is False and checks(r)["citation_precision"] is True


def test_cost_increase_over_20_percent_fails():
    assert checks(evaluate(rows(cost=0.05), rows(cost=0.065)))["cost_usd"] is False


def test_invalid_citation_absolute_limit():
    assert checks(evaluate(rows(), rows(invalid=1)))["invalid_citations"] is False


def test_errors_fail_gate():
    cand = rows()
    cand[3] = {"id": cand[3]["id"], "error": "boom"}
    assert checks(evaluate(rows(), cand))["error_rate"] is False


def test_only_common_questions_are_compared():
    base = rows(n=6)
    cand = rows(n=8)
    r = evaluate(base, cand)
    assert r["n"] == 6 and r["only_in_candidate"] == ["d06", "d07"]


def test_too_few_questions_fails():
    assert checks(evaluate(rows(n=3), rows(n=3)))["questions"] is False


def test_calibrate_widens_thresholds_to_twice_the_noise():
    a, b = rows(correct=0.90, cost=0.05), rows(correct=0.80, cost=0.06)  # 같은 버전 두 실행
    th, noise = calibrate(a, b)
    assert noise["correctness"] == 0.1 and th.max_drop["correctness"] == 0.2
    assert th.max_increase_ratio["cost_usd"] == 0.4
    assert th.max_drop["citation_precision"] == 0.05  # 잡음이 작으면 기본값 유지
    # 보정 전에는 실패하던 0.15 하락이 보정 후에는 잡음 범위로 통과
    cand = rows(correct=0.75)
    assert checks(evaluate(a, cand))["correctness"] is False
    assert checks(evaluate(a, cand, th))["correctness"] is True
