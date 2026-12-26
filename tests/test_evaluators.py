"""규칙 지표 테스트 (API 없음)."""
from eval.evaluators import citation_rules, retrieval_recall, routing_ok, verification_stats, verifier_judge_agree

EV = [{"id": "D1", "kind": "doc", "source": "a.txt", "title": "a", "text": "x"},
      {"id": "W1", "kind": "web", "source": "https://w", "title": "w", "text": "y"}]


def test_citation_rules_counts_invalid_ids_in_text_and_claims():
    state = {"evidence": EV, "answer": "가 [D1]. 나 [D9].",
             "claims": [{"text": "가", "evidence_ids": ["D1"]}, {"text": "나", "evidence_ids": ["D9"]},
                        {"text": "다", "evidence_ids": []}]}
    r = citation_rules(state)
    assert r["claims_cited_rate"] == 0.333 and r["invalid_citations"] == 1 and r["n_claims"] == 3


def test_retrieval_recall_and_routing():
    item = {"gold_docs": ["a.txt"], "routes": ["docs", "both"]}
    assert retrieval_recall(item, {"evidence": EV}) == 1.0
    assert retrieval_recall({"gold_docs": ["b.txt"]}, {"evidence": EV}) == 0.0
    assert retrieval_recall({"gold_docs": []}, {"evidence": EV}) is None
    assert routing_ok(item, {"route": "web"}) == 0.0


def test_verification_stats_and_judge_agreement():
    first = {"llama": {"0": {"supported": True}, "1": {"supported": False}},
             "haiku": {"0": {"supported": True}, "1": {"supported": True}},
             "final": {"0": {"supported": True}, "1": {"supported": False}}, "disputed": [1], "errors": {}}
    last = {**first, "final": {"0": {"supported": True}, "1": {"supported": True}}}
    state = {"verdicts": [first, last]}
    s = verification_stats(state)
    assert s["llama_haiku_agree"] == 0.5 and s["disputed_rate"] == 0.5 and s["final_unsupported_rate"] == 0.0
    assert verifier_judge_agree(state, {0: True, 1: False}) == 0.5


def test_corrupt_changes_one_number_and_score():
    import random
    from eval.verifier_bench import corrupt, score
    rng = random.Random(1)
    bad = corrupt("횡단중 사고 13,777건, 사망 423명", rng)
    assert bad and bad != "횡단중 사고 13,777건, 사망 423명"
    assert corrupt("숫자 없는 주장", rng) is None
    res = [{"labels": [True, False, False], "llama": {"pred": [True, False, True]}, "haiku": {"pred": [True, True, False]}}]
    s = score([{**r, "llama": {**r["llama"], "cost": 0}, "haiku": {**r["haiku"], "cost": 0.001}} for r in res])
    assert s["llama"]["catch_rate"] == 0.5 and s["haiku"]["catch_rate"] == 0.5
    assert s["either"]["catch_rate"] == 1.0 and s["either"]["false_alarm_rate"] == 0.0
