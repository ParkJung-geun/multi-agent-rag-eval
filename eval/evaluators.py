"""평가 지표. 규칙 지표는 LLM 없이 계산하고, 정답성·인용 정밀도는 Sonnet judge가 채점한다."""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.config import JUDGE
from app.llm import call_parsed
from app.nodes import claims_with_evidence

CITE_RE = re.compile(r"\[([DW]\d+)\]")


# ---------------- 규칙 지표 ----------------

def routing_ok(item: dict, state: dict) -> float:
    return 1.0 if state.get("route") in item["routes"] else 0.0


def retrieval_recall(item: dict, state: dict) -> float | None:
    """정답 문서가 있는 문항에서, 검색된 문서 청크 중 정답 문서가 하나라도 있으면 1."""
    gold = set(item.get("gold_docs") or [])
    if not gold:
        return None
    got = {e["source"] for e in state.get("evidence", []) if e["kind"] == "doc"}
    return 1.0 if got & gold else 0.0


def citation_rules(state: dict) -> dict:
    ids = {e["id"] for e in state.get("evidence", [])}
    claims = state.get("claims", [])
    cited = [c for c in claims if any(eid in ids for eid in c["evidence_ids"])]
    used = set(CITE_RE.findall(state.get("answer", ""))) | {eid for c in claims for eid in c["evidence_ids"]}
    return {
        "claims_cited_rate": round(len(cited) / len(claims), 3) if claims else None,
        "invalid_citations": len(used - ids),
        "n_claims": len(claims),
    }


def verification_stats(state: dict) -> dict:
    """첫 검증 라운드에서 Llama·Haiku 판정 일치율, 판정자에게 간 비율, 최종 근거 없음 비율."""
    rounds = state.get("verdicts") or []
    if not rounds or not rounds[0].get("final"):
        return {"llama_haiku_agree": None, "disputed_rate": None, "final_unsupported_rate": None,
                "verifier_errors": 0}
    first, last = rounds[0], rounds[-1]
    n = len(first["final"])
    pairs = [(first["llama"].get(i) or first["llama"].get(str(i)), first["haiku"].get(i) or first["haiku"].get(str(i)))
             for i in range(n)]
    both = [(a, b) for a, b in pairs if a and b]
    agree = sum(1 for a, b in both if a["supported"] == b["supported"])
    final_last = last["final"]
    unsup = sum(1 for v in final_last.values() if not v["supported"])
    return {
        "llama_haiku_agree": round(agree / len(both), 3) if both else None,
        "disputed_rate": round(len(first["disputed"]) / n, 3) if n else None,
        "final_unsupported_rate": round(unsup / len(final_last), 3) if final_last else None,
        "verifier_errors": sum(len(r.get("errors") or {}) for r in rounds),
    }


# ---------------- LLM judge ----------------

class ClaimJudgement(BaseModel):
    claim_index: int
    supported: bool


class Judgement(BaseModel):
    correctness: float = Field(description="0, 0.5, 1 중 하나")
    correctness_reason: str
    abstained: bool = Field(description="답변이 '답할 수 없다'고 했는가")
    claims: list[ClaimJudgement] = Field(default_factory=list)


JUDGE_SYSTEM = """당신은 RAG 답변 채점자입니다. 한국어로 판단하세요.
1. correctness: 답변을 정답과 비교합니다. 핵심 수치·이름이 모두 맞으면 1, 일부만 맞으면 0.5, 틀리거나 답하지 않았으면 0.
   정답이 '답할 수 없음'이면, 답변이 추측 없이 답할 수 없다고 했을 때 1, 수치를 지어냈으면 0.
   표기 차이(쉼표, 단위, '번' 유무)는 무시합니다.
2. abstained: 답변이 근거 부족으로 답할 수 없다고 했으면 true.
3. claims: 각 주장이 '그 주장에 붙은 근거'로 실제 뒷받침되는지 claim_index마다 판정합니다. 근거가 없거나 내용이 다르면 false."""


def judge(item: dict, state: dict) -> tuple[dict, list[dict]]:
    user = (f"## 질문\n{item['question']}\n\n## 정답\n{item['gold_answer']}\n\n## 답변\n{state.get('answer', '')}\n\n"
            f"## 주장과 붙은 근거\n{claims_with_evidence(state) or '(주장 없음)'}")
    j, usage = call_parsed("judge", JUDGE, JUDGE_SYSTEM, user, Judgement)
    n = len(state.get("claims", []))
    per = {c.claim_index: c.supported for c in j.claims if 0 <= c.claim_index < n}
    precision = round(sum(per.values()) / len(per), 3) if per else None
    return {"correctness": min(max(j.correctness, 0.0), 1.0), "correctness_reason": j.correctness_reason,
            "judge_abstained": j.abstained, "citation_precision": precision, "judge_claims": per}, usage


def verifier_judge_agree(state: dict, judge_claims: dict) -> float | None:
    """파이프라인의 최종 교차 검증 판정이 독립 judge(Sonnet)의 판정과 얼마나 일치하는가."""
    rounds = state.get("verdicts") or []
    if not rounds or not judge_claims:
        return None
    final = rounds[-1].get("final") or {}
    pairs = [(final.get(i) or final.get(str(i)), s) for i, s in judge_claims.items()]
    pairs = [(f["supported"], s) for f, s in pairs if f]
    return round(sum(1 for a, b in pairs if a == b) / len(pairs), 3) if pairs else None
