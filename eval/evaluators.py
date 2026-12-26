"""정량 평가 지표.

- citation_rate / invalid_citations: 규칙 기반 (LLM 없음)
- coverage / faithfulness: Sonnet 5.6 LLM-as-judge
"""
from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app import config
from app.llm import call_parsed

CITE_RE = re.compile(r"\[(\d+)\]")
SOURCE_HEADINGS = ("출처", "참고", "sources", "references")


def body_paragraphs(report: str) -> list[str]:
    """제목·출처 섹션·빈 줄을 뺀 본문 문단."""
    paras: list[str] = []
    in_sources = False
    for block in re.split(r"\n\s*\n", report):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        rest: list[str] = []
        for line in lines:
            if line.lstrip().startswith("#"):
                title = line.lstrip("# ").strip().lower()
                in_sources = any(h in title for h in SOURCE_HEADINGS)
                continue
            if line.strip() in ("---", "***"):
                continue
            rest.append(line)
        if in_sources or not rest:
            continue
        text = "\n".join(rest).strip()
        if len(text) >= 30:  # 아주 짧은 줄(표 머리글 등)은 문단으로 보지 않는다
            paras.append(text)
    return paras


def citation_metrics(report: str, n_sources: int) -> dict:
    paras = body_paragraphs(report)
    cited = 0
    invalid = 0
    for p in paras:
        nums = [int(n) for n in CITE_RE.findall(p)]
        valid = [n for n in nums if 1 <= n <= n_sources]
        invalid += len(nums) - len(valid)
        if valid:
            cited += 1
    return {
        "citation_rate": round(cited / len(paras), 3) if paras else 0.0,
        "invalid_citations": invalid,
        "paragraphs": len(paras),
    }


class PointCheck(BaseModel):
    point: str
    covered: bool


class Judgement(BaseModel):
    key_points: list[PointCheck] = Field(description="핵심 포인트마다 리포트가 다뤘는지 여부")
    claims_total: int = Field(description="리포트 본문의 사실 주장 개수")
    claims_supported: int = Field(description="그중 조사 노트로 뒷받침되는 주장 개수")
    unsupported_examples: list[str] = Field(description="뒷받침되지 않는 주장 예시 최대 3개")


JUDGE_SYSTEM = """당신은 리서치 리포트 채점자입니다. 공정하고 엄격하게 채점하세요.
1) key_points: 주어진 핵심 포인트마다, 리포트가 그 내용을 실질적으로 다루면 covered=true. 단어만 스치듯 나오면 false.
2) faithfulness: 리포트 본문에서 검증 가능한 사실 주장(수치, 날짜, 사건, 인과 주장)을 세고,
   그중 조사 노트에 근거가 있는 주장의 수를 세세요. 일반 상식 수준의 정의는 근거가 있는 것으로 봅니다."""


def judge(question: str, key_points: list[str], notes: str, report: str) -> tuple[dict, list[dict]]:
    user = (f"질문: {question}\n\n## 핵심 포인트\n" + "\n".join(f"- {k}" for k in key_points)
            + f"\n\n## 조사 노트\n{notes}\n\n## 리포트\n{report}")
    j, usage = call_parsed("judge", config.JUDGE, JUDGE_SYSTEM, user, Judgement)
    covered = sum(1 for k in j.key_points if k.covered)
    total = max(len(key_points), 1)
    faith = j.claims_supported / j.claims_total if j.claims_total else 1.0
    return {
        "coverage": round(min(covered, total) / total, 3),
        "faithfulness": round(min(faith, 1.0), 3),
        "missed_points": [k.point for k in j.key_points if not k.covered],
        "unsupported_examples": j.unsupported_examples,
    }, usage


FAILURE_MARKERS = ("한도", "찾지 못했")  # 일부 내용만 "확인되지 않음"이라고 쓴 정상 노트는 세지 않는다


def failed_notes(notes: list[dict]) -> int:
    """Researcher가 '검색 실패'라고 쓴 노트 수 (규칙 기반 휴리스틱: 요약 첫 200자에 실패 표현이 있으면 실패로 본다)."""
    return sum(1 for n in notes if any(m in n.get("summary", "")[:200] for m in FAILURE_MARKERS))
