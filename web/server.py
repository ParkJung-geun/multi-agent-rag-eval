"""도로교통 AI 상담 웹 서비스: 로컬(uvicorn)과 버셀에서 같은 코드를 쓴다."""
from __future__ import annotations

import contextvars
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
if not os.getenv("VERCEL"):
    load_dotenv(ROOT / ".env.local")  # `vercel env pull`의 Gateway 토큰 (로컬에서 OpenAI를 부를 때)

from app import access, gateway  # noqa: E402
from app.config import HAIKU, LLAMA, OPENAI, SONNET  # noqa: E402
from app.tracing import load_trace  # noqa: E402

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "60"))
# 서버 인스턴스별 집계라 정확한 상한은 아니다. 실제 지출 상한은 API 콘솔에서 건다.
_used: dict[str, int] = {}

MODELS = {"sonnet": ("Claude Sonnet 5.6", SONNET), "haiku": ("Claude Haiku 5.5", HAIKU),
          "llama": ("Llama 3.1 8B", LLAMA), "gpt": ("OpenAI GPT-5 mini", OPENAI)}
PROMPTS = {"v2": "근거 인용 규칙", "v1": "단순 지시"}
VERSION_OF = {("v2", True): "base", ("v2", False): "no_verify",
              ("v1", True): "prompt_v1", ("v1", False): "prompt_v1_no_verify"}


def available() -> list[str]:
    """OpenAI 모델은 AI Gateway를 쓸 수 있을 때만 (배포판, 또는 로컬에 Gateway 토큰이 있을 때)."""
    has_gateway = gateway.enabled() or bool(os.getenv("VERCEL_OIDC_TOKEN") or os.getenv("AI_GATEWAY_API_KEY"))
    return [k for k in MODELS if k != "gpt" or has_gateway]


def _spend(n: int) -> None:
    day = time.strftime("%Y-%m-%d")
    if _used.get(day, 0) + n > DAILY_LIMIT:
        raise HTTPException(429, "오늘 질문 상한에 도달했습니다. 내일 다시 이용해 주세요.")
    _used[day] = _used.get(day, 0) + n


class Who(BaseModel):
    grade: int = Field(default=access.PUBLIC, ge=1, le=3)
    code: str = Field(default="", max_length=64)

    def check(self) -> None:
        if not access.grade_allowed(self.grade, self.code):
            raise HTTPException(403, "접근 코드가 맞지 않습니다.")


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(max_length=4000)


class ChatIn(Who):
    question: str = Field(min_length=1, max_length=500)
    history: list[Turn] = Field(default_factory=list, max_length=12)
    models: list[str] = Field(default_factory=lambda: ["sonnet"], min_length=1, max_length=3)
    prompt: str = Field(default="v2", pattern="^v[12]$")
    verify: bool = True


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


def _evals() -> list[dict]:
    out = []
    for name in ("base", "base_r2", "prompt_v1", "ans_haiku", "ans_llama", "no_verify"):
        p = ROOT / "reports" / f"eval_{name}.jsonl"
        if not p.exists():
            continue
        rows = [r for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if "error" not in r]
        means = {}
        for k in ("correctness", "citation_precision", "routing_acc", "retrieval_recall", "latency_s", "cost_usd"):
            vals = [r[k] for r in rows if r.get(k) is not None]
            means[k] = round(sum(vals) / len(vals), 4) if vals else None
        out.append({"name": name, "n": len(rows), **means})
    return out


@app.get("/api/meta")
def meta():
    return {"models": [{"key": k, "label": MODELS[k][0]} for k in available()], "prompts": PROMPTS,
            "grades": access.USER_GRADES, "evals": _evals(), "daily_limit": DAILY_LIMIT}


@app.post("/api/docs")
def docs(who: Who):
    """내 등급으로 검색할 수 있는 문서 목록. 등급 밖 문서는 이름도 알려 주지 않는다."""
    who.check()
    names = sorted(p.name for p in (ROOT / "rag" / "data").glob("*"))
    return [{"name": n, "level": access.DOC_GRADES[access.doc_level(n)]}
            for n in names if access.doc_level(n) <= who.grade]


def _result(state: dict, tracer, key: str) -> dict:
    spans = [r for r in load_trace(tracer.path) if r["type"] == "span"]
    t0 = min((s["start"] for s in spans), default=0)
    keys = ("kind", "name", "model", "duration_s", "input_tokens", "output_tokens", "cost_usd")
    return {
        "model": key, "label": MODELS[key][0], "run_id": tracer.run_id, "route": state.get("route"),
        "answer": state.get("answer"), "claims": state.get("claims", []), "evidence": state.get("evidence", []),
        "verdicts": state.get("verdicts", []), "revisions": state.get("revisions", 0), "summary": tracer.summary(),
        "spans": [{"start_s": round(s["start"] - t0, 2), "error": bool(s.get("error")), **{k: s.get(k) for k in keys}}
                  for s in sorted(spans, key=lambda s: s["start"])],
    }


@app.post("/api/chat")
def ask(body: ChatIn, request: Request):
    """분류·검색은 한 번만 하고, 같은 근거로 선택한 모델마다 답변과 교차 검증을 한다."""
    from app.graph import run

    body.check()
    models = [m for m in dict.fromkeys(body.models) if m in available()]
    if not models:
        raise HTTPException(400, "답변 모델을 선택해 주세요.")
    gateway.request_token.set(request.headers.get("x-vercel-oidc-token"))
    _spend(len(models))
    question = body.question
    if body.history:
        past = "\n".join(f"{'사용자' if t.role == 'user' else '상담원'}: {t.content[:300]}" for t in body.history[-4:])
        question = f"(이전 대화)\n{past}\n(현재 질문)\n{body.question}"
    version = VERSION_OF[(body.prompt, body.verify)]

    def one(key: str, reuse: dict | None = None):
        state, tracer = run(question, version=version, grade=body.grade,
                            answer_model=MODELS[key][1], reuse=reuse)
        return state, _result(state, tracer, key)

    def safe(key: str, reuse: dict):
        try:
            return one(key, reuse)[1]
        except Exception as e:  # noqa: BLE001 - 한 모델이 실패해도 나머지는 보여 준다
            print(f"chat {key} 실패: {e!r}")
            return {"model": key, "label": MODELS[key][0], "error": "이 모델은 답변을 만들지 못했습니다."}

    try:
        state, first = one(models[0])
    except Exception as e:  # noqa: BLE001 - 내부 오류 내용은 밖에 보내지 않는다
        print(f"chat 실패: {e!r}")
        raise HTTPException(502, "답변을 만들지 못했습니다. 잠시 뒤 다시 시도해 주세요.") from e
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(contextvars.copy_context().run, safe, m, state) for m in models[1:]]
        return {"results": [first, *[j.result() for j in jobs]]}
