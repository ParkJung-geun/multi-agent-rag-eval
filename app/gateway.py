"""Vercel AI Gateway 호출 (배포판의 Llama·OpenAI·임베딩). 로컬에서는 Ollama와 e5를 쓴다."""
from __future__ import annotations

import contextvars
import os
import time

import httpx

BASE = "https://ai-gateway.vercel.sh/v1"
LLAMA = "meta/llama-3.1-8b"
OPENAI = "openai/gpt-5-mini"
EMBED = "google/text-multilingual-embedding-002"  # 무료 등급에서 되고 한국어를 지원한다
# 1M 토큰당 달러 (input, output)
PRICES = {LLAMA: (0.22, 0.22), OPENAI: (0.25, 2.00)}

# 버셀 함수는 OIDC 토큰을 요청 헤더(x-vercel-oidc-token)로 준다.
request_token: contextvars.ContextVar[str | None] = contextvars.ContextVar("oidc", default=None)


def enabled() -> bool:
    """버셀에서 돌 때만 참. LLM_BACKEND=gateway로 로컬에서도 켤 수 있다."""
    return bool(os.getenv("VERCEL")) or os.getenv("LLM_BACKEND") == "gateway"


def token() -> str:
    t = request_token.get() or os.getenv("AI_GATEWAY_API_KEY") or os.getenv("VERCEL_OIDC_TOKEN")
    if not t:
        raise RuntimeError("AI Gateway 토큰이 없습니다 (`vercel env pull` 또는 AI_GATEWAY_API_KEY)")
    return t


def _post(path: str, body: dict, timeout: float = 120) -> dict:
    for wait in (5, 15, 30, 60, None):  # 무료 등급은 요청 속도 제한(429)이 있다
        r = httpx.post(f"{BASE}{path}", headers={"Authorization": f"Bearer {token()}"}, json=body, timeout=timeout)
        if r.status_code != 429 or wait is None:
            break
        time.sleep(wait)
    r.raise_for_status()
    return r.json()


def chat(model: str, messages: list[dict], max_tokens: int = 1500, schema: dict | None = None) -> tuple[str, int, int]:
    """(답변 텍스트, 입력 토큰, 출력 토큰). schema를 주면 JSON 스키마 출력을 요청한다."""
    body: dict = {"model": model, "messages": messages, "max_tokens": max_tokens}
    if schema is not None:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}
    if model == LLAMA:
        body["temperature"] = 0
    d = _post("/chat/completions", body)
    u = d.get("usage", {})
    return d["choices"][0]["message"]["content"] or "", u.get("prompt_tokens", 0), u.get("completion_tokens", 0)


def embed(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 30):  # Google 임베딩은 요청당 토큰 상한이 있다
        out += [x["embedding"] for x in _post("/embeddings", {"model": EMBED, "input": texts[i:i + 30]})["data"]]
    return out
