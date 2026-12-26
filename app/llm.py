"""Claude 호출 헬퍼. 모든 호출은 여기서 트레이스 span을 남긴다."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from typing import Any, Type, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

from . import gateway
from .config import FALLBACK_BETA, FALLBACK_MODELS, AgentConfig, cost_usd
from .tracing import record_span

T = TypeVar("T", bound=BaseModel)

_client: Any = None


class LLMError(RuntimeError):
    """사용할 수 없는 응답(거절, 잘림, 스키마 실패 등)."""


def get_client():
    global _client
    if _client is None:
        client = anthropic.Anthropic(max_retries=3)
        if os.getenv("LANGSMITH_API_KEY") and os.getenv("LANGSMITH_TRACING", "").lower() == "true":
            from langsmith.wrappers import wrap_anthropic  # 선택 의존성

            client = wrap_anthropic(client)
        _client = client
    return _client


def set_client(client) -> None:
    """테스트에서 가짜 클라이언트를 주입할 때 쓴다."""
    global _client
    _client = client


def _request_kwargs(cfg: AgentConfig) -> dict:
    kwargs: dict = {
        "model": cfg.model,
        "max_tokens": cfg.max_tokens,
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": cfg.effort},
    }
    if cfg.model in FALLBACK_MODELS:
        kwargs["betas"] = [FALLBACK_BETA]
        kwargs["fallbacks"] = "default"
    return kwargs


def _usage(resp) -> tuple[int, int, int]:
    u = resp.usage
    searches = 0
    stu = getattr(u, "server_tool_use", None)
    if stu is not None:
        searches = getattr(stu, "web_search_requests", 0) or 0
    return u.input_tokens or 0, u.output_tokens or 0, searches


def tool_errors(resp) -> list[str]:
    """서버 도구 오류는 예외가 아니라 결과 블록 안의 오류 객체로 온다."""
    errors = []
    for b in getattr(resp, "content", []) or []:
        if getattr(b, "type", "").endswith("_tool_result") and not isinstance(getattr(b, "content", None), list):
            code = getattr(b.content, "error_code", None)
            if code:
                errors.append(code)
    return errors


def _record(agent: str, cfg: AgentConfig, start: float, resp, error: str | None = None) -> dict:
    if resp is None:
        record_span("llm", agent, start, time.time(), model=cfg.model, error=error)
        return {}
    i, o, s = _usage(resp)
    served = getattr(resp, "model", cfg.model)
    usage = {
        "model": cfg.model, "served_model": served, "input_tokens": i, "output_tokens": o,
        "web_searches": s, "cost_usd": round(cost_usd(cfg.model, i, o, s), 6),
    }
    record_span("llm", agent, start, time.time(), stop_reason=resp.stop_reason, error=error,
                effort=cfg.effort, output=text_of(resp), tool_errors=tool_errors(resp), **usage)
    return usage


def text_of(resp) -> str:
    return "\n".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()


def _check_stop(resp, allowed=("end_turn",)) -> None:
    if resp.stop_reason == "refusal":
        details = getattr(resp, "stop_details", None)
        raise LLMError(f"모델이 응답을 거절했습니다: {getattr(details, 'category', None)}")
    if resp.stop_reason not in allowed:
        raise LLMError(f"사용할 수 없는 응답 (stop_reason={resp.stop_reason})")


def call_text(agent: str, cfg: AgentConfig, system: str, messages: list[dict],
              tools: list[dict] | None = None, max_continuations: int = 3):
    """텍스트 응답을 받는다. 서버 도구(웹 검색)가 pause_turn을 내면 이어서 요청한다.

    반환: (최종 응답, 이번 호출들의 usage 리스트, 누적 content 블록)
    """
    client = get_client()
    msgs = list(messages)
    usages: list[dict] = []
    blocks: list = []
    for _ in range(max_continuations + 1):
        start = time.time()
        kwargs = _request_kwargs(cfg)
        if tools:
            kwargs["tools"] = tools
        try:
            resp = client.beta.messages.create(system=system, messages=msgs, **kwargs)
        except anthropic.APIError as e:
            _record(agent, cfg, start, None, error=repr(e))
            raise
        usages.append(_record(agent, cfg, start, resp))
        blocks.extend(resp.content)
        if resp.stop_reason == "pause_turn":
            msgs = msgs + [{"role": "assistant", "content": resp.content}]
            continue
        _check_stop(resp)
        return resp, usages, blocks
    raise LLMError("pause_turn이 너무 많이 반복되었습니다")


def call_parsed(agent: str, cfg: AgentConfig, system: str, user: str, schema: Type[T],
                retries: int = 1) -> tuple[T, list[dict]]:
    """구조화 출력(Pydantic)을 받는다. 스키마 실패는 한 번 다시 시도한다."""
    client = get_client()
    usages: list[dict] = []
    last_error = ""
    for _ in range(retries + 1):
        start = time.time()
        try:
            resp = client.beta.messages.parse(
                system=system, messages=[{"role": "user", "content": user}],
                output_format=schema, **_request_kwargs(cfg),
            )
        except ValidationError as e:  # 잘린 JSON
            _record(agent, cfg, start, None, error=repr(e))
            last_error = repr(e)
            continue
        except anthropic.APIError as e:
            _record(agent, cfg, start, None, error=repr(e))
            raise
        usages.append(_record(agent, cfg, start, resp))
        if resp.stop_reason == "schema_enforcement_failed":
            last_error = "schema_enforcement_failed"
            continue
        _check_stop(resp)
        if resp.parsed_output is None:
            last_error = "빈 응답"
            continue
        return resp.parsed_output, usages
    raise LLMError(f"{agent}: 구조화 출력을 받지 못했습니다 ({last_error})")


def call_tools(agent: str, cfg: AgentConfig, system: str, user: str, tools: list[dict],
               handler, max_rounds: int = 3):
    """사용자 정의 도구(Tool Calling) 루프. 모델이 tool_use를 내면 handler(name, input)로 실행해 돌려준다.

    handler는 tool_result에 넣을 문자열을 반환한다. 라운드 상한에 닿으면 도구 없이 마무리 답변을 받는다.
    반환: (최종 응답, usage 리스트, 도구 호출 기록 [(name, input)])
    """
    client = get_client()
    msgs: list[dict] = [{"role": "user", "content": user}]
    usages: list[dict] = []
    calls: list[tuple[str, dict]] = []
    for round_no in range(max_rounds + 1):
        start = time.time()
        kwargs = _request_kwargs(cfg)
        if round_no < max_rounds:
            kwargs["tools"] = tools
        else:  # 상한: 이전 tool_use 기록을 이해하도록 도구 정의는 남기되 더 부르지 못하게 한다
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {"type": "none"}
        try:
            resp = client.beta.messages.create(system=system, messages=msgs, **kwargs)
        except anthropic.APIError as e:
            _record(agent, cfg, start, None, error=repr(e))
            raise
        usages.append(_record(agent, cfg, start, resp))
        if resp.stop_reason != "tool_use":
            _check_stop(resp)
            return resp, usages, calls
        results = []
        for b in resp.content:
            if getattr(b, "type", None) == "tool_use":
                calls.append((b.name, dict(b.input)))
                t0 = time.time()
                try:
                    out, is_error = handler(b.name, dict(b.input)), False
                except Exception as e:  # noqa: BLE001 - 도구 오류는 모델에게 알린다
                    out, is_error = f"도구 오류: {e}", True
                record_span("tool", b.name, t0, time.time(), input=dict(b.input), output=out, error=is_error or None)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_error})
        msgs = msgs + [{"role": "assistant", "content": resp.content}, {"role": "user", "content": results}]
    raise LLMError(f"{agent}: 도구 루프가 끝나지 않았습니다")


# ---------------- 로컬 Llama (Ollama) ----------------

# 로컬 모델은 한 번에 1건만 처리한다. 대기 시간이 타임아웃과 지연 측정에 섞이지 않게 줄을 세운다.
_OLLAMA_LOCK = threading.Lock()
OLLAMA_MAX_OUTPUT = 1500  # JSON 스키마 강제 중 반복 생성에 빠져도 여기서 끊는다


def _ollama_schema(schema: Type[BaseModel]) -> dict:
    """선택 항목인 설명(reason) 칸을 뺀다. Llama 3.1 8B가 이 칸에서 특수 공백을 끝없이 반복했다."""
    js = schema.model_json_schema()
    for node in [js, *js.get("$defs", {}).values()]:
        if "reason" not in node.get("required", []):
            node.get("properties", {}).pop("reason", None)
    return js


def call_ollama(agent: str, cfg: AgentConfig, system: str, user: str, schema: Type[T],
                retries: int = 1, timeout: float = 300) -> tuple[T, list[dict]]:
    """Ollama /api/chat에 JSON 스키마(format)를 주어 구조화 출력을 받는다."""
    import httpx

    from .config import OLLAMA_URL

    if gateway.enabled() or cfg.model == gateway.OPENAI:  # OpenAI는 로컬에서도 Gateway로만 부른다
        return _call_gateway(agent, cfg, system, user, schema, retries)
    usages: list[dict] = []
    last_error = ""
    for _ in range(retries + 1):
        try:
            with _OLLAMA_LOCK:
                start = time.time()
                r = httpx.post(f"{OLLAMA_URL}/api/chat", timeout=timeout, json={
                    "model": cfg.model, "stream": False, "format": _ollama_schema(schema),
                    "options": {"temperature": 0, "num_ctx": 16384,
                                "num_predict": min(cfg.max_tokens, OLLAMA_MAX_OUTPUT)},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                })
            r.raise_for_status()
            data = r.json()
        except (httpx.HTTPError, ValueError) as e:
            record_span("llm", agent, start, time.time(), model=cfg.model, error=repr(e))
            raise LLMError(f"{agent}: Ollama 호출 실패 ({e!r}). Ollama 앱이 켜져 있는지 확인하세요") from e
        content = data.get("message", {}).get("content", "")
        usage = {"model": cfg.model, "served_model": cfg.model,
                 "input_tokens": data.get("prompt_eval_count", 0) or 0,
                 "output_tokens": data.get("eval_count", 0) or 0, "web_searches": 0, "cost_usd": 0.0}
        try:
            parsed = schema.model_validate_json(content)
            error = None
        except ValidationError as e:
            parsed, error = None, f"schema: {e.errors()[:2]}"
        record_span("llm", agent, start, time.time(), stop_reason=data.get("done_reason"), error=error,
                    effort="-", output=content, tool_errors=[], **usage)
        usages.append(usage)
        if parsed is not None:
            return parsed, usages
        last_error = error or ""
    raise LLMError(f"{agent}: Llama 구조화 출력을 받지 못했습니다 ({last_error})")


def _call_gateway(agent: str, cfg: AgentConfig, system: str, user: str, schema: Type[T],
                        retries: int) -> tuple[T, list[dict]]:
    """배포판: Llama 3.1 8B(같은 모델)와 OpenAI를 AI Gateway로 부른다."""
    model = cfg.model if cfg.model == gateway.OPENAI else gateway.LLAMA
    js = _ollama_schema(schema)
    system = f"{system}\n\n다음 JSON 스키마를 따르는 JSON만 출력하세요:\n{json.dumps(js, ensure_ascii=False)}"
    usages: list[dict] = []
    last_error = ""
    for _ in range(retries + 1):
        start = time.time()
        try:
            content, i, o = gateway.chat(model, [{"role": "system", "content": system},
                                                         {"role": "user", "content": user}],
                                         max_tokens=4000 if model == gateway.OPENAI else OLLAMA_MAX_OUTPUT)
        except Exception as e:  # noqa: BLE001
            record_span("llm", agent, start, time.time(), model=model, error=repr(e))
            raise LLMError(f"{agent}: AI Gateway 호출 실패 ({e!r})") from e
        pin, pout = gateway.PRICES[model]
        usage = {"model": model, "served_model": model, "input_tokens": i, "output_tokens": o,
                 "web_searches": 0, "cost_usd": round(i / 1e6 * pin + o / 1e6 * pout, 6)}
        body = content[content.find("{"):content.rfind("}") + 1]
        if "verdicts" in schema.model_fields and '"verdicts"' not in body:
            body = '{"verdicts": [' + ",".join(re.findall(r'\{[^{}]*"claim_index"[^{}]*\}', body)) + "]}"
        try:
            parsed = schema.model_validate_json(body)
            error = None
        except ValidationError as e:
            parsed, error = None, f"schema: {e.errors()[:2]}"
        record_span("llm", agent, start, time.time(), error=error, effort="-", output=content, tool_errors=[], **usage)
        usages.append(usage)
        if parsed is not None:
            return parsed, usages
        last_error = error or ""
    # 답변 작성은 형식이 깨져도 글을 받는다. 주장은 노드가 문장에서 뽑아 교차 검증한다.
    if "answer" in schema.model_fields and content.strip() and "{" not in content:
        return schema(answer=content.strip()), usages
    raise LLMError(f"{agent}: 구조화 출력을 받지 못했습니다 ({last_error})")


def call_structured(agent: str, cfg: AgentConfig, system: str, user: str, schema: Type[T]) -> tuple[T, list[dict]]:
    """모델 종류(Claude / 로컬 Llama)에 따라 구조화 출력 호출을 나눈다."""
    if cfg.local:
        return call_ollama(agent, cfg, system, user, schema)
    return call_parsed(agent, cfg, system, user, schema)
