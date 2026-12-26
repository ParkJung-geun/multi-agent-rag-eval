"""Claude 호출 헬퍼. 모든 호출은 여기서 트레이스 span을 남긴다."""
from __future__ import annotations

import os
import time
from typing import Any, Type, TypeVar

import anthropic
from pydantic import BaseModel, ValidationError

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
