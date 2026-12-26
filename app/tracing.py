"""로컬 JSONL 트레이싱.

한 번의 그래프 실행(run)마다 traces/<run_id>.jsonl 파일을 만들고,
노드 span과 그 안의 LLM 호출 span을 한 줄씩 기록한다.
"""
from __future__ import annotations

import contextvars
import functools
import json
import os
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable

# 버셀 함수는 /tmp만 쓸 수 있다
TRACE_DIR = Path(os.getenv("TRACE_DIR") or ("/tmp/traces" if os.getenv("VERCEL") else Path(__file__).resolve().parent.parent / "traces"))

_current_run: contextvars.ContextVar["Tracer | None"] = contextvars.ContextVar("run", default=None)
_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar("span", default=None)


def _preview(value: Any, limit: int = 400) -> Any:
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "…"
    if isinstance(value, dict):
        return {k: _preview(v, limit) for k, v in value.items()}
    if isinstance(value, list):
        return [_preview(v, limit) for v in value[:10]]
    return value


class Tracer:
    def __init__(self, run_id: str | None = None, trace_dir: Path | None = None, meta: dict | None = None):
        trace_dir = trace_dir or TRACE_DIR
        self.run_id = run_id or time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        trace_dir.mkdir(parents=True, exist_ok=True)
        self.path = trace_dir / f"{self.run_id}.jsonl"
        self.spans: list[dict] = []
        self._token = None
        self.write({"type": "run_start", "run_id": self.run_id, "ts": time.time(), "meta": meta or {}})

    def write(self, record: dict) -> None:
        if record.get("type") == "span":
            self.spans.append(record)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def __enter__(self) -> "Tracer":
        self._token = _current_run.set(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.write({
            "type": "run_end", "run_id": self.run_id, "ts": time.time(),
            "error": None if exc is None else repr(exc),
            "summary": self.summary(),
        })
        _current_run.reset(self._token)

    def summary(self) -> dict:
        llm = [s for s in self.spans if s["kind"] == "llm"]
        nodes = [s for s in self.spans if s["kind"] == "node"]
        start = min((s["start"] for s in self.spans), default=0)
        end = max((s["end"] for s in self.spans), default=0)
        return {
            "latency_s": round(end - start, 2),
            "llm_calls": len(llm),
            "input_tokens": sum(s.get("input_tokens", 0) for s in llm),
            "output_tokens": sum(s.get("output_tokens", 0) for s in llm),
            "web_searches": sum(s.get("web_searches", 0) for s in llm),
            "tool_errors": sum(len(s.get("tool_errors") or []) for s in llm),
            "cost_usd": round(sum(s.get("cost_usd", 0.0) for s in llm), 5),
            "nodes": [n["name"] for n in nodes],
        }


def current_tracer() -> Tracer | None:
    return _current_run.get()


def record_span(kind: str, name: str, start: float, end: float, **fields) -> None:
    tracer = current_tracer()
    if tracer is None:
        return
    tracer.write({
        "type": "span", "kind": kind, "name": name,
        "span_id": uuid.uuid4().hex[:8], "parent_id": _current_span.get(),
        "start": start, "end": end, "duration_s": round(end - start, 3),
        **{k: _preview(v) for k, v in fields.items()},
    })


def trace_node(name: str) -> Callable:
    """LangGraph 노드 함수를 span으로 감싼다."""

    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(state, *args, **kwargs):
            span_id = uuid.uuid4().hex[:8]
            token = _current_span.set(span_id)
            start = time.time()
            error = None
            output: dict = {}
            try:
                output = fn(state, *args, **kwargs)
                return output
            except Exception as e:  # noqa: BLE001 - 기록 후 다시 던진다
                error = "".join(traceback.format_exception_only(type(e), e)).strip()
                raise
            finally:
                _current_span.reset(token)
                tracer = current_tracer()
                if tracer is not None:
                    tracer.write({
                        "type": "span", "kind": "node", "name": name, "span_id": span_id,
                        "parent_id": None, "start": start, "end": time.time(),
                        "duration_s": round(time.time() - start, 3),
                        "output": _preview({k: v for k, v in (output or {}).items() if k != "usage"}),
                        "error": error,
                    })

        return wrapper

    return deco


def load_trace(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def list_traces(trace_dir: Path | None = None) -> list[Path]:
    trace_dir = trace_dir or TRACE_DIR
    return sorted(trace_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
