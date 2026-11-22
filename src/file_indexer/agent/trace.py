from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler

from file_indexer.config import TRACE_RESULT_MAX_CHARS
from file_indexer.core.result import ErrorCode, describe_exc
from file_indexer.core.store import utc_now
from file_indexer.agent.tools import parse_tool_output

INVALID_TOOL_MESSAGE = "is not a valid tool"


def _truncate(text: str, limit: int = TRACE_RESULT_MAX_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"…（已截斷，原長 {len(text)} 字元）"


def _content_text(output: Any) -> str:
    content = getattr(output, "content", output)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


class Tracer:
    def __init__(self, path: Path):
        self.path = path
        self._fh = path.open("a", encoding="utf-8")
        self.step = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.tool_errors = 0
        self._t0 = time.monotonic()

    def write(self, event: str, **fields: Any) -> None:
        record = {"event": event, **fields}
        self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def run_start(self, run_id: str, goal: str, model: str, num_ctx: int, max_steps: int) -> None:
        self._t0 = time.monotonic()
        self.write("run_start", run_id=run_id, ts=utc_now(), goal=goal, model=model, num_ctx=num_ctx, max_steps=max_steps)

    def record_tool(self, name: str, args: Any, output_text: str, latency_ms: int | None, exc: BaseException | None = None) -> None:
        if exc is not None:
            ok, code, result = False, ErrorCode.IO_ERROR, describe_exc(exc)
        else:
            parsed = parse_tool_output(output_text)
            if parsed is None:
                ok, code = False, ErrorCode.INVALID_ARGUMENT
            else:
                ok = bool(parsed["ok"])
                code = None if ok else (parsed.get("error") or {}).get("code")
            result = output_text
        self.tool_calls += 1
        if not ok:
            self.tool_errors += 1
        self.write(
            "tool_call",
            step=self.step,
            ts=utc_now(),
            name=name,
            args=args,
            ok=ok,
            error_code=code,
            latency_ms=latency_ms,
            result=_truncate(result),
        )

    def run_end(self, status: str, final_answer: str | None) -> None:
        self.write(
            "run_end",
            ts=utc_now(),
            status=status,
            duration_ms=int((time.monotonic() - self._t0) * 1000),
            llm_calls=self.llm_calls,
            tool_calls=self.tool_calls,
            tool_errors=self.tool_errors,
            final_answer=final_answer,
        )

    def close(self) -> None:
        self._fh.close()


class TraceCallbackHandler(BaseCallbackHandler):
    raise_error = False

    def __init__(self, tracer: Tracer, tool_names: list[str]):
        self.tracer = tracer
        self.tool_names = set(tool_names)
        self._llm_start: dict[UUID, float] = {}
        self._tools: dict[UUID, tuple[str, Any, float]] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs: Any) -> None:
        self.tracer.step += 1
        self._llm_start[run_id] = time.monotonic()

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        start = self._llm_start.pop(run_id, None)
        latency = int((time.monotonic() - start) * 1000) if start else None
        message = None
        try:
            message = response.generations[0][0].message
        except (AttributeError, IndexError):
            pass
        usage = getattr(message, "usage_metadata", None) or {}
        tool_calls = [{"name": tc.get("name"), "args": tc.get("args")} for tc in (getattr(message, "tool_calls", None) or [])]
        self.tracer.llm_calls += 1
        self.tracer.write(
            "llm_call",
            step=self.tracer.step,
            ts=utc_now(),
            latency_ms=latency,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            content=getattr(message, "content", None),
            tool_calls=tool_calls,
        )
        # 不存在的工具不會進到 tool callback（框架直接回錯誤訊息），所以在這裡記錄
        for tc in tool_calls:
            if tc["name"] not in self.tool_names:
                self.tracer.record_tool(
                    tc["name"],
                    tc["args"],
                    f"Error: {tc['name']} {INVALID_TOOL_MESSAGE}, try one of [{', '.join(sorted(self.tool_names))}].",
                    latency_ms=None,
                )

    def on_tool_start(self, serialized, input_str, *, run_id: UUID, inputs=None, **kwargs: Any) -> None:
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        args: Any = inputs if inputs is not None else input_str
        self._tools[run_id] = (name, args, time.monotonic())

    def on_tool_end(self, output, *, run_id: UUID, **kwargs: Any) -> None:
        name, args, start = self._tools.pop(run_id, ("unknown", None, time.monotonic()))
        self.tracer.record_tool(name, args, _content_text(output), int((time.monotonic() - start) * 1000))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        name, args, start = self._tools.pop(run_id, ("unknown", None, time.monotonic()))
        self.tracer.record_tool(name, args, "", int((time.monotonic() - start) * 1000), exc=error)
