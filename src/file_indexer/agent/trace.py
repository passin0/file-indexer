"""Run trace：runs/<run_id>.jsonl，一行一個事件，每寫一行就 flush。"""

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
# tools.py 的 _validation_handler 產生的訊息開頭（由 trace.py 比對既有文字，不改 tools.py）
VALIDATION_MESSAGE_PREFIX = "參數錯誤（"

# run_end 的 final_check 欄位
CHECK_OFF = "off"
CHECK_SKIPPED = "skipped"
CHECK_DONE = "done"
CHECK_MAX_STEPS = "max_steps"
CHECK_ERROR = "error"
CHECK_REPORT_ERROR = "report_error"


def _truncate(text: str, limit: int = TRACE_RESULT_MAX_CHARS) -> str:
    """超過上限時截斷並加註。"""
    return text if len(text) <= limit else text[:limit] + f"…（已截斷，原長 {len(text)} 字元）"


def is_arg_error(parsed: dict | None, output_text: str) -> bool:
    """參數 schema 驗證失敗，或呼叫了不存在的工具（「工具參數解析錯誤」）。

    正常的拒絕（例如檔案已在目標資料夾的 INVALID_ARGUMENT、隱藏路徑）不算。
    """
    if parsed is None:
        return INVALID_TOOL_MESSAGE in output_text
    error = parsed.get("error") or {}
    return error.get("code") == ErrorCode.INVALID_ARGUMENT and str(error.get("message", "")).startswith(VALIDATION_MESSAGE_PREFIX)


def _content_text(output: Any) -> str:
    """取出工具輸出的文字：ToolMessage 取 content，其餘轉成字串。"""
    content = getattr(output, "content", output)
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)


def _reasoning_fields(message: Any) -> dict[str, Any]:
    """回覆帶思考內容時寫出字元數與截斷後的內容；沒有時不寫出欄位（trace 與先前相同）。"""
    kwargs = getattr(message, "additional_kwargs", None) or {}
    reasoning = kwargs.get("reasoning_content")
    if not isinstance(reasoning, str) or not reasoning:
        return {}
    return {"reasoning_chars": len(reasoning), "reasoning": _truncate(reasoning)}


class Tracer:
    """寫入 trace 檔並累計 run_end 需要的計數。"""

    def __init__(self, path: Path):
        self.path = path
        self._fh = path.open("a", encoding="utf-8")
        self.step = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.tool_errors = 0
        # 每次工具呼叫的精簡紀錄，供任務結束前檢查計算 C3／C4
        self.records: list[dict[str, Any]] = []
        self._t0 = time.monotonic()
        # 規劃階段時為 "plan"，llm_call／tool_call 加上 phase 欄位；其他時候為 None（不寫出）
        self.phase: str | None = None
        self.last_output_tokens: int | None = None

    def write(self, event: str, **fields: Any) -> None:
        """寫一行事件並立即 flush。"""
        record = {"event": event, **fields}
        if self.phase is not None and event in ("llm_call", "tool_call"):
            record["phase"] = self.phase
        self._fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._fh.flush()

    def run_start(self, run_id: str, goal: str, model: str, num_ctx: int, max_steps: int) -> None:
        """寫入 run_start。"""
        self._t0 = time.monotonic()
        self.write("run_start", run_id=run_id, ts=utc_now(), goal=goal, model=model, num_ctx=num_ctx, max_steps=max_steps)

    def record_tool(
        self, name: str, args: Any, output_text: str, latency_ms: int | None, exc: BaseException | None = None, blocked: bool = False
    ) -> None:
        """依工具輸出寫入一筆 tool_call，並更新計數。blocked 為 loop guard 擋下的呼叫（只在為真時寫出欄位）。"""
        arg_error = False
        if exc is not None:
            ok, code, result = False, ErrorCode.IO_ERROR, describe_exc(exc)
        else:
            parsed = parse_tool_output(output_text)
            arg_error = is_arg_error(parsed, output_text)
            if parsed is None:
                ok, code = False, ErrorCode.INVALID_ARGUMENT
            else:
                ok = bool(parsed["ok"])
                code = None if ok else (parsed.get("error") or {}).get("code")
            result = output_text
        self.tool_calls += 1
        if not ok:
            self.tool_errors += 1
        self.records.append({"name": name, "args": args, "ok": ok, "error_code": code})
        extra = {"blocked": True} if blocked else {}
        self.write(
            "tool_call",
            step=self.step,
            ts=utc_now(),
            name=name,
            args=args,
            ok=ok,
            error_code=code,
            arg_error=arg_error,
            latency_ms=latency_ms,
            result=_truncate(result),
            **extra,
        )

    def final_check(self, report: dict[str, Any]) -> None:
        """寫入 final_check 事件；欄位與送給模型的檢查報告同名。"""
        self.write("final_check", step=self.step, ts=utc_now(), **report)

    def run_end(
        self,
        status: str,
        final_answer: str | None,
        final_check: str = CHECK_OFF,
        check_llm_calls: int = 0,
        check_tool_calls: int = 0,
        blocked_calls: int | None = None,
        plan: dict[str, Any] | None = None,
    ) -> None:
        """寫入 run_end；final_check 的值與 RunResult.final_check 相同。blocked_calls 只在 loop guard 開啟時寫出。"""
        extra = {} if blocked_calls is None else {"blocked_calls": blocked_calls}
        if plan is not None:  # plan_status、plan_llm_calls、plan_tool_calls，只在 planning on 時寫出
            extra.update(plan)
        self.write(
            "run_end",
            ts=utc_now(),
            status=status,
            duration_ms=int((time.monotonic() - self._t0) * 1000),
            llm_calls=self.llm_calls,
            tool_calls=self.tool_calls,
            tool_errors=self.tool_errors,
            final_check=final_check,
            check_llm_calls=check_llm_calls,
            check_tool_calls=check_tool_calls,
            final_answer=final_answer,
            **extra,
        )

    def close(self) -> None:
        """關閉檔案。"""
        self._fh.close()


class TraceCallbackHandler(BaseCallbackHandler):
    """把 LLM 與工具的事件寫進 Tracer。llm_call 與 tool_call 都由這裡寫入。"""

    raise_error = False

    def __init__(self, tracer: Tracer, tool_names: list[str]):
        self.tracer = tracer
        self.tool_names = set(tool_names)
        self._llm_start: dict[UUID, float] = {}
        self._tools: dict[UUID, tuple[str, Any, float]] = {}

    # ------------------------------------------------------------ LLM

    def on_chat_model_start(self, serialized, messages, *, run_id: UUID, **kwargs: Any) -> None:
        """模型開始：step 加 1 並記錄時間。"""
        self.tracer.step += 1
        self._llm_start[run_id] = time.monotonic()

    def on_llm_end(self, response, *, run_id: UUID, **kwargs: Any) -> None:
        """模型結束：寫入 llm_call；呼叫不存在的工具時另外寫一筆失敗的 tool_call。"""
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
        self.tracer.last_output_tokens = usage.get("output_tokens")
        self.tracer.write(
            "llm_call",
            step=self.tracer.step,
            ts=utc_now(),
            latency_ms=latency,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            content=getattr(message, "content", None),
            tool_calls=tool_calls,
            **_reasoning_fields(message),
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

    # ------------------------------------------------------------ tools

    def on_tool_start(self, serialized, input_str, *, run_id: UUID, inputs=None, **kwargs: Any) -> None:
        """工具開始：記錄名稱、參數與時間。"""
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        args: Any = inputs if inputs is not None else input_str
        self._tools[run_id] = (name, args, time.monotonic())

    def on_tool_end(self, output, *, run_id: UUID, **kwargs: Any) -> None:
        """工具結束：解析回傳的 ToolResult 並寫入 tool_call。"""
        name, args, start = self._tools.pop(run_id, ("unknown", None, time.monotonic()))
        self.tracer.record_tool(name, args, _content_text(output), int((time.monotonic() - start) * 1000))

    def on_tool_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        """工具以例外結束：記為 IO_ERROR。"""
        name, args, start = self._tools.pop(run_id, ("unknown", None, time.monotonic()))
        self.tracer.record_tool(name, args, "", int((time.monotonic() - start) * 1000), exc=error)
