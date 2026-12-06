"""Loop control。同一個工具、相同參數，失敗後又被呼叫時不執行，直接回 REPEATED_CALL。

規則：
1. 每個 run 一份失敗紀錄，鍵為（工具名稱，參數 JSON〔鍵排序〕）；參數不做任何正規化。
2. 工具回 ok: false（含參數驗證失敗）時加入失敗紀錄。
3. 呼叫前鍵已在失敗紀錄中 → 不執行，回 REPEATED_CALL，trace 記一筆 blocked 的 tool_call。
4. 變更操作（create_folder、move_file、undo_last_action）成功時清空失敗紀錄（工作區狀態已改變）。
5. 唯讀工具成功不清空。

以 LangChain agent middleware 實作，在工具執行前拿得到原始參數，參數驗證失敗也擋得到。
不存在的工具名稱不處理（由框架回錯誤，trace 已在 on_llm_end 記錄）。
"""

from __future__ import annotations

import json
import threading
from typing import Any, Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage

from file_indexer.agent.tools import parse_tool_output
from file_indexer.agent.trace import Tracer
from file_indexer.core.result import failure

REPEATED_CALL = "REPEATED_CALL"  # 只有 loop guard 會回這個代碼，所以不放進 core/result.py
MUTATING_TOOLS = frozenset({"create_folder", "move_file", "undo_last_action"})


def call_key(name: str, args: Any) -> tuple[str, str]:
    """失敗紀錄的鍵：工具名稱與參數 JSON（鍵排序）。不正規化參數。"""
    return name, json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)


def blocked_message(name: str, previous_code: str | None) -> str:
    """被擋下時回給模型的 ToolResult JSON。"""
    return failure(
        REPEATED_CALL,
        f"這個呼叫與先前失敗的呼叫（{name}，相同參數）完全一樣，沒有執行。"
        f"上次的錯誤：{previous_code or '未知'}。請改用不同的參數，或改做其他步驟。",
    ).to_json()


class LoopGuard(AgentMiddleware):
    """每個 run 一個實例；主階段與檢查階段共用（同一個 agent）。"""

    def __init__(self, tracer: Tracer, tool_names: list[str]):
        super().__init__()
        self.tracer = tracer
        self.tool_names = set(tool_names)
        self.blocked_calls = 0
        self._failed: dict[tuple[str, str], str | None] = {}
        self._lock = threading.Lock()  # ToolNode 會同時執行同一則訊息的多個呼叫

    def wrap_tool_call(self, request: Any, handler: Callable[[Any], Any]) -> Any:
        call = request.tool_call
        name, args = call.get("name"), call.get("args")
        if name not in self.tool_names:
            return handler(request)
        key = call_key(name, args)
        with self._lock:
            blocked = key in self._failed
            previous = self._failed.get(key)
            if blocked:
                self.blocked_calls += 1
        if blocked:
            content = blocked_message(name, previous)
            self.tracer.record_tool(name, args, content, latency_ms=0, blocked=True)
            return ToolMessage(content=content, tool_call_id=call.get("id"), name=name, status="error")

        response = handler(request)
        parsed = parse_tool_output(getattr(response, "content", ""))
        ok = bool(parsed and parsed.get("ok"))
        with self._lock:
            if ok:
                if name in MUTATING_TOOLS:
                    self._failed.clear()
            else:
                self._failed[key] = ((parsed or {}).get("error") or {}).get("code")
        return response
