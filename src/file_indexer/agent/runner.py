from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from file_indexer.agent.llm import build_llm
from file_indexer.agent.prompts import SYSTEM_PROMPT
from file_indexer.agent.tools import build_tools, tool_names
from file_indexer.agent.trace import TraceCallbackHandler, Tracer
from file_indexer.config import Config
from file_indexer.core.result import OpError, describe_exc
from file_indexer.core.store import Store, new_run_id
from file_indexer.core.workspace import Workspace

STATUS_COMPLETED = "completed"
STATUS_MAX_STEPS = "max_steps"
STATUS_ERROR = "error"


@dataclass
class RunOutcome:
    run_id: str
    status: str
    final_answer: str | None
    moves: int
    trace_path: Path | None
    error: str | None = None


def recursion_limit(max_steps: int) -> int:
    """LangGraph 的一輪工具呼叫佔兩個 step，再加上最後一次回覆。"""
    return 2 * max_steps + 1


def _final_text(messages: list[Any]) -> str | None:
    if not messages:
        return None
    content = getattr(messages[-1], "content", None)
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content


def _explain_error(exc: BaseException, cfg: Config) -> str:
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if "connect" in lowered or "refused" in lowered or "timed out" in lowered:
        return (
            f"連不上 Ollama（{cfg.ollama_base_url}）：{text}\n"
            "排除建議：確認 host 上的 Ollama 正在執行（systemctl status ollama），且容器以 --network=host 啟動。"
        )
    if "not found" in lowered and cfg.ollama_model.split(":")[0] in lowered:
        return f"找不到模型 {cfg.ollama_model}：{text}\n排除建議：在 host 執行 ollama pull {cfg.ollama_model}。"
    return f"執行失敗：{text}"


def count_moves(store: Store, run_id: str) -> int:
    return sum(1 for e in store.pending_ops(run_id) if e.get("op") == "move")


def run_agent(cfg: Config, goal: str, model: Any = None) -> RunOutcome:
    """model 為 None 時依設定建立 ChatOllama；測試時可注入替身。"""
    ws = Workspace(cfg.workspace)
    store = Store(ws)
    run_id = new_run_id()
    try:
        tracer = Tracer(store.trace_path(run_id))
    except (OpError, OSError) as exc:
        # 狀態目錄不可寫時無法留下 trace；run 不開始，也不搬動任何檔案
        reason = ws.redact(describe_exc(exc))
        error = f"無法建立 trace 檔，run 未開始：{reason}。請確認工作區可寫入（可先執行 check）"
        return RunOutcome(run_id, STATUS_ERROR, None, 0, None, error)
    tracer.run_start(run_id, goal, cfg.ollama_model, cfg.num_ctx, cfg.max_steps)

    status, final_answer, error = STATUS_ERROR, None, None
    try:
        store.rebuild_index()
        llm = model if model is not None else build_llm(cfg)
        tools = build_tools(ws, store, run_id, cfg)
        agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)
        handler = TraceCallbackHandler(tracer, tool_names())
        result = agent.invoke(
            {"messages": [{"role": "user", "content": goal}]},
            config={"recursion_limit": recursion_limit(cfg.max_steps), "callbacks": [handler]},
        )
        final_answer = _final_text(result.get("messages", []))
        status = STATUS_COMPLETED
    except GraphRecursionError:
        status = STATUS_MAX_STEPS
        error = (
            f"超過步數上限（{cfg.max_steps} 輪工具呼叫），已停止。已完成的搬移保留，"
            f"可用 undo --run {run_id} 還原。"
        )
    except OpError as exc:
        error = f"[{exc.code}] {exc.message}"
    except Exception as exc:  # noqa: BLE001 - 連線失敗、模型不存在等都在這裡轉成 error
        error = _explain_error(exc, cfg)
    finally:
        tracer.run_end(status, final_answer)
        tracer.close()

    try:
        moves = count_moves(store, run_id)
    except OpError:
        moves = 0
    return RunOutcome(run_id, status, final_answer, moves, tracer.path, error)
