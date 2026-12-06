"""建立 agent 並執行一次 run。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from file_indexer.agent.final_check import build_report, phase_counts, report_json
from file_indexer.agent.llm import build_llm
from file_indexer.agent.loop_guard import LoopGuard
from file_indexer.agent.planning import (
    PLAN_ERROR,
    PLAN_INVALID,
    PLAN_MAX_STEPS,
    PLAN_OK,
    READ_ONLY_TOOLS,
    extract_plan,
    plan_counts,
    plan_json,
)
from file_indexer.agent.prompts import PLANNING_PROMPT, SYSTEM_PROMPT, build_final_check_message, build_plan_message
from file_indexer.agent.tools import build_tools, tool_names
from file_indexer.agent.trace import (
    CHECK_DONE,
    CHECK_ERROR,
    CHECK_MAX_STEPS,
    CHECK_OFF,
    CHECK_REPORT_ERROR,
    CHECK_SKIPPED,
    TraceCallbackHandler,
    Tracer,
    _truncate,
)
from file_indexer.config import PLANNING_NUM_PREDICT, Config
from file_indexer.core.result import OpError, describe_exc
from file_indexer.core.store import Store, new_run_id
from file_indexer.core.workspace import Workspace

STATUS_COMPLETED = "completed"
STATUS_MAX_STEPS = "max_steps"
STATUS_ERROR = "error"


@dataclass
class RunOutcome:
    """一次 run 的結果，由 CLI 印出。"""

    run_id: str
    status: str
    final_answer: str | None
    moves: int
    trace_path: Path | None
    error: str | None = None
    # 任務結束前檢查：final_check 的值同 trace 的 run_end；
    # check_summary 供 CLI 印出檢查結果的段落；check_note 是 report_error 的原因
    final_check: str = CHECK_OFF
    check_summary: dict | None = None
    check_note: str | None = None


def recursion_limit(max_steps: int) -> int:
    """LangGraph 的一輪工具呼叫佔兩個 step，再加上最後一次回覆。"""
    return 2 * max_steps + 1


def _final_text(messages: list[Any]) -> str | None:
    """取出最後一則訊息的文字內容。"""
    if not messages:
        return None
    content = getattr(messages[-1], "content", None)
    if isinstance(content, list):
        content = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
    return content


def _explain_error(exc: BaseException, cfg: Config) -> str:
    """把常見例外轉成可理解的原因與排除建議。"""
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


def _check_after_failure(final_check: str) -> str:
    """run 以例外結束時的 final_check：主階段就失敗維持 skipped／off；已進入檢查階段後的未預期例外記為 error。"""
    return final_check if final_check in (CHECK_OFF, CHECK_SKIPPED) else CHECK_ERROR


def count_moves(store: Store, run_id: str) -> int:
    """回傳本次 run 中尚未被還原的搬移筆數。"""
    return sum(1 for e in store.pending_ops(run_id) if e.get("op") == "move")


def _on_off(value: bool) -> str:
    return "on" if value else "off"


def _plan_llm(cfg: Config, llm: Any, injected: bool) -> Any:
    """規劃階段的 LLM：PLANNING_REASONING=on 時另建 reasoning=True、num_predict=4096 的 ChatOllama；
    off 時與執行階段共用同一個。測試注入替身時一律共用替身。"""
    if cfg.planning_reasoning and not injected:
        return build_llm(cfg, reasoning=True, num_predict=PLANNING_NUM_PREDICT)
    return llm


def _plan_phase(llm: Any, tools: list[Any], tracer: Tracer, goal: str, cfg: Config) -> tuple[str, list[Any]]:
    """規劃階段：只綁定唯讀工具，回傳（plan_status, 執行階段的輸入訊息）。

    plan_status=ok 時：PLANNING_CONTEXT=plan_only 只送樣板訊息；continue 送規劃階段的完整對話＋樣板訊息。
    其他狀態只送使用者指令。

    例外（連線中斷等）不在這裡處理，由 run_agent 轉成 error（plan_status=error）。"""
    ro_tools = [t for t in tools if t.name in READ_ONLY_TOOLS]
    planner = create_agent(llm, ro_tools, system_prompt=PLANNING_PROMPT)  # llm：PLANNING_REASONING=on 時為規劃專用的 LLM
    handler = TraceCallbackHandler(tracer, list(READ_ONLY_TOOLS))  # 呼叫未綁定的工具時記為「不是有效工具」
    tracer.phase = "plan"
    try:
        result = planner.invoke(
            {"messages": [{"role": "user", "content": goal}]},
            config={"recursion_limit": recursion_limit(cfg.planning_max_steps), "callbacks": [handler]},
        )
    except GraphRecursionError:
        tracer.phase = None
        tracer.write("plan", step=tracer.step, plan_status=PLAN_MAX_STEPS, reason=f"規劃階段超過 {cfg.planning_max_steps} 輪工具呼叫", context=cfg.planning_context, reasoning=_on_off(cfg.planning_reasoning))
        return PLAN_MAX_STEPS, [{"role": "user", "content": goal}]
    tracer.phase = None
    text = _final_text(result.get("messages", []))
    plan, reason = extract_plan(text)
    if plan is None:
        tracer.write(
            "plan", step=tracer.step, plan_status=PLAN_INVALID, reason=reason,
            output_tokens=tracer.last_output_tokens, raw=_truncate(text or ""), context=cfg.planning_context, reasoning=_on_off(cfg.planning_reasoning),
        )
        return PLAN_INVALID, [{"role": "user", "content": goal}]
    # 計畫寫出完整內容、不截斷（評估的遵循度與涵蓋率由此計算）
    tracer.write(
        "plan", step=tracer.step, plan_status=PLAN_OK, reason="", **plan_counts(plan),
        output_tokens=tracer.last_output_tokens, context=cfg.planning_context, reasoning=_on_off(cfg.planning_reasoning), plan=plan,
    )
    message = {"role": "user", "content": build_plan_message(goal, plan_json(plan))}
    if cfg.planning_context == "continue":
        return PLAN_OK, list(result.get("messages", [])) + [message]
    return PLAN_OK, [message]


def run_agent(cfg: Config, goal: str, model: Any = None) -> RunOutcome:
    """執行一次整理；model 為 None 時依設定建立 ChatOllama（測試時可注入替身）。"""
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
    guard: LoopGuard | None = None
    final_check = CHECK_SKIPPED if cfg.final_check else CHECK_OFF  # 主階段沒有以 completed 結束時維持 skipped
    check_summary: dict | None = None
    check_note: str | None = None
    check_llm = check_tool = 0
    plan_info: dict | None = None  # planning on 時寫進 run_end
    try:
        store.rebuild_index()
        llm = model if model is not None else build_llm(cfg)
        tools = build_tools(ws, store, run_id, cfg)
        first_messages: list[Any] = [{"role": "user", "content": goal}]
        if cfg.planning:
            plan_info = {"plan_status": PLAN_ERROR, "plan_llm_calls": 0, "plan_tool_calls": 0}
            try:
                plan_info["plan_status"], first_messages = _plan_phase(_plan_llm(cfg, llm, model is not None), tools, tracer, goal, cfg)
            finally:
                tracer.phase = None
                plan_info["plan_llm_calls"], plan_info["plan_tool_calls"] = tracer.llm_calls, tracer.tool_calls
        guard = LoopGuard(tracer, tool_names()) if cfg.loop_guard else None
        extra = {"middleware": [guard]} if guard else {}  # off 時與沒有 loop guard 的版本呼叫完全相同
        agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT, **extra)
        handler = TraceCallbackHandler(tracer, tool_names())
        result = agent.invoke(
            {"messages": first_messages},
            config={"recursion_limit": recursion_limit(cfg.max_steps), "callbacks": [handler]},
        )
        final_answer = _final_text(result.get("messages", []))
        status = STATUS_COMPLETED
        if cfg.final_check:
            # 檢查階段：主階段以 completed 結束才執行，每次 run 最多一次
            final_check = CHECK_REPORT_ERROR
            try:
                report, boundary = build_report(ws, store, run_id, tracer.records)
            except (OpError, OSError, ValueError) as exc:
                check_note = f"檢查報告計算失敗：{ws.redact(describe_exc(exc))}。主階段的結果不受影響"
            else:
                tracer.final_check(report)
                check_summary = {"index_rebuild": report["index_rebuild"], "main_moves": len(report["moves"])}
                llm_before, tool_before = tracer.llm_calls, tracer.tool_calls
                message = build_final_check_message(goal, report_json(report))
                try:
                    result = agent.invoke(
                        {"messages": list(result.get("messages", [])) + [{"role": "user", "content": message}]},
                        config={"recursion_limit": recursion_limit(cfg.final_check_max_steps), "callbacks": [handler]},
                    )
                    final_answer = _final_text(result.get("messages", []))
                    final_check = CHECK_DONE
                except GraphRecursionError:
                    final_check, status = CHECK_MAX_STEPS, STATUS_MAX_STEPS
                    error = (
                        f"檢查階段未完成（超過 {cfg.final_check_max_steps} 輪工具呼叫）。"
                        f"兩個階段已完成的搬移保留，可用 undo --run {run_id} 還原。"
                    )
                except Exception as exc:  # noqa: BLE001 - 檢查階段中途斷線等，與主階段同樣轉成 error
                    final_check, status = CHECK_ERROR, STATUS_ERROR
                    error = _explain_error(exc, cfg)
                check_llm, check_tool = tracer.llm_calls - llm_before, tracer.tool_calls - tool_before
                try:
                    check_summary.update(phase_counts(store, run_id, boundary, check_summary["main_moves"]))
                except (OpError, OSError, ValueError):
                    pass  # 筆數只用來印出；讀不到 action log 時 CLI 只印 index 那一行
    except GraphRecursionError:
        status = STATUS_MAX_STEPS
        error = (
            f"超過步數上限（{cfg.max_steps} 輪工具呼叫），已停止。已完成的搬移保留，"
            f"可用 undo --run {run_id} 還原。"
        )
    except OpError as exc:
        status = STATUS_ERROR  # 檢查階段才發生的未預期例外時，status 已先設為 completed，要改回 error
        error = f"[{exc.code}] {exc.message}"
        final_check = _check_after_failure(final_check)
    except Exception as exc:  # noqa: BLE001 - 連線失敗、模型不存在等都在這裡轉成 error
        status = STATUS_ERROR
        error = _explain_error(exc, cfg)
        final_check = _check_after_failure(final_check)
    finally:
        tracer.run_end(status, final_answer, final_check, check_llm, check_tool, guard.blocked_calls if guard else None, plan_info)
        tracer.close()

    try:
        moves = count_moves(store, run_id)
    except OpError:
        moves = 0
    return RunOutcome(run_id, status, final_answer, moves, tracer.path, error, final_check, check_summary, check_note)
