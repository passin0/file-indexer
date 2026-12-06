"""集中讀取環境變數與所有預設值。其他模組不得直接讀 os.environ。"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

# 固定的 LLM 參數，不開放環境變數覆寫
LLM_TEMPERATURE = 0
LLM_SEED = 42
LLM_NUM_PREDICT = 1024
LLM_REASONING = False

TRACE_RESULT_MAX_CHARS = 1000

# 只在 PLANNING_REASONING=on 時，規劃階段的 LLM 使用的 num_predict（不開放環境變數覆寫）
PLANNING_NUM_PREDICT = 4096


@dataclass(frozen=True)
class Config:
    """執行期設定，全部欄位都有預設值。"""

    workspace: str = "/workspace"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    num_ctx: int = 8192
    max_steps: int = 30
    undo_limit: int = 3
    parse_max_chars: int = 500
    scan_max_files: int = 50
    final_check: bool = False  # 任務結束前檢查；預設 off
    final_check_max_steps: int = 10
    loop_guard: bool = False  # 擋下相同參數的重試；預設 off
    planning: bool = False  # 先以唯讀工具規劃再執行；預設 off
    planning_max_steps: int = 25  # ≥ 工作區檔案數 ＋ 3
    planning_context: str = "plan_only"  # plan_only 或 continue
    planning_reasoning: bool = False  # 只在規劃階段開啟 thinking；預設 off


def _env_int(name: str, default: int) -> int:
    """讀取整數環境變數；格式錯誤時拋 ValueError 並指出變數名稱。"""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"環境變數 {name} 必須是整數，目前是 {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"環境變數 {name} 必須大於 0，目前是 {value}")
    return value


def _env_on_off(name: str, default: bool) -> bool:
    """讀取 on／off 環境變數（不分大小寫，去掉前後空白）；未設定或空字串用預設值，其他值拋 ValueError 並指出變數名稱。"""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value not in ("on", "off"):
        raise ValueError(f"環境變數 {name} 必須是 on 或 off，目前是 {raw!r}")
    return value == "on"


PLANNING_CONTEXTS = ("plan_only", "continue")


def _env_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """讀取限定值的環境變數（不分大小寫，去掉前後空白）；未設定或空字串用預設值，其他值拋 ValueError。"""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value not in choices:
        raise ValueError(f"環境變數 {name} 必須是 {'、'.join(choices)} 之一，目前是 {raw!r}")
    return value


def load_config(workspace: str | None = None, max_steps: int | None = None) -> Config:
    """從環境變數建立 Config；參數不為 None 時覆寫對應欄位。"""
    d = Config()
    cfg = Config(
        workspace=os.environ.get("FILE_INDEXER_WORKSPACE") or d.workspace,
        ollama_base_url=os.environ.get("OLLAMA_BASE_URL") or d.ollama_base_url,
        ollama_model=os.environ.get("OLLAMA_MODEL") or d.ollama_model,
        num_ctx=_env_int("OLLAMA_NUM_CTX", d.num_ctx),
        max_steps=_env_int("AGENT_MAX_STEPS", d.max_steps),
        undo_limit=_env_int("AGENT_UNDO_LIMIT", d.undo_limit),
        parse_max_chars=_env_int("PARSE_MAX_CHARS", d.parse_max_chars),
        scan_max_files=_env_int("SCAN_MAX_FILES", d.scan_max_files),
        final_check=_env_on_off("AGENT_FINAL_CHECK", d.final_check),
        final_check_max_steps=_env_int("FINAL_CHECK_MAX_STEPS", d.final_check_max_steps),
        loop_guard=_env_on_off("AGENT_LOOP_GUARD", d.loop_guard),
        planning=_env_on_off("AGENT_PLANNING", d.planning),
        planning_max_steps=_env_int("PLANNING_MAX_STEPS", d.planning_max_steps),
        planning_context=_env_choice("PLANNING_CONTEXT", d.planning_context, PLANNING_CONTEXTS),
        planning_reasoning=_env_on_off("PLANNING_REASONING", d.planning_reasoning),
    )
    if workspace is not None:
        cfg = replace(cfg, workspace=workspace)
    if max_steps is not None:
        cfg = replace(cfg, max_steps=max_steps)
    return cfg
