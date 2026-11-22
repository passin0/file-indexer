"""其他模組不得直接讀 os.environ。"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace

# 固定的 LLM 參數，不開放環境變數覆寫
LLM_TEMPERATURE = 0
LLM_SEED = 42
LLM_NUM_PREDICT = 1024
LLM_REASONING = False

TRACE_RESULT_MAX_CHARS = 1000


@dataclass(frozen=True)
class Config:
    workspace: str = "/workspace"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    num_ctx: int = 8192
    max_steps: int = 30
    undo_limit: int = 3
    parse_max_chars: int = 500
    scan_max_files: int = 50


def _env_int(name: str, default: int) -> int:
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


def load_config(workspace: str | None = None, max_steps: int | None = None) -> Config:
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
    )
    if workspace is not None:
        cfg = replace(cfg, workspace=workspace)
    if max_steps is not None:
        cfg = replace(cfg, max_steps=max_steps)
    return cfg
