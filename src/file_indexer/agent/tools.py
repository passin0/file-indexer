"""把 core.ops 包成 LangChain tools。Adapter 不含檔案系統邏輯，也不修正參數。"""

from __future__ import annotations

import json
from typing import Callable

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import ValidationError

from file_indexer.config import Config
from file_indexer.core.ops import Ops
from file_indexer.core.result import ErrorCode, ToolResult, describe_exc, failure
from file_indexer.core.store import Store
from file_indexer.core.workspace import Workspace

AGENT_ACTOR = "agent"

# 工具名稱 → (英文說明, 正確的參數簽名)；說明寫清楚何時使用與路徑格式。
# 說明中的 {max_chars} 由 build_tools 依 PARSE_MAX_CHARS 填入
TOOL_SPECS: dict[str, tuple[str, str]] = {
    "scan_files": (
        "List files and folders in the workspace (recursively). Call this first. "
        "subdir is a path relative to the workspace root; use \"\" for the root.",
        "scan_files(subdir: str = \"\")",
    ),
    "parse_content": (
        "Read the first {max_chars} characters of a .txt, .md or .pdf file. Call it before moving any file whose "
        "name does not clearly tell its topic. path is relative to the workspace root, e.g. notes/a.txt.",
        "parse_content(path: str)",
    ),
    "search_index": (
        "Look up indexed files by base-name keyword and/or category folder (AI_Agent matches AI_Agent/Lectures). "
        "Use it only to answer search requests; when organizing, rely on the scan_files result instead.",
        "search_index(keyword: str = \"\", category: str = \"\")",
    ),
    "create_folder": (
        "Create a category folder, including missing parent folders. "
        "path is relative to the workspace root, e.g. Papers or AI_Agent/Lectures.",
        "create_folder(path: str)",
    ),
    "move_file": (
        "Move one file into an existing folder, keeping its file name. "
        "src is the file path and dst_dir the destination folder, both relative to the workspace root; "
        "call create_folder first if dst_dir does not exist.",
        "move_file(src: str, dst_dir: str)",
    ),
    "undo_last_action": (
        "Undo the most recent not-yet-undone action of this run. "
        "Only use it when you are sure the last action was wrong. Takes no arguments.",
        "undo_last_action()",
    ),
}


def _to_json(result: ToolResult) -> str:
    """把 ToolResult 轉成 JSON 字串（保留中文）。"""
    return result.to_json()


def _validation_handler(tool_name: str) -> Callable[[ValidationError], str]:
    """產生把參數驗證錯誤轉成 INVALID_ARGUMENT 的處理函式，訊息列出正確的參數。"""
    signature = TOOL_SPECS[tool_name][1]

    def handle(exc: ValidationError) -> str:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err.get('loc', ())) or '(args)'}: {err.get('msg', '')}"
            for err in exc.errors()
        )
        return _to_json(
            failure(
                ErrorCode.INVALID_ARGUMENT,
                f"參數錯誤（{problems}）。正確用法：{signature}",
            )
        )

    return handle


def _call(op: Callable[[], ToolResult], workspace: Workspace) -> str:
    """呼叫 core.ops 並轉成 JSON；任何例外都轉成 IO_ERROR（最後防線），訊息不含絕對路徑。"""
    try:
        return _to_json(op())
    except Exception as exc:  # noqa: BLE001
        message = workspace.redact(f"工具執行時發生未預期的錯誤：{describe_exc(exc)}")
        return _to_json(failure(ErrorCode.IO_ERROR, message))


def build_tools(workspace: Workspace, store: Store, run_id: str, cfg: Config | None = None) -> list[BaseTool]:
    """產生 6 個工具；run_id 與 actor 由 closure 帶入，不是 LLM 的參數。"""
    cfg = cfg or Config()
    ops = Ops(
        workspace,
        store,
        parse_max_chars=cfg.parse_max_chars,
        scan_max_files=cfg.scan_max_files,
        undo_limit=cfg.undo_limit,
    )

    def scan_files(subdir: str = "") -> str:
        return _call(lambda: ops.scan_files(subdir), workspace)

    def parse_content(path: str) -> str:
        return _call(lambda: ops.parse_content(path), workspace)

    def search_index(keyword: str = "", category: str = "") -> str:
        return _call(lambda: ops.search_index(keyword=keyword, category=category), workspace)

    def create_folder(path: str) -> str:
        return _call(lambda: ops.create_folder(path, run_id, AGENT_ACTOR), workspace)

    def move_file(src: str, dst_dir: str) -> str:
        return _call(lambda: ops.move_file(src, dst_dir, run_id, AGENT_ACTOR), workspace)

    def undo_last_action() -> str:
        return _call(lambda: ops.undo_last_action(run_id, AGENT_ACTOR), workspace)

    funcs = [scan_files, parse_content, search_index, create_folder, move_file, undo_last_action]
    return [
        StructuredTool.from_function(
            func=f,
            name=f.__name__,
            description=TOOL_SPECS[f.__name__][0].format(max_chars=cfg.parse_max_chars),
            handle_validation_error=_validation_handler(f.__name__),
        )
        for f in funcs
    ]


def tool_names() -> list[str]:
    """回傳所有工具名稱。"""
    return list(TOOL_SPECS)


def parse_tool_output(text: str) -> dict | None:
    """把工具輸出解析成 ToolResult dict；不是 ToolResult 格式時回傳 None。"""
    try:
        data = json.loads(text)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict) and {"ok", "data", "error"} <= data.keys():
        return data
    return None
