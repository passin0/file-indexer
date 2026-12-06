"""ToolResult 與錯誤代碼。core.ops 的每個公開函式都回傳 ToolResult。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


class ErrorCode:
    """工具回傳的錯誤代碼。"""

    INVALID_ARGUMENT = "INVALID_ARGUMENT"
    PATH_OUTSIDE_WORKSPACE = "PATH_OUTSIDE_WORKSPACE"
    NOT_FOUND = "NOT_FOUND"
    NOT_A_FILE = "NOT_A_FILE"
    NOT_A_DIRECTORY = "NOT_A_DIRECTORY"
    ALREADY_EXISTS = "ALREADY_EXISTS"
    UNSUPPORTED_TYPE = "UNSUPPORTED_TYPE"
    PARSE_FAILED = "PARSE_FAILED"
    PERMISSION_DENIED = "PERMISSION_DENIED"
    IO_ERROR = "IO_ERROR"
    UNDO_NOTHING = "UNDO_NOTHING"
    UNDO_LIMIT = "UNDO_LIMIT"
    UNDO_CONFLICT = "UNDO_CONFLICT"


ALL_ERROR_CODES = frozenset(v for k, v in vars(ErrorCode).items() if not k.startswith("_"))


class OpError(Exception):
    """core 內部使用的例外；在 ops 的邊界轉成 ToolResult，不會傳給呼叫端。"""

    def __init__(self, code: str, message: str, data: Any = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.data = data


@dataclass
class ToolResult:
    """工具呼叫的結果：成功時 data 有值，失敗時 error 有值。"""

    ok: bool
    data: Any = None
    error: dict[str, str] | None = field(default=None)

    @property
    def error_code(self) -> str | None:
        """回傳錯誤代碼；成功時為 None。"""
        return self.error["code"] if self.error else None

    def to_dict(self) -> dict[str, Any]:
        """轉成可序列化的 dict。"""
        return {"ok": self.ok, "data": self.data, "error": self.error}

    def to_json(self) -> str:
        """轉成 JSON 字串，保留中文。"""
        return json.dumps(self.to_dict(), ensure_ascii=False)


def describe_exc(exc: BaseException) -> str:
    """描述例外但不帶出路徑：OSError 只保留作業系統的錯誤說明，不含檔名。"""
    if isinstance(exc, OpError):
        return exc.message
    if isinstance(exc, OSError):
        return exc.strerror or type(exc).__name__
    return f"{type(exc).__name__}: {exc}"


def success(data: Any) -> ToolResult:
    """建立成功的 ToolResult。"""
    return ToolResult(ok=True, data=data, error=None)


def failure(code: str, message: str, data: Any = None) -> ToolResult:
    """建立失敗的 ToolResult；部分失敗時 data 可帶補充資訊。"""
    return ToolResult(ok=False, data=data, error={"code": code, "message": message})


def from_op_error(exc: OpError) -> ToolResult:
    """把 OpError 轉成失敗的 ToolResult。"""
    return failure(exc.code, exc.message, exc.data)
