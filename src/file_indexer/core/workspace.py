"""路徑 sandbox：所有工具路徑都是相對於工作區根目錄的 POSIX 路徑。"""

from __future__ import annotations

import re
from pathlib import Path

from file_indexer.core.result import ErrorCode, OpError


# 以 / 開頭、前面不是字母數字或路徑字元的片段，視為絕對路徑
_ABS_PATH = re.compile(r"(?<![\w.~/:-])/[^\s'\"，。：；、（）()\[\]{}<>]*")


class Workspace:
    """工作區根目錄與路徑解析。"""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()

    def normalize(self, rel: object) -> str:
        """檢查型別與 NUL 字元，去掉開頭的 ./，回傳整理後的字串；不修正其他內容。"""
        if not isinstance(rel, str):
            raise OpError(ErrorCode.INVALID_ARGUMENT, f"路徑必須是字串，收到 {type(rel).__name__}")
        if "\x00" in rel:
            raise OpError(ErrorCode.INVALID_ARGUMENT, "路徑不得包含 NUL 字元")
        while rel.startswith("./"):
            rel = rel[2:]
        if rel == ".":
            rel = ""
        return rel

    def resolve(self, rel: object) -> Path:
        """把相對路徑解析成絕對路徑；離開工作區或含隱藏路徑段時拋 OpError。"""
        text = self.normalize(rel)
        if text.startswith("/"):
            raise OpError(
                ErrorCode.PATH_OUTSIDE_WORKSPACE,
                f"不接受絕對路徑：{text}。請改用相對於工作區根目錄的路徑，例如 notes/a.txt",
            )
        resolved = (self.root / text).resolve()
        try:
            parts = resolved.relative_to(self.root).parts
        except ValueError:
            raise OpError(
                ErrorCode.PATH_OUTSIDE_WORKSPACE,
                f"路徑落在工作區之外：{text}。請使用工作區內的相對路徑，不要使用 ..",
            ) from None
        if any(part.startswith(".") for part in parts):
            raise OpError(
                ErrorCode.INVALID_ARGUMENT,
                f"不處理隱藏路徑（以 . 開頭的檔案或資料夾）：{text}",
            )
        return resolved

    def to_rel(self, path: str | Path) -> str:
        """把工作區內的絕對路徑轉成相對 POSIX 路徑；根目錄回傳空字串。"""
        rel = Path(path).relative_to(self.root).as_posix()
        return "" if rel == "." else rel

    def redact(self, text: str) -> str:
        """把訊息中的絕對路徑改寫成工作區相對路徑；工作區外的路徑以佔位字取代。"""

        def repl(m: re.Match[str]) -> str:
            path = m.group(0)
            root = self.root.as_posix()
            if path == root or path == root + "/":
                return "（工作區根目錄）"
            if root != "/" and path.startswith(root + "/"):
                return path[len(root) + 1 :]
            return "（工作區外的路徑）"

        return _ABS_PATH.sub(repl, text)
