"""狀態目錄 .file_indexer/、index.json 與 action_log.jsonl 的讀寫。"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from file_indexer.core.result import ErrorCode, OpError, describe_exc
from file_indexer.core.workspace import Workspace

STATE_DIR_NAME = ".file_indexer"
INDEX_VERSION = 1
MUTATING_OPS = ("mkdir", "move")


def utc_now() -> str:
    """回傳目前的 UTC 時間，ISO 8601 格式並以 Z 結尾。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    """產生 run_id：YYYYMMDD-HHMMSS-<4 碼隨機 hex>，時間取 UTC。"""
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(2)


def empty_index() -> dict[str, Any]:
    """回傳沒有任何檔案的 index。"""
    return {"version": INDEX_VERSION, "updated_at": None, "files": {}}


def make_entry(workspace: Workspace, path: Path, indexed_at: str | None = None) -> dict[str, Any]:
    """依實際檔案建立一筆 index 紀錄。"""
    rel = workspace.to_rel(path)
    category = rel.rsplit("/", 1)[0] if "/" in rel else ""
    return {
        "category": category,
        "ext": path.suffix.lower(),
        "size_bytes": path.stat().st_size,
        "indexed_at": indexed_at or utc_now(),
    }


def walk_visible(root: Path):
    """走訪 root 之下的可見項目：略過 . 開頭的名稱與 symlink，回傳 (資料夾清單, 檔案清單)。"""
    folders: list[Path] = []
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        base = Path(dirpath)
        keep = []
        for name in dirnames:
            p = base / name
            if name.startswith(".") or p.is_symlink():
                continue
            keep.append(name)
            folders.append(p)
        dirnames[:] = keep
        for name in filenames:
            p = base / name
            if name.startswith(".") or p.is_symlink() or not p.is_file():
                continue
            files.append(p)
    return folders, files


class Store:
    """狀態檔的唯一入口。"""

    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.state_dir = workspace.root / STATE_DIR_NAME
        self.index_path = self.state_dir / "index.json"
        self.log_path = self.state_dir / "action_log.jsonl"
        self.runs_dir = self.state_dir / "runs"

    # ------------------------------------------------------------ 狀態目錄

    def ensure_state_dir(self) -> None:
        """建立 .file_indexer/ 與 runs/，已存在則略過。"""
        try:
            self.runs_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise OpError(ErrorCode.IO_ERROR, f"無法建立狀態目錄 {STATE_DIR_NAME}/：{describe_exc(exc)}") from exc

    def trace_path(self, run_id: str) -> Path:
        """回傳該 run 的 trace 檔路徑，並確保 runs/ 存在。"""
        self.ensure_state_dir()
        return self.runs_dir / f"{run_id}.jsonl"

    # ------------------------------------------------------------ index

    def load_index(self) -> dict[str, Any]:
        """讀取 index；不存在時回傳空 index，損壞時拋 IO_ERROR。"""
        if not self.index_path.exists():
            return empty_index()
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
                raise ValueError("缺少 files 欄位")
        except (OSError, ValueError) as exc:
            raise OpError(
                ErrorCode.IO_ERROR,
                f"index.json 無法讀取或已損壞（{describe_exc(exc)}）。請執行 index rebuild 重建索引",
            ) from exc
        return data

    def save_index(self, index: dict[str, Any]) -> None:
        """以暫存檔加 os.replace() 原子寫入 index，並更新 updated_at。"""
        self.ensure_state_dir()
        index["version"] = INDEX_VERSION
        index["updated_at"] = utc_now()
        tmp_name = None
        try:
            fd, tmp_name = tempfile.mkstemp(dir=self.state_dir, prefix="index.", suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(index, fh, ensure_ascii=False, indent=2, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.index_path)
            tmp_name = None
        except OSError as exc:
            raise OpError(ErrorCode.IO_ERROR, f"index.json 寫入失敗：{describe_exc(exc)}") from exc
        finally:
            if tmp_name is not None and os.path.exists(tmp_name):
                os.unlink(tmp_name)

    def rebuild_index(self) -> dict[str, Any]:
        """走訪工作區重建 index，回傳新增、移除的筆數；舊 index 損壞時視為空 index。"""
        recovered = False
        try:
            old = self.load_index()
        except OpError:
            old, recovered = empty_index(), True
        old_files: dict[str, Any] = old.get("files", {})

        try:
            _, files = walk_visible(self.workspace.root)
            new_files: dict[str, Any] = {}
            for path in files:
                rel = self.workspace.to_rel(path)
                prev = old_files.get(rel)
                new_files[rel] = make_entry(self.workspace, path, prev.get("indexed_at") if prev else None)
        except OSError as exc:
            raise OpError(ErrorCode.IO_ERROR, f"走訪工作區失敗：{describe_exc(exc)}") from exc

        added = len(set(new_files) - set(old_files))
        removed = len(set(old_files) - set(new_files))
        self.save_index({"files": new_files})
        return {"added": added, "removed": removed, "total": len(new_files), "recovered": recovered}

    # ------------------------------------------------------------ action log

    def read_log(self) -> list[dict[str, Any]]:
        """回傳 action log 的全部紀錄；損壞的行拋 IO_ERROR。"""
        if not self.log_path.exists():
            return []
        entries = []
        try:
            with self.log_path.open(encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, start=1):
                    if not line.strip():
                        continue
                    try:
                        entries.append(json.loads(line))
                    except ValueError as exc:
                        raise OpError(
                            ErrorCode.IO_ERROR, f"action_log.jsonl 第 {lineno} 行損壞：{exc}"
                        ) from exc
        except OSError as exc:
            raise OpError(ErrorCode.IO_ERROR, f"action_log.jsonl 讀取失敗：{describe_exc(exc)}") from exc
        return entries

    def append_log(self, entry: dict[str, Any]) -> int:
        """指派 seq 與 ts 後 append 一行，flush + fsync，回傳 seq。"""
        self.ensure_state_dir()
        log = self.read_log()
        seq = (log[-1]["seq"] + 1) if log else 1
        record = {"seq": seq, **{k: v for k, v in entry.items() if k not in ("seq", "ts")}, "ts": utc_now()}
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            size_before = self.log_path.stat().st_size if self.log_path.exists() else 0
            fd = os.open(self.log_path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
            try:
                try:
                    written = os.write(fd, line)
                    if written != len(line):
                        raise OSError(f"只寫入 {written}/{len(line)} bytes")
                    os.fsync(fd)
                except OSError:
                    # 移除寫到一半的新行；既有的行不受影響
                    os.ftruncate(fd, size_before)
                    raise
            finally:
                os.close(fd)
        except OSError as exc:
            raise OpError(ErrorCode.IO_ERROR, f"action_log.jsonl 寫入失敗：{describe_exc(exc)}") from exc
        return seq

    @staticmethod
    def undone_seqs(log: list[dict[str, Any]]) -> set[int]:
        """回傳已被 undo 紀錄指向的 seq。"""
        return {e["target_seq"] for e in log if e.get("op") == "undo"}

    def pending_ops(self, run_id: str | None = None) -> list[dict[str, Any]]:
        """回傳尚未被還原的 mkdir / move 紀錄，依 seq 排序；可依 run_id 篩選。"""
        log = self.read_log()
        undone = self.undone_seqs(log)
        return [
            e
            for e in log
            if e.get("op") in MUTATING_OPS
            and e["seq"] not in undone
            and (run_id is None or e.get("run_id") == run_id)
        ]

    def count_undos(self, run_id: str, actor: str) -> int:
        """回傳某個 run 中由指定 actor 執行的 undo 筆數。"""
        return sum(
            1 for e in self.read_log() if e.get("op") == "undo" and e.get("run_id") == run_id and e.get("actor") == actor
        )
