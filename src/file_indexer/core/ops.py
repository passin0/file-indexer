"""檔案操作：scan / parse / search / mkdir / move / undo。

每個公開方法都回傳 ToolResult，不對呼叫端 raise 例外。
會改變使用者檔案的動作只在這裡發生，順序固定為「檔案系統 → index → log」。
"""

from __future__ import annotations

import functools
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable

from file_indexer.core.result import (
    ErrorCode,
    OpError,
    ToolResult,
    describe_exc,
    failure,
    from_op_error,
    success,
)
from file_indexer.core.store import Store, make_entry, walk_visible
from file_indexer.core.workspace import Workspace

SUPPORTED_EXTS = (".txt", ".md", ".pdf")
SEARCH_MAX_RESULTS = 50
_WS = re.compile(r"\s+")

# pypdf 遇到損壞檔案時會大量輸出 warning，交由 ToolResult 回報即可
logging.getLogger("pypdf").setLevel(logging.ERROR)


def _os_error(exc: OSError, what: str) -> OpError:
    """把 OSError 轉成對應錯誤代碼的 OpError。"""
    if isinstance(exc, PermissionError):
        return OpError(ErrorCode.PERMISSION_DENIED, f"作業系統拒絕存取：{what}")
    if isinstance(exc, FileNotFoundError):
        return OpError(ErrorCode.NOT_FOUND, f"找不到：{what}")
    return OpError(ErrorCode.IO_ERROR, f"檔案系統錯誤（{what}）：{describe_exc(exc)}")


def _tool_boundary(func: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
    """攔截所有例外並轉成 ToolResult；錯誤訊息中的絕對路徑一律改寫成相對路徑。"""

    @functools.wraps(func)
    def wrapper(self: "Ops", *args: Any, **kwargs: Any) -> ToolResult:
        try:
            result = func(self, *args, **kwargs)
        except OpError as exc:
            result = from_op_error(exc)
        except OSError as exc:
            result = from_op_error(_os_error(exc, exc.filename if isinstance(exc.filename, str) else "檔案"))
        except Exception as exc:  # noqa: BLE001 - 最後防線
            result = failure(ErrorCode.IO_ERROR, f"未預期的錯誤：{describe_exc(exc)}")
        if result.error is not None:
            result.error["message"] = self.ws.redact(result.error["message"])
            if isinstance(result.data, dict) and isinstance(result.data.get("failed"), dict):
                failed = result.data["failed"]
                failed["message"] = self.ws.redact(str(failed.get("message", "")))
        return result

    return wrapper


# ToolNode 會同時執行同一則訊息裡的多個工具呼叫。
# 變更操作都要「讀 log／index → 改 → 寫回」，必須一次只做一個，否則 seq 重複、index 漏寫。
# 只保護同一個行程；兩個 run 同時執行仍不支援。
_MUTATION_LOCK = threading.Lock()


def _serialized(func: Callable[..., ToolResult]) -> Callable[..., ToolResult]:
    """讓變更操作一次只執行一個。放在 _tool_boundary 內側，鎖一定會釋放。"""

    @functools.wraps(func)
    def wrapper(self: "Ops", *args: Any, **kwargs: Any) -> ToolResult:
        with _MUTATION_LOCK:
            return func(self, *args, **kwargs)

    return wrapper


def _require_str(name: str, value: object) -> str:
    """確認參數是字串。"""
    if not isinstance(value, str):
        raise OpError(ErrorCode.INVALID_ARGUMENT, f"參數 {name} 必須是字串")
    return value


def _squash(text: str) -> str:
    """把連續空白壓成一個空格並去掉頭尾空白。"""
    return _WS.sub(" ", text).strip()


class Ops:
    """綁定一個工作區的檔案操作集合。"""

    def __init__(
        self,
        workspace: Workspace,
        store: Store,
        parse_max_chars: int = 500,
        scan_max_files: int = 50,
        undo_limit: int = 3,
    ):
        self.ws = workspace
        self.store = store
        self.parse_max_chars = parse_max_chars
        self.scan_max_files = scan_max_files
        self.undo_limit = undo_limit

    # ============================================================ 唯讀操作

    @_tool_boundary
    def scan_files(self, subdir: str = "") -> ToolResult:
        """遞迴列出檔案與資料夾，略過隱藏項目與 symlink，檔案與資料夾各有上限。"""
        base = self.ws.resolve(subdir)
        if not base.exists():
            raise OpError(ErrorCode.NOT_FOUND, f"資料夾不存在：{subdir}。可先呼叫 scan_files() 查看根目錄")
        if not base.is_dir():
            raise OpError(ErrorCode.NOT_A_DIRECTORY, f"不是資料夾：{subdir}")

        folders, files = walk_visible(base)
        folder_rels = sorted(self.ws.to_rel(p) for p in folders)
        file_items = sorted(
            (
                {
                    "path": self.ws.to_rel(p),
                    "ext": p.suffix.lower(),
                    "size_bytes": p.stat().st_size,
                    "supported": p.suffix.lower() in SUPPORTED_EXTS,
                }
                for p in files
            ),
            key=lambda item: item["path"],
        )
        limit = self.scan_max_files
        return success(
            {
                "folders": folder_rels[:limit],
                "files": file_items[:limit],
                "total_files": len(file_items),
                "truncated": len(file_items) > limit or len(folder_rels) > limit,
            }
        )

    @_tool_boundary
    def parse_content(self, path: str) -> ToolResult:
        """讀取 .txt / .md / .pdf 的前段文字，連續空白壓成一個空格，最多回傳 parse_max_chars 字元。"""
        target = self.ws.resolve(path)
        rel = self.ws.to_rel(target)
        if not target.exists():
            raise OpError(ErrorCode.NOT_FOUND, f"檔案不存在：{rel}。可先呼叫 scan_files 確認路徑")
        if not target.is_file():
            raise OpError(ErrorCode.NOT_A_FILE, f"不是檔案：{rel}")
        ext = target.suffix.lower()
        if ext not in SUPPORTED_EXTS:
            raise OpError(
                ErrorCode.UNSUPPORTED_TYPE,
                f"不支援解析 {ext or '無副檔名'} 檔案：{rel}。只支援 .txt、.md、.pdf，請改用檔名判斷",
            )

        limit = self.parse_max_chars
        try:
            if ext == ".pdf":
                text = self._extract_pdf(target, limit)
            else:
                text = self._extract_text(target, limit)
        except PermissionError as exc:
            raise _os_error(exc, rel) from exc

        truncated = len(text) > limit
        text = text[:limit]
        return success(
            {
                "path": rel,
                "text": text,
                "chars": len(text),
                "truncated": truncated,
                "warning": None if text else "NO_TEXT",
            }
        )

    @staticmethod
    def _extract_text(path: Path, limit: int) -> str:
        """以 UTF-8 讀取文字檔前段；多讀一些以判斷是否截斷。"""
        chunk_size = max(65536, limit * 8)
        with path.open("rb") as fh:
            raw = fh.read(chunk_size)
        return _squash(raw.decode("utf-8", errors="replace"))

    @staticmethod
    def _extract_pdf(path: Path, limit: int) -> str:
        """用 pypdf 逐頁擷取文字，累積超過上限即停止。"""
        from pypdf import PdfReader

        try:
            reader = PdfReader(path)
            pieces: list[str] = []
            for page in reader.pages:
                pieces.append(page.extract_text() or "")
                if len(_squash(" ".join(pieces))) > limit:
                    break
            return _squash(" ".join(pieces))
        except PermissionError:
            raise
        except Exception as exc:  # noqa: BLE001 - pypdf 會拋各種例外
            raise OpError(
                ErrorCode.PARSE_FAILED,
                f"PDF 損壞或無法解析：{path.name}（{type(exc).__name__}）。請改用檔名判斷，或跳過這個檔案",
            ) from exc

    @_tool_boundary
    def search_index(self, keyword: str = "", category: str = "") -> ToolResult:
        """依檔名（basename）與分類資料夾查詢 index，兩者都給時取交集。"""
        kw = _require_str("keyword", keyword).strip().lower()
        cat = _require_str("category", category).strip().strip("/")
        files = self.store.load_index()["files"]

        matches = []
        for rel in sorted(files):
            entry = files[rel]
            name = rel.rsplit("/", 1)[-1].lower()
            if kw and kw not in name:
                continue
            file_cat = entry.get("category", "")
            if cat and not (file_cat == cat or file_cat.startswith(cat + "/")):
                continue
            matches.append({"path": rel, "category": file_cat})
        return success(
            {
                "matches": matches[:SEARCH_MAX_RESULTS],
                "total": len(matches),
                "truncated": len(matches) > SEARCH_MAX_RESULTS,
            }
        )

    # ============================================================ 變更操作

    @_tool_boundary
    @_serialized
    def create_folder(self, path: str, run_id: str, actor: str) -> ToolResult:
        """建立分類資料夾（可多層），成功後寫一筆 mkdir log；log 失敗時移除這次建立的資料夾。"""
        target = self.ws.resolve(path)
        rel = self.ws.to_rel(target)
        if rel == "":
            raise OpError(ErrorCode.INVALID_ARGUMENT, "請指定要建立的資料夾路徑，例如 Papers 或 AI_Agent/Lectures")

        to_create: list[Path] = []
        current = self.ws.root
        for part in Path(rel).parts:
            current = current / part
            if os.path.lexists(current):
                if not current.is_dir():
                    raise OpError(
                        ErrorCode.NOT_A_DIRECTORY,
                        f"路徑中的 {self.ws.to_rel(current)} 已存在但不是資料夾，請換一個資料夾名稱",
                    )
            else:
                to_create.append(current)

        if not to_create:
            return success({"path": rel, "created": [], "already_existed": True})

        made: list[Path] = []
        try:
            for p in to_create:
                p.mkdir()
                made.append(p)
        except OSError as exc:
            self._remove_dirs(made)
            raise _os_error(exc, rel) from exc

        created = [self.ws.to_rel(p) for p in made]
        try:
            self.store.append_log({"run_id": run_id, "actor": actor, "op": "mkdir", "created": created})
        except OpError:
            self._remove_dirs(made)
            raise
        return success({"path": rel, "created": created, "already_existed": False})

    @_tool_boundary
    @_serialized
    def move_file(self, src: str, dst_dir: str, run_id: str, actor: str) -> ToolResult:
        """把一個檔案搬到既有的資料夾，檔名不變；任一步失敗都回到呼叫前的狀態。"""
        src_path = self.ws.resolve(src)
        dst_path = self.ws.resolve(dst_dir)
        src_rel = self.ws.to_rel(src_path)
        dst_dir_rel = self.ws.to_rel(dst_path)

        if not os.path.lexists(src_path):
            raise OpError(ErrorCode.NOT_FOUND, f"來源檔案不存在：{src_rel}。可先呼叫 scan_files 確認路徑")
        if not src_path.is_file():
            raise OpError(ErrorCode.NOT_A_FILE, f"來源不是檔案：{src_rel}。move_file 一次只能搬一個檔案")
        if not dst_path.exists():
            raise OpError(
                ErrorCode.NOT_FOUND,
                f"目標資料夾不存在：{dst_dir_rel}。請先呼叫 create_folder 建立它",
            )
        if not dst_path.is_dir():
            raise OpError(ErrorCode.NOT_A_DIRECTORY, f"目標不是資料夾：{dst_dir_rel}")
        if src_path.parent == dst_path:
            raise OpError(
                ErrorCode.INVALID_ARGUMENT,
                f"{src_rel} 已經在 {dst_dir_rel or '根目錄'} 內，不需要搬移",
            )
        target = dst_path / src_path.name
        dst_rel = self.ws.to_rel(target)
        if os.path.lexists(target):
            raise OpError(
                ErrorCode.ALREADY_EXISTS,
                f"目標已有另一個同名檔案：{dst_rel}。不會覆蓋；請跳過這個檔案或換一個資料夾",
            )

        index = self.store.load_index()  # 先確認 index 可讀，損壞時不動檔案
        self._rename(src_path, target, src_rel)
        log_entry = {"run_id": run_id, "actor": actor, "op": "move", "src": src_rel, "dst": dst_rel}
        seq = self._commit_move(index, src_path, target, src_rel, dst_rel, log_entry)
        return success({"src": src_rel, "dst": dst_rel, "seq": seq})

    # ============================================================ undo

    @_tool_boundary
    @_serialized
    def undo_last_action(self, run_id: str, actor: str = "agent") -> ToolResult:
        """還原本次 run 最近一筆尚未還原的動作；受 run 範圍、LIFO 與次數上限限制。"""
        used = self.store.count_undos(run_id, actor)
        if used >= self.undo_limit:
            raise OpError(
                ErrorCode.UNDO_LIMIT,
                f"本次 run 已還原 {used} 次，達到上限 {self.undo_limit}。請繼續處理其他檔案，或在摘要中說明",
            )
        pending = self.store.pending_ops(run_id)
        if not pending:
            raise OpError(ErrorCode.UNDO_NOTHING, "本次 run 沒有可還原的動作")
        return success(self._undo_entry(pending[-1], actor))

    @_tool_boundary
    @_serialized
    def undo_run(self, run_id: str | None = None, actor: str = "human") -> ToolResult:
        """依 seq 由大到小還原某個 run 的所有未還原動作；遇到第一個失敗就停止。"""
        if run_id is None:
            all_pending = self.store.pending_ops()
            if not all_pending:
                raise OpError(ErrorCode.UNDO_NOTHING, "沒有可還原的動作")
            run_id = all_pending[-1]["run_id"]
        pending = self.store.pending_ops(run_id)
        if not pending:
            raise OpError(ErrorCode.UNDO_NOTHING, f"run {run_id} 沒有可還原的動作")

        seqs = [e["seq"] for e in reversed(pending)]
        undone: list[int] = []
        for i, entry in enumerate(reversed(pending)):
            try:
                self._undo_entry(entry, actor)
            except OpError as exc:
                data = {
                    "run_id": run_id,
                    "undone": undone,
                    "failed": {"seq": entry["seq"], "code": exc.code, "message": exc.message},
                    "remaining": seqs[i + 1 :],
                }
                return failure(exc.code, f"還原 seq {entry['seq']} 時停止：{exc.message}", data)
            undone.append(entry["seq"])
        return success({"run_id": run_id, "undone": undone, "failed": None, "remaining": []})

    def _undo_entry(self, entry: dict[str, Any], actor: str) -> dict[str, Any]:
        """還原單筆 mkdir 或 move；失敗時拋 OpError 且不留下變更。"""
        log = self.store.read_log()
        if entry.get("op") not in ("mkdir", "move"):
            raise OpError(ErrorCode.INVALID_ARGUMENT, f"seq {entry.get('seq')} 不是可還原的動作")
        if entry["seq"] in self.store.undone_seqs(log):
            raise OpError(ErrorCode.UNDO_NOTHING, f"seq {entry['seq']} 已經還原過")
        undo_record = {"run_id": entry["run_id"], "actor": actor, "op": "undo", "target_seq": entry["seq"]}
        if entry["op"] == "move":
            restored = self._undo_move(entry, undo_record)
        else:
            restored = self._undo_mkdir(entry, undo_record)
        return {"undone_seq": entry["seq"], "op": entry["op"], "restored": restored}

    def _undo_move(self, entry: dict[str, Any], undo_record: dict[str, Any]) -> list[str]:
        """把檔案從 dst 搬回 src；現況與 log 不符時回 UNDO_CONFLICT。"""
        src_rel, dst_rel = entry["src"], entry["dst"]
        conflict = OpError(
            ErrorCode.UNDO_CONFLICT,
            f"無法安全還原 seq {entry['seq']}（{dst_rel} → {src_rel}）：檔案現況與紀錄不符",
        )
        try:
            src_path = self.ws.resolve(src_rel)
            dst_path = self.ws.resolve(dst_rel)
        except OpError:
            raise conflict from None
        if not dst_path.is_file() or dst_path.is_symlink():
            raise conflict
        if os.path.lexists(src_path) or not src_path.parent.is_dir():
            raise conflict

        index = self.store.load_index()
        self._rename(dst_path, src_path, dst_rel)
        self._commit_move(index, dst_path, src_path, dst_rel, src_rel, undo_record)
        return [src_rel]

    def _undo_mkdir(self, entry: dict[str, Any], undo_record: dict[str, Any]) -> list[str]:
        """由深到淺移除 mkdir 建立的資料夾；不是空的或已被改動時回 UNDO_CONFLICT。"""
        created: list[str] = entry.get("created", [])
        conflict = OpError(
            ErrorCode.UNDO_CONFLICT,
            f"無法安全還原 seq {entry['seq']}：資料夾 {', '.join(map(str, created))} 不是空的或已被改動",
        )
        # log 的路徑也要經過 sandbox：含 ..、絕對路徑、symlink 或空字串的紀錄一律視為衝突
        paths: list[Path] = []
        for rel in created:
            if not isinstance(rel, str) or not rel:
                raise conflict
            try:
                resolved = self.ws.resolve(rel)
            except OpError:
                raise conflict from None
            p = self.ws.root / rel
            if resolved != p:
                raise conflict
            paths.append(p)
        deep_first = list(reversed(paths))
        for i, p in enumerate(deep_first):
            if p.is_symlink() or not p.is_dir():
                raise conflict
            children = sorted(os.listdir(p))
            expected = [] if i == 0 else [deep_first[i - 1].name]
            if children != expected:
                raise conflict

        removed: list[Path] = []
        try:
            for p in deep_first:
                p.rmdir()
                removed.append(p)
        except OSError as exc:
            self._recreate_dirs(removed)
            raise _os_error(exc, entry["created"][-1]) from exc

        try:
            self.store.append_log(undo_record)
        except OpError:
            self._recreate_dirs(removed)
            raise
        return list(created)

    # ============================================================ 內部工具

    def _rename(self, src: Path, dst: Path, what: str) -> None:
        """搬移檔案，把 OSError 轉成 OpError。"""
        try:
            src.rename(dst)
        except OSError as exc:
            raise _os_error(exc, what) from exc

    def _commit_move(
        self,
        old_index: dict[str, Any],
        moved_from: Path,
        moved_to: Path,
        from_rel: str,
        to_rel: str,
        log_entry: dict[str, Any],
    ) -> int:
        """檔案已搬移後更新 index 再寫 log，回傳 seq；任一步失敗就把 index 與檔案回復原狀。"""
        new_index = {"files": dict(old_index["files"])}
        new_index["files"].pop(from_rel, None)
        try:
            new_index["files"][to_rel] = make_entry(self.ws, moved_to)
            self.store.save_index(new_index)
        except (OpError, OSError) as exc:
            moved_to.rename(moved_from)
            raise OpError(ErrorCode.IO_ERROR, f"更新 index 失敗，已把檔案搬回原位：{describe_exc(exc)}") from exc

        try:
            return self.store.append_log(log_entry)
        except OpError as exc:
            try:
                self.store.save_index({"files": old_index["files"]})
            finally:
                moved_to.rename(moved_from)
            raise OpError(ErrorCode.IO_ERROR, f"寫入 action log 失敗，已還原 index 與檔案：{exc.message}") from exc

    @staticmethod
    def _remove_dirs(made: list[Path]) -> None:
        """由深到淺移除剛建立的資料夾（盡力而為）。"""
        for p in reversed(made):
            try:
                p.rmdir()
            except OSError:
                pass

    @staticmethod
    def _recreate_dirs(removed: list[Path]) -> None:
        """由淺到深重建剛移除的資料夾（盡力而為）。"""
        for p in reversed(removed):
            try:
                p.mkdir()
            except OSError:
                pass
