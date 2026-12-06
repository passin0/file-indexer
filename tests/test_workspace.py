"""Workspace 路徑 sandbox 的測試。"""

from __future__ import annotations

import os

import pytest

from file_indexer.core.result import ErrorCode, OpError
from tests.conftest import make


def code_of(ws, rel):
    """呼叫 resolve 並回傳錯誤代碼；成功時回傳 None。"""
    try:
        ws.resolve(rel)
    except OpError as exc:
        return exc.code
    return None


def test_relative_path_ok(ws, root):
    make(root, "notes/a.txt")
    assert ws.resolve("notes/a.txt") == root.resolve() / "notes/a.txt"
    assert ws.resolve("./notes/a.txt") == root.resolve() / "notes/a.txt"


def test_nonexistent_relative_path_ok(ws, root):
    assert ws.resolve("new/folder") == root.resolve() / "new/folder"


def test_empty_string_is_root(ws, root):
    assert ws.resolve("") == root.resolve()
    assert ws.resolve(".") == root.resolve()
    assert ws.to_rel(root) == ""


def test_dotdot_rejected(ws):
    assert code_of(ws, "../outside.txt") == ErrorCode.PATH_OUTSIDE_WORKSPACE
    assert code_of(ws, "a/../../outside.txt") == ErrorCode.PATH_OUTSIDE_WORKSPACE


def test_dotdot_staying_inside_ok(ws, root):
    assert ws.resolve("a/../b.txt") == root.resolve() / "b.txt"


def test_absolute_path_rejected(ws, root):
    assert code_of(ws, "/etc/passwd") == ErrorCode.PATH_OUTSIDE_WORKSPACE
    assert code_of(ws, str(root / "a.txt")) == ErrorCode.PATH_OUTSIDE_WORKSPACE


def test_symlink_to_outside_rejected(ws, root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, root / "link")
    assert code_of(ws, "link") == ErrorCode.PATH_OUTSIDE_WORKSPACE
    assert code_of(ws, "link/x.txt") == ErrorCode.PATH_OUTSIDE_WORKSPACE


def test_hidden_segment_rejected(ws):
    assert code_of(ws, ".hidden") == ErrorCode.INVALID_ARGUMENT
    assert code_of(ws, "a/.git/config") == ErrorCode.INVALID_ARGUMENT


def test_state_dir_rejected(ws, store):
    store.ensure_state_dir()
    assert code_of(ws, ".file_indexer") == ErrorCode.INVALID_ARGUMENT
    assert code_of(ws, ".file_indexer/index.json") == ErrorCode.INVALID_ARGUMENT


def test_symlink_to_state_dir_rejected(ws, root, store):
    store.ensure_state_dir()
    os.symlink(root / ".file_indexer", root / "innocent")
    assert code_of(ws, "innocent") == ErrorCode.INVALID_ARGUMENT
    assert code_of(ws, "innocent/index.json") == ErrorCode.INVALID_ARGUMENT


@pytest.mark.parametrize("bad", [None, 3, ["a"], "a\x00b"])
def test_invalid_type_or_nul(ws, bad):
    assert code_of(ws, bad) == ErrorCode.INVALID_ARGUMENT


# ============================================================ redact（錯誤訊息不帶絕對路徑）


def test_redact_workspace_paths_become_relative(ws, root):
    msg = f"[Errno 13] Permission denied: '{root}/.file_indexer/index.x.tmp'"
    out = ws.redact(msg)
    assert str(root) not in out
    assert ".file_indexer/index.x.tmp" in out


def test_redact_root_and_outside_paths(ws, root):
    out = ws.redact(f"根目錄 {root}；外部 /etc/passwd 與 /home/someone/x.txt")
    assert str(root) not in out and "/etc/passwd" not in out and "/home/someone" not in out
    assert "（工作區根目錄）" in out and out.count("（工作區外的路徑）") == 2


def test_redact_keeps_relative_paths(ws):
    msg = "目標已有另一個同名檔案：Papers/summary.txt。請先呼叫 create_folder"
    assert ws.redact(msg) == msg


# ============================================================ 不修正參數


def test_whitespace_is_not_stripped(ws, root):
    assert ws.resolve(" a.txt") == root / " a.txt"
    assert ws.resolve("a.txt ") == root / "a.txt "


def test_file_with_leading_space_is_operable(ops, root):
    make(root, " lead.txt", "x")
    (root / "Dst").mkdir()
    r = ops.move_file(" lead.txt", "Dst", "RUN", "agent")
    assert r.ok and r.data["dst"] == "Dst/ lead.txt"
