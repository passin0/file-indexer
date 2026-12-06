"""core.ops 唯讀操作、create_folder 與 move_file 的測試。"""

from __future__ import annotations

import os
import shutil

import pytest

from file_indexer.core.ops import Ops
from file_indexer.core.result import ErrorCode, OpError
from tests.conftest import FIXTURES, RUN, index_files, log_lines, make, snapshot

# ============================================================ scan_files


def test_scan_sorted_and_skips_hidden(ops, root):
    make(root, "b.txt")
    make(root, "a.md")
    make(root, "Z/c.pdf")
    make(root, ".hidden.txt")
    make(root, ".dir/x.txt")
    os.symlink(root / "b.txt", root / "link.txt")
    r = ops.scan_files()
    assert r.ok
    assert [f["path"] for f in r.data["files"]] == ["Z/c.pdf", "a.md", "b.txt"]
    assert r.data["folders"] == ["Z"]
    assert r.data["total_files"] == 3
    assert r.data["truncated"] is False
    assert r.data["files"][0] == {"path": "Z/c.pdf", "ext": ".pdf", "size_bytes": 1, "supported": True}


def test_scan_ext_lowercase_and_supported(ops, root):
    make(root, "A.PDF")
    make(root, "photos.zip")
    files = {f["path"]: f for f in ops.scan_files().data["files"]}
    assert files["A.PDF"]["ext"] == ".pdf" and files["A.PDF"]["supported"] is True
    assert files["photos.zip"]["supported"] is False


def test_scan_subdir(ops, root):
    make(root, "a.txt")
    make(root, "Sub/b.txt")
    make(root, "Sub/Deep/c.txt")
    r = ops.scan_files("Sub")
    assert [f["path"] for f in r.data["files"]] == ["Sub/Deep/c.txt", "Sub/b.txt"]
    assert r.data["folders"] == ["Sub/Deep"]


def test_scan_files_truncated(ws, store, root):
    small = Ops(ws, store, scan_max_files=3)
    for i in range(5):
        make(root, f"f{i}.txt")
    r = small.scan_files()
    assert len(r.data["files"]) == 3
    assert r.data["total_files"] == 5
    assert r.data["truncated"] is True


def test_scan_folders_truncated(ws, store, root):
    small = Ops(ws, store, scan_max_files=3)
    make(root, "only.txt")
    for i in range(5):
        (root / f"d{i}").mkdir()
    r = small.scan_files()
    assert len(r.data["folders"]) == 3
    assert r.data["truncated"] is True


@pytest.mark.parametrize(
    "arg,code",
    [("missing", ErrorCode.NOT_FOUND), ("a.txt", ErrorCode.NOT_A_DIRECTORY), ("../x", ErrorCode.PATH_OUTSIDE_WORKSPACE), (".h", ErrorCode.INVALID_ARGUMENT)],
)
def test_scan_errors(ops, root, arg, code):
    make(root, "a.txt")
    r = ops.scan_files(arg)
    assert not r.ok and r.error_code == code


# ============================================================ parse_content


def test_parse_txt_and_md(ops, root):
    make(root, "a.txt", "hello\n\n   world\t!")
    make(root, "b.md", "# 標題\n內容")
    r = ops.parse_content("a.txt")
    assert r.ok and r.data["text"] == "hello world !"
    assert r.data["truncated"] is False and r.data["warning"] is None
    assert ops.parse_content("b.md").data["text"] == "# 標題 內容"


def test_parse_invalid_utf8_replaced(ops, root):
    make(root, "bad.txt", b"ok \xff\xfe end")
    r = ops.parse_content("bad.txt")
    assert r.ok and "�" in r.data["text"]


def test_parse_pdf_text(ops, root):
    shutil.copy(FIXTURES / "text.pdf", root / "paper.pdf")
    r = ops.parse_content("paper.pdf")
    assert r.ok
    assert "ReAct agents interleave reasoning and acting." in r.data["text"]
    assert r.data["warning"] is None


def test_parse_uppercase_ext(ops, root):
    shutil.copy(FIXTURES / "text.pdf", root / "PAPER.PDF")
    make(root, "NOTE.TXT", "upper")
    assert ops.parse_content("PAPER.PDF").ok
    assert ops.parse_content("NOTE.TXT").data["text"] == "upper"


def test_parse_truncates_to_500(ops, root):
    make(root, "long.txt", "字" * 800)
    r = ops.parse_content("long.txt")
    assert r.data["chars"] == 500 and len(r.data["text"]) == 500
    assert r.data["truncated"] is True


def test_parse_unsupported(ops, root):
    make(root, "photos.zip", b"PK\x03\x04")
    r = ops.parse_content("photos.zip")
    assert r.error_code == ErrorCode.UNSUPPORTED_TYPE


def test_parse_broken_pdf(ops, root):
    make(root, "scan_0412.pdf", os.urandom(2048))
    r = ops.parse_content("scan_0412.pdf")
    assert not r.ok and r.error_code == ErrorCode.PARSE_FAILED


def test_parse_pdf_without_text(ops, root):
    shutil.copy(FIXTURES / "no_text.pdf", root / "image.pdf")
    r = ops.parse_content("image.pdf")
    assert r.ok and r.data["text"] == "" and r.data["warning"] == "NO_TEXT"


@pytest.mark.parametrize(
    "arg,code",
    [("nope.txt", ErrorCode.NOT_FOUND), ("D", ErrorCode.NOT_A_FILE), ("/etc/passwd", ErrorCode.PATH_OUTSIDE_WORKSPACE), (5, ErrorCode.INVALID_ARGUMENT)],
)
def test_parse_errors(ops, root, arg, code):
    (root / "D").mkdir()
    assert ops.parse_content(arg).error_code == code


# ============================================================ search_index


@pytest.fixture
def indexed(ops, store, root):
    for rel in ["paper_reflection.txt", "Papers/summary.txt", "AI_Agent/Lectures/week1.pdf", "AI_Agent2/x.txt", "AI_Agent/paper_a.pdf"]:
        make(root, rel)
    store.rebuild_index()
    return ops


def paths(r):
    return [m["path"] for m in r.data["matches"]]


def test_search_no_filter_returns_all(indexed):
    r = indexed.search_index()
    assert r.data["total"] == 5 and r.data["truncated"] is False


def test_search_keyword_matches_basename_only(indexed):
    assert paths(indexed.search_index(keyword="PAPER")) == ["AI_Agent/paper_a.pdf", "paper_reflection.txt"]


def test_search_category_prefix(indexed):
    assert paths(indexed.search_index(category="AI_Agent")) == ["AI_Agent/Lectures/week1.pdf", "AI_Agent/paper_a.pdf"]
    assert paths(indexed.search_index(category="Papers")) == ["Papers/summary.txt"]


def test_search_both(indexed):
    assert paths(indexed.search_index(keyword="paper", category="AI_Agent")) == ["AI_Agent/paper_a.pdf"]


def test_search_invalid_and_corrupt(indexed, store):
    assert indexed.search_index(keyword=3).error_code == ErrorCode.INVALID_ARGUMENT
    store.index_path.write_text("broken", encoding="utf-8")
    assert indexed.search_index().error_code == ErrorCode.IO_ERROR


# ============================================================ create_folder


def test_create_folder_multilevel(ops, root, store):
    make(root, "AI_Agent/keep.txt")
    r = ops.create_folder("AI_Agent/Lectures/Week1", RUN, "agent")
    assert r.ok
    assert r.data == {"path": "AI_Agent/Lectures/Week1", "created": ["AI_Agent/Lectures", "AI_Agent/Lectures/Week1"], "already_existed": False}
    assert (root / "AI_Agent/Lectures/Week1").is_dir()
    log = log_lines(store)
    assert log[0]["op"] == "mkdir" and log[0]["created"] == r.data["created"] and log[0]["run_id"] == RUN


def test_create_folder_repeat(ops, store):
    ops.create_folder("Papers", RUN, "agent")
    r = ops.create_folder("Papers", RUN, "agent")
    assert r.ok and r.data["already_existed"] is True and r.data["created"] == []
    assert len(log_lines(store)) == 1


def test_create_folder_empty_string(ops):
    assert ops.create_folder("", RUN, "agent").error_code == ErrorCode.INVALID_ARGUMENT


def test_create_folder_segment_is_file(ops, root, store):
    make(root, "a.txt")
    before = snapshot(root)
    assert ops.create_folder("a.txt/sub", RUN, "agent").error_code == ErrorCode.NOT_A_DIRECTORY
    assert ops.create_folder("a.txt", RUN, "agent").error_code == ErrorCode.NOT_A_DIRECTORY
    assert snapshot(root) == before


def test_create_folder_outside_and_hidden(ops):
    assert ops.create_folder("../x", RUN, "agent").error_code == ErrorCode.PATH_OUTSIDE_WORKSPACE
    assert ops.create_folder(".x", RUN, "agent").error_code == ErrorCode.INVALID_ARGUMENT


def test_create_folder_log_failure_removes_dirs(ops, root, store, monkeypatch):
    def boom(entry):
        raise OpError(ErrorCode.IO_ERROR, "disk full")

    monkeypatch.setattr(store, "append_log", boom)
    r = ops.create_folder("A/B", RUN, "agent")
    assert r.error_code == ErrorCode.IO_ERROR
    assert not (root / "A").exists()


# ============================================================ move_file


@pytest.fixture
def moveable(ops, store, root):
    make(root, "week1.pdf", "lecture")
    make(root, "summary.txt", "s")
    make(root, "Papers/summary.txt", "other")
    (root / "Lectures").mkdir()
    store.rebuild_index()
    return ops


def test_move_success(moveable, root, store):
    r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    assert r.ok and r.data == {"src": "week1.pdf", "dst": "Lectures/week1.pdf", "seq": 1}
    assert (root / "Lectures/week1.pdf").read_text() == "lecture"
    assert not (root / "week1.pdf").exists()
    files = index_files(store)
    assert "week1.pdf" not in files
    assert files["Lectures/week1.pdf"]["category"] == "Lectures"
    assert log_lines(store)[-1] == {**log_lines(store)[-1], "op": "move", "src": "week1.pdf", "dst": "Lectures/week1.pdf", "actor": "agent"}


def test_move_to_root(moveable, root):
    r = moveable.move_file("Papers/summary.txt", "", RUN, "agent")
    assert r.error_code == ErrorCode.ALREADY_EXISTS  # 根目錄已有 summary.txt
    (root / "summary.txt").rename(root / "Lectures/summary.txt")
    assert moveable.move_file("Papers/summary.txt", "", RUN, "agent").ok


@pytest.mark.parametrize(
    "src,dst,code",
    [
        ("missing.pdf", "Lectures", ErrorCode.NOT_FOUND),
        ("Lectures", "Papers", ErrorCode.NOT_A_FILE),
        ("week1.pdf", "Nope", ErrorCode.NOT_FOUND),
        ("week1.pdf", "summary.txt", ErrorCode.NOT_A_DIRECTORY),
        ("summary.txt", "Papers", ErrorCode.ALREADY_EXISTS),
        ("Papers/summary.txt", "Papers", ErrorCode.INVALID_ARGUMENT),  # 已在目標資料夾內
        ("week1.pdf", "../out", ErrorCode.PATH_OUTSIDE_WORKSPACE),
        ("/etc/passwd", "Lectures", ErrorCode.PATH_OUTSIDE_WORKSPACE),
        ("week1.pdf", ".hidden", ErrorCode.INVALID_ARGUMENT),
        (None, "Lectures", ErrorCode.INVALID_ARGUMENT),
    ],
)
def test_move_errors_leave_no_change(moveable, root, src, dst, code):
    before = snapshot(root)
    r = moveable.move_file(src, dst, RUN, "agent")
    assert not r.ok and r.error_code == code
    assert r.error["message"]
    assert snapshot(root) == before


def test_move_not_found_suggests_create_folder(moveable):
    r = moveable.move_file("week1.pdf", "Nope", RUN, "agent")
    assert "create_folder" in r.error["message"]


def test_move_permission_denied(moveable, root):
    if os.geteuid() == 0:
        pytest.skip("root 不受檔案權限限制")
    os.chmod(root / "Lectures", 0o500)
    try:
        before = snapshot(root)
        r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
        assert r.error_code == ErrorCode.PERMISSION_DENIED
        assert snapshot(root) == before
    finally:
        os.chmod(root / "Lectures", 0o700)


def test_move_index_failure_rolls_back(moveable, root, store, monkeypatch):
    before = snapshot(root)

    def boom(index):
        raise OpError(ErrorCode.IO_ERROR, "disk full")

    monkeypatch.setattr(store, "save_index", boom)
    r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    assert r.error_code == ErrorCode.IO_ERROR
    assert snapshot(root) == before


def test_move_log_failure_rolls_back(moveable, root, store, monkeypatch):
    before = snapshot(root)
    index_before = store.load_index()["files"]

    def boom(entry):
        raise OpError(ErrorCode.IO_ERROR, "disk full")

    monkeypatch.setattr(store, "append_log", boom)
    r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    assert r.error_code == ErrorCode.IO_ERROR
    after = snapshot(root)
    assert after["files"] == before["files"]
    assert after["log"] == before["log"]
    # index 的 files 回到原狀（updated_at 會更新，所以只比 files）
    assert store.load_index()["files"] == index_before


def test_move_corrupt_index_does_not_move(moveable, root, store):
    store.index_path.write_text("broken", encoding="utf-8")
    r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    assert r.error_code == ErrorCode.IO_ERROR
    assert (root / "week1.pdf").exists()


def test_ops_never_raise_on_unexpected(ops, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(ops.store, "load_index", boom)
    r = ops.search_index()
    assert not r.ok and r.error_code == ErrorCode.IO_ERROR


# ============================================================ 錯誤訊息不帶絕對路徑


def _assert_no_abs_path(r, root):
    text = r.to_json()
    assert str(root) not in text
    assert str(root.parent) not in text


def test_move_index_oserror_message_has_no_abs_path(moveable, root, store, monkeypatch):
    before = snapshot(root)

    def boom(index):
        raise PermissionError(13, "Permission denied", str(root / ".file_indexer" / "index.tmp"))

    monkeypatch.setattr(store, "save_index", boom)
    r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    assert r.error_code == ErrorCode.IO_ERROR
    _assert_no_abs_path(r, root)
    assert snapshot(root) == before


def test_move_readonly_state_dir_message_has_no_abs_path(moveable, root):
    if os.geteuid() == 0:
        pytest.skip("root 不受檔案權限限制")
    state = root / ".file_indexer"
    os.chmod(state, 0o500)
    try:
        r = moveable.move_file("week1.pdf", "Lectures", RUN, "agent")
    finally:
        os.chmod(state, 0o700)
    assert r.error_code == ErrorCode.IO_ERROR
    _assert_no_abs_path(r, root)
    assert (root / "week1.pdf").exists()


def test_unexpected_oserror_at_boundary_has_no_abs_path(ops, root, monkeypatch):
    def boom(*a, **k):
        raise OSError(5, "Input/output error", str(root / "a.txt"))

    monkeypatch.setattr("file_indexer.core.ops.walk_visible", boom)
    r = ops.scan_files()
    assert not r.ok
    _assert_no_abs_path(r, root)


def test_unexpected_exception_message_redacted(ops, root, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"bug near {root}/x.txt and /opt/private")

    monkeypatch.setattr("file_indexer.core.ops.walk_visible", boom)
    r = ops.scan_files()
    assert r.error_code == ErrorCode.IO_ERROR
    _assert_no_abs_path(r, root)
    assert "/opt/private" not in r.error["message"]
