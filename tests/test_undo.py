"""Undo 規則的測試。"""

from __future__ import annotations

from file_indexer.core.ops import Ops
from file_indexer.core.result import ErrorCode
from tests.conftest import RUN, index_files, log_lines, make, snapshot

RUN2 = "20261120-150000-bbbb"


def setup_files(root, store):
    """建立 demo 風格的初始檔案並重建 index。"""
    make(root, "week1.pdf", "lecture")
    make(root, "paper.txt", "paper")
    make(root, "Papers/summary.txt", "s")
    store.rebuild_index()


def do_run(ops, run_id=RUN, actor="agent"):
    """模擬一次 run：建資料夾、搬兩個檔案。"""
    assert ops.create_folder("AI_Agent/Lectures", run_id, actor).ok
    assert ops.move_file("week1.pdf", "AI_Agent/Lectures", run_id, actor).ok
    assert ops.move_file("paper.txt", "Papers", run_id, actor).ok


def test_undo_move(ops, root, store):
    setup_files(root, store)
    (root / "Lectures").mkdir()
    ops.move_file("week1.pdf", "Lectures", RUN, "agent")
    r = ops.undo_last_action(RUN)
    assert r.ok and r.data == {"undone_seq": 1, "op": "move", "restored": ["week1.pdf"]}
    assert (root / "week1.pdf").exists() and not (root / "Lectures/week1.pdf").exists()
    assert "week1.pdf" in index_files(store)
    last = log_lines(store)[-1]
    assert last["op"] == "undo" and last["target_seq"] == 1 and last["actor"] == "agent" and last["run_id"] == RUN


def test_undo_mkdir(ops, root, store):
    ops.create_folder("A/B/C", RUN, "agent")
    r = ops.undo_last_action(RUN)
    assert r.ok and r.data["op"] == "mkdir" and r.data["restored"] == ["A", "A/B", "A/B/C"]
    assert not (root / "A").exists()


def test_undo_mkdir_keeps_preexisting_parent(ops, root, store):
    (root / "A").mkdir()
    ops.create_folder("A/B", RUN, "agent")
    assert ops.undo_last_action(RUN).ok
    assert (root / "A").is_dir() and not (root / "A/B").exists()


def test_undo_mkdir_nonempty_conflict(ops, root, store):
    ops.create_folder("A/B", RUN, "agent")
    make(root, "A/B/manual.txt")
    before = snapshot(root)
    r = ops.undo_last_action(RUN)
    assert r.error_code == ErrorCode.UNDO_CONFLICT
    assert snapshot(root) == before


def test_undo_mkdir_extra_sibling_conflict(ops, root, store):
    ops.create_folder("A/B", RUN, "agent")
    (root / "A/Other").mkdir()
    before = snapshot(root)
    assert ops.undo_last_action(RUN).error_code == ErrorCode.UNDO_CONFLICT
    assert snapshot(root) == before


def test_undo_move_file_moved_away_conflict(ops, root, store):
    setup_files(root, store)
    (root / "L").mkdir()
    ops.move_file("week1.pdf", "L", RUN, "agent")
    (root / "L/week1.pdf").rename(root / "elsewhere.pdf")
    before = snapshot(root)
    assert ops.undo_last_action(RUN).error_code == ErrorCode.UNDO_CONFLICT
    assert snapshot(root) == before


def test_undo_move_src_occupied_conflict(ops, root, store):
    setup_files(root, store)
    (root / "L").mkdir()
    ops.move_file("week1.pdf", "L", RUN, "agent")
    make(root, "week1.pdf", "new one")
    before = snapshot(root)
    assert ops.undo_last_action(RUN).error_code == ErrorCode.UNDO_CONFLICT
    assert snapshot(root) == before


def test_whole_run_undo_restores_state(ops, root, store):
    setup_files(root, store)
    files_before = snapshot(root)["files"]
    dirs_before = snapshot(root)["dirs"]
    index_before = index_files(store)
    do_run(ops)
    r = ops.undo_run(RUN)
    assert r.ok and r.data["undone"] == [3, 2, 1] and r.data["remaining"] == []
    after = snapshot(root)
    assert after["files"] == files_before
    assert after["dirs"] == dirs_before
    assert index_files(store) == index_before
    assert all(e["actor"] == "human" for e in log_lines(store) if e["op"] == "undo")
    assert store.pending_ops(RUN) == []


def test_undo_without_run_picks_latest(ops, root, store):
    setup_files(root, store)
    ops.create_folder("Old", RUN, "agent")
    ops.create_folder("New", RUN2, "agent")
    r = ops.undo_run()
    assert r.ok and r.data["run_id"] == RUN2
    assert (root / "Old").exists() and not (root / "New").exists()
    r2 = ops.undo_run()
    assert r2.ok and r2.data["run_id"] == RUN
    assert ops.undo_run().error_code == ErrorCode.UNDO_NOTHING


def test_undo_without_run_uses_max_pending_seq(ops, root, store):
    """RUN2 已完全還原後，seq 較大的未還原紀錄屬於 RUN。"""
    ops.create_folder("A", RUN, "agent")
    ops.create_folder("B", RUN2, "agent")
    ops.create_folder("C", RUN, "agent")
    assert ops.undo_run().data["run_id"] == RUN


def test_undo_nothing(ops):
    assert ops.undo_run().error_code == ErrorCode.UNDO_NOTHING
    assert ops.undo_run("nope").error_code == ErrorCode.UNDO_NOTHING
    assert ops.undo_last_action(RUN).error_code == ErrorCode.UNDO_NOTHING


def test_agent_scope_only_current_run(ops, root, store):
    ops.create_folder("Previous", RUN2, "agent")
    r = ops.undo_last_action(RUN)
    assert r.error_code == ErrorCode.UNDO_NOTHING
    assert (root / "Previous").exists()


def test_agent_lifo(ops, root, store):
    setup_files(root, store)
    do_run(ops)
    assert ops.undo_last_action(RUN).data["undone_seq"] == 3
    assert ops.undo_last_action(RUN).data["undone_seq"] == 2
    assert ops.undo_last_action(RUN).data["undone_seq"] == 1


def test_agent_undo_limit(ws, store, root):
    ops = Ops(ws, store, undo_limit=3)
    for name in "ABCD":
        ops.create_folder(name, RUN, "agent")
    for _ in range(3):
        assert ops.undo_last_action(RUN).ok
    r = ops.undo_last_action(RUN)
    assert r.error_code == ErrorCode.UNDO_LIMIT
    assert (root / "A").exists()
    assert store.count_undos(RUN, "agent") == 3


def test_human_undo_not_counted_for_agent(ops, root, store):
    for name in "ABCD":
        ops.create_folder(name, RUN, "agent")
    ops.undo_last_action(RUN, actor="human")
    for _ in range(3):
        assert ops.undo_last_action(RUN).ok


def test_undo_records_cannot_be_undone(ops, root, store):
    ops.create_folder("A", RUN, "agent")
    ops.undo_last_action(RUN)
    # 唯一的動作已被還原；undo 紀錄本身不在待還原清單
    assert ops.undo_last_action(RUN).error_code == ErrorCode.UNDO_NOTHING
    assert ops.undo_run(RUN).error_code == ErrorCode.UNDO_NOTHING
    assert not (root / "A").exists()


def test_partial_failure_report(ops, root, store):
    setup_files(root, store)
    do_run(ops)  # seq 1 mkdir, 2 move week1, 3 move paper
    make(root, "AI_Agent/Lectures/manual.txt")  # 讓 mkdir 的還原失敗
    r = ops.undo_run(RUN)
    assert not r.ok and r.error_code == ErrorCode.UNDO_CONFLICT
    assert r.data["undone"] == [3, 2]
    assert r.data["failed"]["seq"] == 1 and r.data["failed"]["code"] == ErrorCode.UNDO_CONFLICT
    assert r.data["remaining"] == []


def test_partial_failure_stops_at_first(ops, root, store):
    setup_files(root, store)
    do_run(ops)
    (root / "Papers/paper.txt").rename(root / "gone.txt")  # seq 3 衝突
    r = ops.undo_run(RUN)
    assert not r.ok
    assert r.data["undone"] == [] and r.data["failed"]["seq"] == 3 and r.data["remaining"] == [2, 1]


# ============================================================ 竄改過的 log 也不能讓 undo 離開工作區


import pytest


@pytest.mark.parametrize("bad", ["../outside", "", "a/../../outside", "/abs", 3])
def test_undo_mkdir_with_tampered_path_is_conflict(ops, root, store, bad):
    outside = root.parent / "outside"
    outside.mkdir()
    store.append_log({"run_id": RUN, "actor": "agent", "op": "mkdir", "created": [bad]})
    r = ops.undo_run(RUN, actor="human")
    assert r.error_code == ErrorCode.UNDO_CONFLICT
    assert outside.is_dir() and root.is_dir()
    assert not any(e.get("op") == "undo" for e in store.read_log())


def test_undo_mkdir_through_symlink_is_conflict(ops, root, store):
    (root / "real").mkdir()
    (root / "link").symlink_to(root / "real", target_is_directory=True)
    store.append_log({"run_id": RUN, "actor": "agent", "op": "mkdir", "created": ["link"]})
    r = ops.undo_run(RUN, actor="human")
    assert r.error_code == ErrorCode.UNDO_CONFLICT
    assert (root / "real").is_dir() and (root / "link").is_symlink()
