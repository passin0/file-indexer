"""Store（index 與 action log）的測試。"""

from __future__ import annotations

import re

import pytest

from file_indexer.core.result import ErrorCode, OpError
from file_indexer.core.store import new_run_id, utc_now
from tests.conftest import RUN, make


def test_missing_index_returns_empty(store):
    idx = store.load_index()
    assert idx["files"] == {}
    assert not store.state_dir.exists()  # 讀取不建立狀態目錄


def test_save_and_load_roundtrip(store):
    data = {"files": {"a.txt": {"category": "", "ext": ".txt", "size_bytes": 1, "indexed_at": utc_now()}}}
    store.save_index(data)
    loaded = store.load_index()
    assert loaded["files"] == data["files"]
    assert loaded["version"] == 1
    assert loaded["updated_at"].endswith("Z")


def test_save_leaves_no_temp_file(store):
    store.save_index({"files": {}})
    store.save_index({"files": {}})
    names = sorted(p.name for p in store.state_dir.iterdir())
    assert names == ["index.json", "runs"]


def test_corrupt_index_load_fails(store):
    store.ensure_state_dir()
    store.index_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(OpError) as exc:
        store.load_index()
    assert exc.value.code == ErrorCode.IO_ERROR
    assert "index rebuild" in exc.value.message


def test_corrupt_index_rebuild_recovers(store, root):
    make(root, "a.txt")
    store.ensure_state_dir()
    store.index_path.write_text("{not json", encoding="utf-8")
    result = store.rebuild_index()
    assert result["recovered"] is True
    assert result["added"] == 1
    assert list(store.load_index()["files"]) == ["a.txt"]


def test_state_dir_created_on_demand(store):
    assert not store.state_dir.exists()
    path = store.trace_path(RUN)
    assert store.runs_dir.is_dir()
    assert path == store.runs_dir / f"{RUN}.jsonl"


def test_seq_increments(store):
    s1 = store.append_log({"run_id": RUN, "actor": "agent", "op": "mkdir", "created": ["A"]})
    s2 = store.append_log({"run_id": RUN, "actor": "agent", "op": "mkdir", "created": ["B"]})
    log = store.read_log()
    assert (s1, s2) == (1, 2)
    assert [e["seq"] for e in log] == [1, 2]
    assert log[0]["ts"].endswith("Z")


def test_rebuild_adds_removes_and_skips_hidden(store, root):
    make(root, "a.txt")
    make(root, "Papers/b.PDF")
    make(root, ".hidden.txt")
    make(root, ".secret/c.txt")
    r1 = store.rebuild_index()
    assert (r1["added"], r1["removed"], r1["recovered"]) == (2, 0, False)
    files = store.load_index()["files"]
    assert sorted(files) == ["Papers/b.PDF", "a.txt"]
    assert files["Papers/b.PDF"]["category"] == "Papers"
    assert files["Papers/b.PDF"]["ext"] == ".pdf"
    assert files["a.txt"]["category"] == ""

    (root / "a.txt").unlink()
    make(root, "new.md")
    r2 = store.rebuild_index()
    assert (r2["added"], r2["removed"]) == (1, 1)
    r3 = store.rebuild_index()
    assert (r3["added"], r3["removed"]) == (0, 0)


def test_pending_ops_excludes_undone(store):
    store.append_log({"run_id": RUN, "actor": "agent", "op": "mkdir", "created": ["A"]})
    store.append_log({"run_id": RUN, "actor": "agent", "op": "move", "src": "a", "dst": "A/a"})
    store.append_log({"run_id": "other", "actor": "agent", "op": "mkdir", "created": ["B"]})
    store.append_log({"run_id": RUN, "actor": "human", "op": "undo", "target_seq": 2})
    assert [e["seq"] for e in store.pending_ops()] == [1, 3]
    assert [e["seq"] for e in store.pending_ops(RUN)] == [1]


def test_run_id_format():
    assert re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{4}", new_run_id())
