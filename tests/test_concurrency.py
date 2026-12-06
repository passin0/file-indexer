"""同一則訊息有多個變更呼叫（ToolNode 同時執行）時，log 與 index 不得損壞。"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.messages import AIMessage

from file_indexer.agent.runner import run_agent
from file_indexer.config import Config
from file_indexer.core import ops as ops_mod
from file_indexer.core.store import Store
from file_indexer.core.workspace import Workspace
from tests.conftest import RUN, index_files, log_lines, make
from tests.test_agent_tools import FakeToolModel

N = 12


@pytest.fixture
def slow_store(monkeypatch):
    """拉長讀取 index 與 log 的時間，放大「讀取 → 寫回」之間的空窗。"""
    load_index, read_log = Store.load_index, Store.read_log

    def slow_load(self):
        data = load_index(self)
        time.sleep(0.01)
        return data

    def slow_read(self):
        data = read_log(self)
        time.sleep(0.01)
        return data

    monkeypatch.setattr(Store, "load_index", slow_load)
    monkeypatch.setattr(Store, "read_log", slow_read)


def visible_files(root) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() and ".file_indexer" not in p.parts}


def assert_consistent(root, store, expected_ops: int) -> None:
    log = log_lines(store)
    seqs = [e["seq"] for e in log]
    assert seqs == list(range(1, expected_ops + 1)), seqs
    assert set(index_files(store)) == visible_files(root)


def run_together(calls) -> list:
    barrier = threading.Barrier(len(calls))

    def go(fn):
        barrier.wait()
        return fn()

    with ThreadPoolExecutor(max_workers=len(calls)) as pool:
        return list(pool.map(go, calls))


def test_b01_concurrent_moves(ops, store, root, slow_store):
    names = [f"f{i:02d}.txt" for i in range(N)]
    for n in names:
        make(root, n)
    (root / "Papers").mkdir()
    store.rebuild_index()
    before = visible_files(root)

    results = run_together([lambda n=n: ops.move_file(n, "Papers", RUN, "agent") for n in names])

    assert all(r.ok for r in results), [r.error for r in results if not r.ok]
    assert_consistent(root, store, N)
    assert sorted(r.data["seq"] for r in results) == list(range(1, N + 1))
    undo = ops.undo_run(RUN)
    assert undo.ok, undo.error
    assert visible_files(root) == before
    assert set(index_files(store)) == before


def test_b02_concurrent_mkdir_and_moves(ops, store, root, slow_store):
    names = [f"g{i:02d}.md" for i in range(N)]
    for n in names:
        make(root, n)
    (root / "Lectures").mkdir()
    store.rebuild_index()
    before_files, before_dirs = visible_files(root), {p.name for p in root.iterdir() if p.is_dir()}

    calls = [lambda n=n: ops.move_file(n, "Lectures", RUN, "agent") for n in names]
    calls += [lambda d=d: ops.create_folder(d, RUN, "agent") for d in ("A", "B", "C")]
    results = run_together(calls)

    assert all(r.ok for r in results), [r.error for r in results if not r.ok]
    assert_consistent(root, store, N + 3)
    assert ops.undo_run(RUN).ok
    assert visible_files(root) == before_files
    assert {p.name for p in root.iterdir() if p.is_dir()} == before_dirs


def test_b03_parallel_tool_calls_through_agent(root, slow_store):
    names = [f"h{i:02d}.txt" for i in range(8)]
    for n in names:
        make(root, n, "Abstract")
    (root / "Papers").mkdir()
    calls = [{"name": "move_file", "args": {"src": n, "dst_dir": "Papers"}, "id": f"c{i}", "type": "tool_call"} for i, n in enumerate(names)]
    model = FakeToolModel(messages=iter([AIMessage(content="", tool_calls=calls), AIMessage(content="完成")]))

    out = run_agent(Config(workspace=str(root), final_check=False), "整理", model=model)
    ws = Workspace(root)
    store = Store(ws)

    evs = [json.loads(line) for line in out.trace_path.read_text(encoding="utf-8").splitlines() if line]
    tool_events = [e for e in evs if e["event"] == "tool_call"]
    assert len(tool_events) == len(names) and all(e["ok"] for e in tool_events)
    moves = [e for e in log_lines(store) if e["op"] == "move"]
    assert len(moves) == len(names)
    seqs = [e["seq"] for e in log_lines(store)]
    assert len(seqs) == len(set(seqs)) and seqs == sorted(seqs)
    assert set(index_files(store)) == visible_files(root)
    undo = ops_mod.Ops(ws, store).undo_run(out.run_id)  # 與 CLI undo 相同的路徑
    assert undo.ok, undo.error
    assert visible_files(root) == set(names)


def test_b04_all_mutating_ops_share_one_lock(ops, monkeypatch):
    seen = []

    class SpyLock:
        def __enter__(self):
            seen.append("enter")

        def __exit__(self, *exc):
            seen.append("exit")
            return False

    monkeypatch.setattr(ops_mod, "_MUTATION_LOCK", SpyLock())
    ops.create_folder("X", RUN, "agent")
    ops.move_file("nope.txt", "X", RUN, "agent")
    ops.undo_last_action(RUN, "agent")
    ops.undo_run(RUN)
    assert seen == ["enter", "exit"] * 4
