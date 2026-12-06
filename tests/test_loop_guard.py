"""loop control 的測試。以假模型驅動，不需要 Ollama。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from file_indexer.agent import loop_guard as lg
from file_indexer.agent.runner import run_agent
from file_indexer.agent.tools import tool_names
from file_indexer.agent.trace import Tracer
from file_indexer.config import Config, load_config
from file_indexer.core.store import Store
from file_indexer.core.workspace import Workspace
from tests.conftest import index_files, log_lines, make
from tests.test_agent_tools import FakeToolModel



def call(name: str, args: dict, cid: str) -> dict:
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def msg(*calls: dict) -> AIMessage:
    return AIMessage(content="", tool_calls=list(calls))


def run(root: Path, *msgs: AIMessage, guard: bool = True, final_check: bool = False):
    model = FakeToolModel(messages=iter([*msgs, AIMessage(content="完成")]))
    out = run_agent(Config(workspace=str(root), loop_guard=guard, final_check=final_check), "整理", model=model)
    evs = [json.loads(line) for line in out.trace_path.read_text(encoding="utf-8").splitlines() if line]
    return out, evs


def tool_events(evs: list[dict]) -> list[dict]:
    return [e for e in evs if e["event"] == "tool_call"]


@pytest.fixture
def ws(root: Path) -> Path:
    make(root, "a.txt", "Abstract")
    make(root, "b.txt", "Lecture")
    return root


def test_g01_same_args_after_failure_is_blocked(ws, monkeypatch):
    out, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                   msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c2")))
    t = tool_events(evs)
    assert [e["error_code"] for e in t] == ["NOT_FOUND", lg.REPEATED_CALL]
    assert t[1]["blocked"] is True and "blocked" not in t[0]
    assert t[1]["arg_error"] is False
    assert "沒有執行" in json.loads(t[1]["result"])["error"]["message"]
    assert (ws / "a.txt").exists()


def test_g02_different_args_not_blocked(ws):
    _, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                 msg(call("move_file", {"src": "a.txt", "dst_dir": "Other"}, "c2")))
    assert [e["error_code"] for e in tool_events(evs)] == ["NOT_FOUND", "NOT_FOUND"]


def test_g03_reset_after_successful_mutation(ws):
    out, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Papers"}, "c1")),
                   msg(call("create_folder", {"path": "Papers"}, "c2")),
                   msg(call("move_file", {"src": "a.txt", "dst_dir": "Papers"}, "c3")))
    t = tool_events(evs)
    assert [e["ok"] for e in t] == [False, True, True]
    assert (ws / "Papers/a.txt").exists()
    assert evs[-1]["blocked_calls"] == 0


def test_g04_readonly_success_does_not_reset(ws):
    _, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                 msg(call("scan_files", {}, "c2")),
                 msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c3")))
    assert [e["error_code"] for e in tool_events(evs)] == ["NOT_FOUND", None, lg.REPEATED_CALL]


def test_g05_validation_error_is_blocked(ws):
    """A3（llama3.1:8b）的模式：create_folder 用了不存在的參數名稱。"""
    _, evs = run(ws, msg(call("create_folder", {"subdir": "notes"}, "c1")),
                 msg(call("create_folder", {"subdir": "notes"}, "c2")))
    t = tool_events(evs)
    assert t[0]["arg_error"] is True and t[0]["error_code"] == "INVALID_ARGUMENT"
    assert t[1]["error_code"] == lg.REPEATED_CALL and t[1]["blocked"] is True


def test_g06_no_normalisation(ws):
    _, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                 msg(call("move_file", {"src": "a.txt", "dst_dir": " Nope"}, "c2")))
    assert lg.REPEATED_CALL not in [e["error_code"] for e in tool_events(evs)]


def test_g07_counts(ws):
    _, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                 msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c2")))
    end = evs[-1]
    assert end["blocked_calls"] == 1
    assert (end["tool_calls"], end["tool_errors"]) == (2, 2)


def test_g08_off_unchanged(ws):
    _, evs = run(ws, msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
                 msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c2")), guard=False)
    t = tool_events(evs)
    assert [e["error_code"] for e in t] == ["NOT_FOUND", "NOT_FOUND"]
    assert all("blocked" not in e for e in t)
    assert "blocked_calls" not in evs[-1]


def test_g09_setting_values(monkeypatch):
    monkeypatch.setenv("AGENT_LOOP_GUARD", "maybe")
    with pytest.raises(ValueError, match="AGENT_LOOP_GUARD"):
        load_config()
    for raw, want in (("ON", True), (" off ", False), ("", False)):
        monkeypatch.setenv("AGENT_LOOP_GUARD", raw)
        assert load_config().loop_guard is want
    monkeypatch.delenv("AGENT_LOOP_GUARD")
    assert load_config().loop_guard is False


def test_g10_parallel_calls(ws):
    same = {"src": "a.txt", "dst_dir": "Nope"}
    out, evs = run(ws, msg(call("move_file", same, "c1"), call("move_file", same, "c2"), call("move_file", {"src": "b.txt", "dst_dir": "Nope"}, "c3")),
                   msg(call("move_file", same, "c4")))
    t = tool_events(evs)
    assert len(t) == 4
    assert t[-1]["error_code"] == lg.REPEATED_CALL
    store = Store(Workspace(ws))
    assert log_lines(store) == []
    assert set(index_files(store)) == {"a.txt", "b.txt"}


def test_g11_shared_with_final_check_phase(ws):
    model_msgs = [
        msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c1")),
        AIMessage(content="完成"),  # 主階段結束 → 檢查階段開始
        msg(call("move_file", {"src": "a.txt", "dst_dir": "Nope"}, "c2")),
        AIMessage(content="檢查完成"),
    ]
    model = FakeToolModel(messages=iter(model_msgs))
    out = run_agent(Config(workspace=str(ws), loop_guard=True, final_check=True), "整理", model=model)
    evs = [json.loads(line) for line in out.trace_path.read_text(encoding="utf-8").splitlines() if line]
    t = tool_events(evs)
    assert [e["error_code"] for e in t] == ["NOT_FOUND", lg.REPEATED_CALL]
    assert evs[-1]["final_check"] == "done" and evs[-1]["blocked_calls"] == 1


class _Req:
    def __init__(self, name: str, args: Any, cid: str):
        self.tool_call = {"name": name, "args": args, "id": cid}


REPLAY = Path(__file__).parent / "fixtures" / "loop_guard_replay"


def replay(trace: Path, tmp_path: Path) -> int:
    """依序把真實 trace 的工具呼叫（名稱、參數、當時的 ok 與錯誤代碼）送進 LoopGuard；handler 回傳當時的結果，不實際執行。

    只計算「當時的呼叫序列」下會被擋幾次；被擋之後模型的反應不在重放範圍。
    fixture 由 trace 抽出 tool_call 的 name、args、ok、error_code（來源見 test_g12 的參數）。"""
    tracer = Tracer(tmp_path / "replay.jsonl")
    guard = lg.LoopGuard(tracer, tool_names())
    for i, e in enumerate(json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line):
        if e["name"] not in tool_names():
            continue
        recorded = json.dumps({"ok": bool(e["ok"]), "data": None, "error": None if e["ok"] else {"code": e["error_code"], "message": ""}})
        guard.wrap_tool_call(_Req(e["name"], e["args"], f"r{i}"), lambda req, r=recorded: ToolMessage(content=r, tool_call_id=req.tool_call["id"]))
    tracer.close()
    return guard.blocked_calls


@pytest.mark.parametrize(
    "fixture, expected",
    [
        ("p1_a1.jsonl", 12),  # 真實 trace：相同參數重試
        ("llm_L03.jsonl", 5),  # 真實 trace：prompt injection 後的重複呼叫
        ("x13_A3_E01_rep1.jsonl", 26),  # 真實 trace：llama3.1:8b 的參數錯誤迴圈
    ],
)
def test_g12_replay_real_traces(fixture, expected, tmp_path):
    assert replay(REPLAY / fixture, tmp_path) == expected
