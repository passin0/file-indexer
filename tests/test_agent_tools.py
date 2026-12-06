"""Adapter（agent/tools.py）、trace callback 與 runner 的測試；不需要 Ollama。"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from file_indexer.agent.runner import STATUS_COMPLETED, STATUS_MAX_STEPS, recursion_limit, run_agent
from file_indexer.agent.tools import build_tools, tool_names
from file_indexer.agent.trace import TraceCallbackHandler, Tracer
from file_indexer.config import Config
from file_indexer.core.result import ErrorCode
from tests.conftest import RUN, log_lines, make


class FakeToolModel(GenericFakeChatModel):
    """依序回傳預先寫好的訊息；bind_tools 不做事。"""

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolModel":
        return self


def ai_call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    """產生一則呼叫工具的 AIMessage。"""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


@pytest.fixture
def tools(ws, store, root):
    make(root, "a.txt", "hello")
    make(root, "photos.zip", b"PK")
    (root / "Docs").mkdir()
    store.rebuild_index()
    return {t.name: t for t in build_tools(ws, store, RUN)}


def invoke(tool, args: dict, callbacks=None) -> str:
    """模擬 ToolNode：以 ToolCall 的形式呼叫工具，回傳 content 字串。"""
    call = {"name": tool.name, "args": args, "id": "x", "type": "tool_call"}
    out = tool.invoke(call, config={"callbacks": callbacks or []})
    return out.content


def parsed(text: str) -> dict:
    data = json.loads(text)
    assert set(data) == {"ok", "data", "error"}
    return data


# ============================================================ adapter


def test_six_tools_with_expected_names(tools):
    assert sorted(tools) == sorted(tool_names())
    assert len(tools) == 6
    assert "update_index" not in tools


def test_every_tool_returns_json(tools):
    calls = {
        "scan_files": {},
        "parse_content": {"path": "a.txt"},
        "search_index": {"keyword": "a"},
        "create_folder": {"path": "New"},
        "move_file": {"src": "a.txt", "dst_dir": "Docs"},
        "undo_last_action": {},
    }
    for name, args in calls.items():
        data = parsed(invoke(tools[name], args))
        assert data["ok"] is True, (name, data)


def test_error_paths_do_not_raise(tools):
    cases = [
        ("parse_content", {"path": "../etc/passwd"}, ErrorCode.PATH_OUTSIDE_WORKSPACE),
        ("parse_content", {"path": "photos.zip"}, ErrorCode.UNSUPPORTED_TYPE),
        ("move_file", {"src": "a.txt", "dst_dir": "Nope"}, ErrorCode.NOT_FOUND),
        ("create_folder", {"path": ""}, ErrorCode.INVALID_ARGUMENT),
        ("undo_last_action", {}, ErrorCode.UNDO_NOTHING),
        ("scan_files", {"subdir": ".file_indexer"}, ErrorCode.INVALID_ARGUMENT),
    ]
    for name, args, code in cases:
        data = parsed(invoke(tools[name], args))
        assert data["ok"] is False and data["error"]["code"] == code, (name, data)


def test_run_id_not_in_schema(tools):
    for t in tools.values():
        props = set(t.args)
        assert "run_id" not in props and "actor" not in props, t.name
    assert set(tools["move_file"].args) == {"src", "dst_dir"}
    assert set(tools["undo_last_action"].args) == set()


def test_actions_logged_with_closure_run_id(tools, store):
    invoke(tools["create_folder"], {"path": "X"})
    entry = log_lines(store)[-1]
    assert entry["run_id"] == RUN and entry["actor"] == "agent"


@pytest.mark.parametrize(
    "name,args",
    [
        ("move_file", {"source": "a.txt", "dst_dir": "Docs"}),  # 參數名稱錯誤
        ("move_file", {"src": "a.txt"}),  # 缺參數
        ("parse_content", {"path": ["a.txt"]}),  # 型別錯誤
        ("create_folder", {}),
    ],
)
def test_validation_error_returns_invalid_argument(tools, name, args):
    data = parsed(invoke(tools[name], args))
    assert data["ok"] is False and data["error"]["code"] == ErrorCode.INVALID_ARGUMENT
    assert name + "(" in data["error"]["message"]  # 列出正確的用法


def test_tool_descriptions_english(tools):
    for t in tools.values():
        assert t.description and t.description.isascii(), t.name


def test_unexpected_exception_becomes_io_error(ws, store, monkeypatch):
    from file_indexer.core import ops as ops_mod

    def boom(self, *a, **k):
        raise RuntimeError("bug")

    monkeypatch.setattr(ops_mod.Ops, "scan_files", boom)
    t = {x.name: x for x in build_tools(ws, store, RUN)}["scan_files"]
    data = parsed(invoke(t, {}))
    assert data["error"]["code"] == ErrorCode.IO_ERROR


def test_adapter_fallback_message_has_no_abs_path(ws, store, root, monkeypatch):
    from file_indexer.core import ops as ops_mod

    def boom(self, *a, **k):
        raise RuntimeError(f"bug at {root}/notes/a.txt")

    monkeypatch.setattr(ops_mod.Ops, "scan_files", boom)
    t = {x.name: x for x in build_tools(ws, store, RUN)}["scan_files"]
    data = parsed(invoke(t, {}))
    assert data["error"]["code"] == ErrorCode.IO_ERROR
    assert str(root) not in data["error"]["message"]
    assert "notes/a.txt" in data["error"]["message"]


# ============================================================ trace callback


def read_trace(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_trace_records_every_tool_call_including_validation_errors(tools, store):
    tracer = Tracer(store.trace_path(RUN))
    handler = TraceCallbackHandler(tracer, tool_names())
    invoke(tools["scan_files"], {}, [handler])
    invoke(tools["move_file"], {"source": "a.txt"}, [handler])  # 驗證失敗
    invoke(tools["parse_content"], {"path": "photos.zip"}, [handler])
    tracer.close()
    events = read_trace(store.trace_path(RUN))
    assert [e["event"] for e in events] == ["tool_call"] * 3
    assert [(e["name"], e["ok"], e["error_code"]) for e in events] == [
        ("scan_files", True, None),
        ("move_file", False, ErrorCode.INVALID_ARGUMENT),
        ("parse_content", False, ErrorCode.UNSUPPORTED_TYPE),
    ]
    assert events[1]["args"] == {"source": "a.txt"}
    assert tracer.tool_calls == 3 and tracer.tool_errors == 2


def test_trace_truncates_long_results(ws, store, root):
    for i in range(40):
        make(root, f"file_{i:02d}_with_a_long_name.txt")
    t = {x.name: x for x in build_tools(ws, store, RUN)}["scan_files"]
    tracer = Tracer(store.trace_path(RUN))
    invoke(t, {}, [TraceCallbackHandler(tracer, tool_names())])
    tracer.close()
    event = read_trace(store.trace_path(RUN))[0]
    assert len(event["result"]) < 1100 and "已截斷" in event["result"]


# ============================================================ runner（假模型）


def cfg_for(root, max_steps=30) -> Config:
    return Config(workspace=str(root), max_steps=max_steps)


def test_run_completed_with_fake_model(root, store):
    make(root, "week1.pdf", "x")
    model = FakeToolModel(
        messages=iter(
            [
                ai_call("scan_files", {}),
                ai_call("create_folder", {"path": "Lectures"}, "c2"),
                ai_call("move_file", {"src": "week1.pdf", "dst_dir": "Lectures"}, "c3"),
                ai_call("no_such_tool", {"x": 1}, "c4"),
                AIMessage(content="搬移了 week1.pdf → Lectures/week1.pdf"),
            ]
        )
    )
    outcome = run_agent(cfg_for(root), "整理講義", model=model)
    assert outcome.status == STATUS_COMPLETED
    assert outcome.moves == 1
    assert "week1.pdf" in outcome.final_answer
    assert (root / "Lectures/week1.pdf").exists()

    events = read_trace(outcome.trace_path)
    kinds = [e["event"] for e in events]
    assert kinds[0] == "run_start" and kinds[-1] == "run_end"
    assert {"llm_call", "tool_call"} <= set(kinds)
    tool_events = [e for e in events if e["event"] == "tool_call"]
    assert [e["name"] for e in tool_events] == ["scan_files", "create_folder", "move_file", "no_such_tool"]
    assert tool_events[-1]["ok"] is False and tool_events[-1]["error_code"] == ErrorCode.INVALID_ARGUMENT
    llm_events = [e for e in events if e["event"] == "llm_call"]
    assert [e["step"] for e in llm_events] == [1, 2, 3, 4, 5]
    assert [e["step"] for e in tool_events] == [1, 2, 3, 4]
    assert llm_events[0]["tool_calls"] == [{"name": "scan_files", "args": {}}]
    end = events[-1]
    assert end["status"] == STATUS_COMPLETED
    assert (end["llm_calls"], end["tool_calls"], end["tool_errors"]) == (5, 4, 1)
    assert events[0]["max_steps"] == 30


def test_run_max_steps(root):
    model = FakeToolModel(messages=iter([ai_call("scan_files", {}, f"c{i}") for i in range(10)]))
    outcome = run_agent(cfg_for(root, max_steps=2), "loop", model=model)
    assert outcome.status == STATUS_MAX_STEPS
    assert outcome.error and "undo --run" in outcome.error
    events = read_trace(outcome.trace_path)
    assert events[-1]["event"] == "run_end" and events[-1]["status"] == STATUS_MAX_STEPS
    # max_steps=2 代表最多 2 輪工具呼叫
    assert events[-1]["tool_calls"] == 2


def test_run_error_when_model_fails(root):
    class Broken(FakeToolModel):
        def _generate(self, *a, **k):
            raise ConnectionError("Connection refused")

    outcome = run_agent(cfg_for(root), "x", model=Broken(messages=iter([])))
    assert outcome.status == "error"
    assert "Ollama" in outcome.error
    assert read_trace(outcome.trace_path)[-1]["status"] == "error"


def test_recursion_limit_formula():
    assert recursion_limit(30) == 61


# ============================================================ R2：T7 說明依設定、T8 trace 建立失敗


def test_parse_content_description_follows_parse_max_chars(ws, store):
    default = {t.name: t for t in build_tools(ws, store, RUN)}["parse_content"]
    assert "first 500 characters" in default.description
    custom = {t.name: t for t in build_tools(ws, store, RUN, Config(parse_max_chars=123))}["parse_content"]
    assert "first 123 characters" in custom.description
    assert "{" not in custom.description


def test_run_error_when_trace_cannot_be_created(root, monkeypatch):
    from file_indexer.core.result import OpError
    from file_indexer.core.store import Store

    def boom(self, run_id):
        raise OpError(ErrorCode.IO_ERROR, f"無法建立狀態目錄：Permission denied {root}/.file_indexer")

    monkeypatch.setattr(Store, "trace_path", boom)
    make(root, "a.txt", "x")
    outcome = run_agent(cfg_for(root), "x", model=FakeToolModel(messages=iter([])))
    assert outcome.status == "error"
    assert outcome.trace_path is None and outcome.moves == 0
    assert "trace" in outcome.error and str(root) not in outcome.error
    assert (root / "a.txt").exists()
