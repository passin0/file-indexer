"""任務結束前檢查的測試。以假模型驅動，不需要 Ollama。"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import Field

from file_indexer import cli
from file_indexer.agent import final_check as fc
from file_indexer.agent.prompts import FINAL_CHECK_TEMPLATE, SYSTEM_PROMPT, build_final_check_message
from file_indexer.agent.runner import STATUS_COMPLETED, STATUS_ERROR, STATUS_MAX_STEPS, run_agent
from file_indexer.config import Config, load_config
from file_indexer.core.ops import Ops
from file_indexer.core.result import ErrorCode, OpError
from file_indexer.core.store import Store
from file_indexer.core.workspace import Workspace
from tests.conftest import RUN, index_files, log_lines, make
from tests.test_agent_tools import FakeToolModel, ai_call

FIXTURES = Path(__file__).parent / "fixtures"


class RecModel(FakeToolModel):
    """記錄每次呼叫收到的訊息；可在指定的呼叫前執行副作用，或在指定的呼叫拋出連線錯誤。"""

    calls: list = Field(default_factory=list)
    tool_names_seen: list = Field(default_factory=list)
    hooks: dict = Field(default_factory=dict)  # 第幾次呼叫（從 0 起）→ 要執行的函式
    fail_at: int | None = None

    def bind_tools(self, tools: Any, **kwargs: Any) -> "RecModel":
        self.tool_names_seen = [t.name for t in tools]
        return self

    def _generate(self, messages, *a, **k):
        n = len(self.calls)
        self.calls.append(
            [{"type": m.type, "content": m.content, "tool_calls": getattr(m, "tool_calls", None) or []} for m in messages]
        )
        if n in self.hooks:
            self.hooks[n]()
        if self.fail_at is not None and n >= self.fail_at:
            raise ConnectionError("Connection refused")
        return super()._generate(messages, *a, **k)


def model(*msgs: AIMessage, **kw: Any) -> RecModel:
    return RecModel(messages=iter(list(msgs)), **kw)


def cfg(root: Path, **kw: Any) -> Config:
    return Config(workspace=str(root), final_check=kw.pop("final_check", True), **kw)


def events(outcome) -> list[dict]:
    return [json.loads(line) for line in outcome.trace_path.read_text(encoding="utf-8").splitlines() if line]


def kinds(evs: list[dict]) -> list[str]:
    return [e["event"] for e in evs]


def tool_events(evs: list[dict]) -> list[dict]:
    return [e for e in evs if e["event"] == "tool_call"]


def final_event(evs: list[dict]) -> dict:
    return next(e for e in evs if e["event"] == "final_check")


def run_end(evs: list[dict]) -> dict:
    return evs[-1]


def has_check_message(call: list[dict]) -> bool:
    return any(m["type"] == "human" and str(m["content"]).startswith("[Final check]") for m in call)


def sample_ws(root: Path) -> None:
    make(root, "doc1.txt", "Abstract: a benchmark")
    make(root, "week1.pdf", "x")
    make(root, "notes.txt", "n")


def main_then_stop(*calls: AIMessage, final: str = "完成") -> list[AIMessage]:
    return [*calls, AIMessage(content=final)]


# ============================================================ 3.1 流程與結束方式


def test_v01_off_has_no_check_phase(root):
    sample_ws(root)
    m = model(ai_call("scan_files", {}), AIMessage(content="完成"))
    out = run_agent(cfg(root, final_check=False), "整理", model=m)
    evs = events(out)
    assert "final_check" not in kinds(evs)
    assert run_end(evs)["final_check"] == "off"
    assert len(m.calls) == 2 and not any(has_check_message(c) for c in m.calls)
    assert (run_end(evs)["check_llm_calls"], run_end(evs)["check_tool_calls"]) == (0, 0)


def test_v02_max_steps_skips_check(root):
    m = model(*[ai_call("scan_files", {}, f"c{i}") for i in range(10)])
    out = run_agent(cfg(root, max_steps=2), "loop", model=m)
    assert out.status == STATUS_MAX_STEPS and out.final_check == "skipped"
    assert run_end(events(out))["final_check"] == "skipped"
    assert not any(has_check_message(c) for c in m.calls)


def test_v03_error_skips_check(root):
    m = model(fail_at=0)
    out = run_agent(cfg(root), "x", model=m)
    assert out.status == STATUS_ERROR and out.final_check == "skipped"
    assert run_end(events(out))["final_check"] == "skipped"
    assert "final_check" not in kinds(events(out))


def test_v04_done_uses_check_phase_answer(root):
    sample_ws(root)
    m = model(ai_call("scan_files", {}), AIMessage(content="主階段摘要"), AIMessage(content="檢查階段摘要"))
    out = run_agent(cfg(root), "整理", model=m)
    assert (out.status, out.final_check, out.final_answer) == (STATUS_COMPLETED, "done", "檢查階段摘要")
    evs = events(out)
    assert run_end(evs)["final_check"] == "done" and run_end(evs)["final_answer"] == "檢查階段摘要"


def test_v05_check_phase_exceeds_limit(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "m1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "m2"),
        AIMessage(content="主階段摘要"),
        ai_call("move_file", {"src": "week1.pdf", "dst_dir": "A"}, "k1"),
        *[ai_call("scan_files", {}, f"k{i}") for i in range(2, 10)],
    )
    out = run_agent(cfg(root, final_check_max_steps=2), "整理", model=m)
    assert (out.status, out.final_check, out.final_answer) == (STATUS_MAX_STEPS, "max_steps", "主階段摘要")
    assert "檢查階段未完成" in out.error and f"undo --run {out.run_id}" in out.error
    assert (root / "A/doc1.txt").exists() and (root / "A/week1.pdf").exists()
    assert out.moves == 2
    assert run_end(events(out))["final_check"] == "max_steps"


def test_v06_check_phase_exception(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "m1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "m2"),
        AIMessage(content="主階段摘要"),
        fail_at=3,
    )
    out = run_agent(cfg(root), "整理", model=m)
    assert (out.status, out.final_check, out.final_answer) == (STATUS_ERROR, "error", "主階段摘要")
    assert "排除建議" in out.error
    assert (root / "A/doc1.txt").exists() and out.moves == 1
    assert run_end(events(out))["final_check"] == "error"


def test_v07_report_error(root, monkeypatch):
    sample_ws(root)
    m = model(ai_call("scan_files", {}), AIMessage(content="主階段摘要"), AIMessage(content="不該出現"))

    def broken(self):
        raise OpError(ErrorCode.IO_ERROR, "action_log.jsonl 第 1 行損壞")

    monkeypatch.setattr(Store, "read_log", broken)
    out = run_agent(cfg(root), "整理", model=m)
    assert (out.status, out.final_check, out.final_answer) == (STATUS_COMPLETED, "report_error", "主階段摘要")
    assert "檢查報告計算失敗" in out.check_note and "損壞" in out.check_note
    assert len(m.calls) == 2 and not any(has_check_message(c) for c in m.calls)
    evs = events(out)
    assert run_end(evs)["final_check"] == "report_error" and "final_check" not in kinds(evs)


def test_v07b_unexpected_exception_is_error_not_report_error(root, monkeypatch):
    sample_ws(root)

    def bug(*a, **k):
        raise KeyError("programming bug")

    monkeypatch.setattr("file_indexer.agent.runner.build_report", bug)
    out = run_agent(cfg(root), "整理", model=model(AIMessage(content="主階段摘要")))
    assert out.status == STATUS_ERROR and out.final_check == "error"


def test_v08_at_most_once(root):
    sample_ws(root)
    m = model(AIMessage(content="主階段摘要"), AIMessage(content="檢查階段摘要"), AIMessage(content="多餘"))
    run_agent(cfg(root), "整理", model=m)
    assert len(m.calls) == 2
    assert sum(has_check_message(c) for c in m.calls) == 1
    humans = [x for x in m.calls[-1] if x["type"] == "human"]
    assert len([h for h in humans if str(h["content"]).startswith("[Final check]")]) == 1


def test_v09_check_steps_do_not_use_main_budget(root):
    """檢查階段有自己的輪數上限。觀察到的既有行為：上限 N 實際允許 N-1 輪工具呼叫再回覆
    （max_steps=2 時 1 輪可完成、2 輪會 max_steps；見 test_agent_tools 的 recursion_limit 公式），檢查階段同樣適用。"""
    sample_ws(root)
    m = model(
        ai_call("scan_files", {}, "a1"),
        AIMessage(content="主階段摘要"),
        ai_call("scan_files", {}, "b1"),
        ai_call("scan_files", {}, "b2"),  # 檢查階段 2 輪，比主階段的上限（max_steps=2，只容許 1 輪）多
        AIMessage(content="檢查階段摘要"),
    )
    out = run_agent(cfg(root, max_steps=2, final_check_max_steps=3), "整理", model=m)
    assert (out.status, out.final_check) == (STATUS_COMPLETED, "done")
    end = run_end(events(out))
    assert (end["tool_calls"], end["check_tool_calls"], end["check_llm_calls"]) == (3, 2, 3)


def test_v10_same_run_id_and_same_tools(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "m1"),
        AIMessage(content="主階段摘要"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "k1"),
        AIMessage(content="檢查階段摘要"),
    )
    out = run_agent(cfg(root), "整理", model=m)
    assert {e["run_id"] for e in log_lines(Store(Workspace(root)))} == {out.run_id}
    assert sorted(m.tool_names_seen) == sorted(
        ["scan_files", "parse_content", "search_index", "create_folder", "move_file", "undo_last_action"]
    )


def test_v11_undo_limit_shared_between_phases(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "m1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "m2"),
        ai_call("move_file", {"src": "week1.pdf", "dst_dir": "A"}, "m3"),
        ai_call("undo_last_action", {}, "m4"),  # 主階段用 1 次
        AIMessage(content="主階段摘要"),
        ai_call("undo_last_action", {}, "k1"),  # 檢查階段第 2 次
        ai_call("undo_last_action", {}, "k2"),  # 第 3 次：超過上限 2
        AIMessage(content="檢查階段摘要"),
    )
    out = run_agent(cfg(root, undo_limit=2), "整理", model=m)
    undo_calls = [e for e in tool_events(events(out)) if e["name"] == "undo_last_action"]
    assert [e["ok"] for e in undo_calls] == [True, True, False]
    assert undo_calls[-1]["error_code"] == ErrorCode.UNDO_LIMIT


def run_cli(root: Path, monkeypatch, capsys, m: RecModel, env: str = "on", extra: dict | None = None):
    monkeypatch.setattr("file_indexer.agent.runner.build_llm", lambda c: m)
    monkeypatch.setenv("AGENT_FINAL_CHECK", env)
    for k, v in (extra or {}).items():
        monkeypatch.setenv(k, v)
    code = cli.main(["--workspace", str(root), "run", "整理"])
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_v12_exit_codes_follow_v11_status_rule(root, monkeypatch, capsys):
    """結束代碼維持原本的規則：status 不是 completed 為 1，completed（含 report_error）為 0。開啟檢查不改變 CLI 的行為。"""
    sample_ws(root)
    code, _, _ = run_cli(root, monkeypatch, capsys, model(AIMessage(content="主"), AIMessage(content="檢查")))
    assert code == 0
    code, _, _ = run_cli(root, monkeypatch, capsys, model(AIMessage(content="主"), *[ai_call("scan_files", {}, f"c{i}") for i in range(9)]), extra={"FINAL_CHECK_MAX_STEPS": "1"})
    assert code == 1  # 檢查階段 max_steps
    code, _, _ = run_cli(root, monkeypatch, capsys, model(AIMessage(content="主"), fail_at=1))
    assert code == 1  # 檢查階段 error
    monkeypatch.setattr(Store, "read_log", lambda self: (_ for _ in ()).throw(OpError(ErrorCode.IO_ERROR, "壞了")))
    code, out, _ = run_cli(root, monkeypatch, capsys, model(AIMessage(content="主")))
    assert code == 0 and "檢查報告計算失敗" in out  # report_error


# ============================================================ 3.2 檢查報告 C1–C5


def test_v13_c1_detects_and_repairs(root):
    sample_ws(root)
    store = Store(Workspace(root))

    def tamper():
        make(root, "added_by_hand.txt", "new")
        (root / "notes.txt").unlink()  # 測試程式刪除自己建立的檔案；index 仍有 notes.txt

    m = model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查"), hooks={1: tamper})
    out = run_agent(cfg(root), "整理", model=m)
    rb = final_event(events(out))["index_rebuild"]
    assert (rb["added"], rb["removed"], rb["recovered"]) == (1, 1, False)
    on_disk = {p.name for p in root.iterdir() if p.is_file()}
    assert set(index_files(store)) == on_disk


def test_v14_c1_consistent_keeps_indexed_at(root):
    sample_ws(root)
    store = Store(Workspace(root))
    seen = {}

    def snap():
        seen.update({k: v["indexed_at"] for k, v in store.load_index()["files"].items()})

    m = model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查"), hooks={1: snap})
    out = run_agent(cfg(root), "整理", model=m)
    rb = final_event(events(out))["index_rebuild"]
    assert (rb["added"], rb["removed"]) == (0, 0)
    assert {k: v["indexed_at"] for k, v in store.load_index()["files"].items()} == seen


def test_v15_c2_changes_match_action_log(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "2"),
        ai_call("move_file", {"src": "week1.pdf", "dst_dir": "A"}, "3"),
        ai_call("undo_last_action", {}, "4"),
        AIMessage(content="主"),
        AIMessage(content="檢查"),
    )
    out = run_agent(cfg(root), "整理", model=m)
    ev = final_event(events(out))
    assert ev["moves"] == [{"src": "doc1.txt", "dst": "A/doc1.txt"}]
    assert ev["mkdirs"] == ["A"]
    assert ev["undone"] == [{"seq": 3, "op": "move", "src": "week1.pdf", "dst": "A/week1.pdf"}]
    assert [e["op"] for e in log_lines(Store(Workspace(root)))] == ["mkdir", "move", "move", "undo"]


def build(root: Path, records: list[dict]) -> dict:
    ws = Workspace(root)
    report, _ = fc.build_report(ws, Store(ws), RUN, records)
    return report


def rec(name, args, ok=True, code=None):
    return {"name": name, "args": args, "ok": ok, "error_code": code}


@pytest.fixture
def moved(root, ws, store, ops):
    make(root, "a.txt", "aaa")
    make(root, "b.txt", "bbb")
    make(root, "broken.pdf", "not a pdf")
    store.rebuild_index()
    ops.create_folder("X", RUN, "agent")
    ops.move_file("a.txt", "X", RUN, "agent")
    return root


def test_v16_c3_move_chain_counts_as_read(moved):
    assert build(moved, [rec("parse_content", {"path": "X/a.txt"})])["unparsed_moves"] == []
    assert build(moved, [rec("parse_content", {"path": "./a.txt"})])["unparsed_moves"] == []


def test_v17_c3_parse_failed_counts_as_read(root, ws, store, ops):
    make(root, "broken.pdf", "not a pdf")
    ops.create_folder("X", RUN, "agent")
    ops.move_file("broken.pdf", "X", RUN, "agent")
    failed = rec("parse_content", {"path": "broken.pdf"}, ok=False, code="PARSE_FAILED")
    assert build(root, [failed])["unparsed_moves"] == []
    other_error = rec("parse_content", {"path": "broken.pdf"}, ok=False, code="NOT_FOUND")
    assert build(root, [other_error])["unparsed_moves"] == [{"src": "broken.pdf", "dst": "X/broken.pdf"}]


def test_v18_c3_move_without_reading(moved):
    assert build(moved, [])["unparsed_moves"] == [{"src": "a.txt", "dst": "X/a.txt"}]
    assert build(moved, [rec("parse_content", {"path": "b.txt"})])["unparsed_moves"] == [{"src": "a.txt", "dst": "X/a.txt"}]


def test_v19_c4_failed_calls_use_relative_paths(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "2"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "3"),  # NOT_FOUND（已搬走）
        ai_call("parse_content", {"path": "ghost.txt"}, "4"),
        AIMessage(content="主"),
        AIMessage(content="檢查"),
    )
    out = run_agent(cfg(root), "整理", model=m)
    failed = final_event(events(out))["failed_calls"]
    assert [(f["tool"], f["path"], f["error_code"]) for f in failed] == [
        ("move_file", "doc1.txt", "NOT_FOUND"),
        ("parse_content", "ghost.txt", "NOT_FOUND"),
    ]
    assert str(root) not in json.dumps(failed)


def test_v19b_c4_echoes_llm_strings_without_resolving(root):
    report = build(root, [rec("move_file", {"src": "/etc/passwd", "dst_dir": "../"}, ok=False, code="PATH_OUTSIDE_WORKSPACE")])
    assert report["failed_calls"] == [{"tool": "move_file", "path": "/etc/passwd", "error_code": "PATH_OUTSIDE_WORKSPACE", "dst_dir": "../"}]
    long = build(root, [rec("scan_files", {"subdir": "x" * 1000}, ok=False, code="NOT_FOUND")])
    assert len(long["failed_calls"][0]["path"]) < 300


def test_v20_c5_untouched_capped_and_visible_only(root):
    for i in range(60):
        make(root, f"log_{i:03d}.txt", "x")
    make(root, ".hidden.txt", "h")
    make(root, ".private/diary.txt", "d")
    untouched = build(root, [])["untouched"]
    assert len(untouched["files"]) == 50 and untouched["truncated"] is True and untouched["total"] == 60
    assert untouched["files"] == sorted(untouched["files"])
    assert not any(f.startswith(".") or ".file_indexer" in f for f in untouched["files"])


def test_v20b_c5_excludes_moved_files(moved):
    files = build(moved, [])["untouched"]["files"]
    assert "X/a.txt" not in files and "a.txt" not in files and "b.txt" in files


# ============================================================ 3.3 檢查訊息與輸出

SPEC_MESSAGE = """[Final check] The system computed the facts below from the action log and the file system.
They are accurate; your previous reply may not be.

User's instruction: GOAL

REPORT

Compare these facts with the user's instruction:
1. If a file was moved against the instruction, or into the wrong category, fix it with the tools.
2. If a file was moved without reading its content and its name does not reveal its topic, read it with parse_content and move it again if needed.
3. If an untouched file is covered by the user's instruction and has not been handled, handle it now. Leave files outside the instruction where they are.
4. If nothing needs fixing, do not call any tool.
Then write the final summary as required by rule 9. It must match the facts above plus anything you change now."""


def test_v21_message_matches_template_text(root):
    assert FINAL_CHECK_TEMPLATE == SPEC_MESSAGE.replace("GOAL", "{goal}").replace("REPORT", "{report}")
    sample_ws(root)
    goal = "把課程講義和論文分開整理 {report} {goal}"
    m = model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查"))
    out = run_agent(cfg(root), goal, model=m)
    last = m.calls[-1][-1]
    assert last["type"] == "human"
    ev = final_event(events(out))
    expected_report = json.dumps({k: v for k, v in ev.items() if k not in ("event", "step", "ts")}, ensure_ascii=False, separators=(",", ":"))
    assert last["content"] == SPEC_MESSAGE.replace("GOAL", goal).replace("REPORT", expected_report)
    assert f"User's instruction: {goal}" in last["content"]


def test_v22_no_absolute_workspace_path(root):
    sample_ws(root)
    m = model(
        ai_call("create_folder", {"path": "A"}, "1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "2"),
        AIMessage(content="主"),
        AIMessage(content="檢查"),
    )
    out = run_agent(cfg(root), "整理", model=m)
    assert str(root) not in m.calls[-1][-1]["content"]
    assert str(root) not in json.dumps(final_event(events(out)))


def test_v23_runner_output_consistent_and_inconsistent(root, monkeypatch, capsys):
    sample_ws(root)
    store = Store(Workspace(root))
    m = model(
        ai_call("create_folder", {"path": "A"}, "1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "A"}, "2"),
        AIMessage(content="主"),
        ai_call("move_file", {"src": "week1.pdf", "dst_dir": "A"}, "3"),
        ai_call("undo_last_action", {}, "4"),
        AIMessage(content="檢查階段摘要"),
    )
    code, out, _ = run_cli(root, monkeypatch, capsys, m)
    assert code == 0
    assert "── 任務結束前檢查 ──" in out
    assert "index 與檔案系統：一致" in out
    assert "主階段搬移 1 筆，檢查階段搬移 1 筆，檢查階段還原 1 筆" in out
    assert "檢查階段摘要" in out  # F-05：回覆取檢查階段最後一則

    def tamper():
        make(root, "hand_made.txt", "x")

    sample_ws(root)
    m2 = model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查"), hooks={1: tamper})
    _, out2, _ = run_cli(root, monkeypatch, capsys, m2)
    assert "發現不一致，新增 1 筆、移除 0 筆，已重建" in out2
    assert store.load_index()  # index 可讀


# ============================================================ 3.4 設定與 trace


def clear_env(monkeypatch):
    for name in ("AGENT_FINAL_CHECK", "FINAL_CHECK_MAX_STEPS"):
        monkeypatch.delenv(name, raising=False)


def test_v24_agent_final_check_values(monkeypatch):
    clear_env(monkeypatch)
    assert load_config().final_check is False
    for raw, want in (("on", True), ("off", False), (" ON ", True), ("Off", False), ("", False)):
        monkeypatch.setenv("AGENT_FINAL_CHECK", raw)
        assert load_config().final_check is want, raw
    monkeypatch.setenv("AGENT_FINAL_CHECK", "yes")
    with pytest.raises(ValueError, match="AGENT_FINAL_CHECK"):
        load_config()


def test_v24b_cli_reports_bad_value_with_exit_2(monkeypatch, capsys, root):
    monkeypatch.setenv("AGENT_FINAL_CHECK", "yes")
    assert cli.main(["--workspace", str(root), "run", "x"]) == 2
    assert "AGENT_FINAL_CHECK" in capsys.readouterr().err


def test_v25_final_check_max_steps(monkeypatch):
    clear_env(monkeypatch)
    assert load_config().final_check_max_steps == 10
    monkeypatch.setenv("FINAL_CHECK_MAX_STEPS", "4")
    assert load_config().final_check_max_steps == 4
    for bad in ("0", "abc"):
        monkeypatch.setenv("FINAL_CHECK_MAX_STEPS", bad)
        with pytest.raises(ValueError, match="FINAL_CHECK_MAX_STEPS"):
            load_config()


def test_v26_only_config_reads_environment():
    src = Path(__file__).resolve().parents[1] / "src"
    offenders = [p.name for p in src.rglob("*.py") if p.name != "config.py" and "os.environ" in p.read_text(encoding="utf-8")]
    assert offenders == []


FINAL_CHECK_FIELDS = {"index_rebuild", "moves", "mkdirs", "undone", "unparsed_moves", "failed_calls", "untouched"}


def test_v27_final_check_event_fields(root):
    sample_ws(root)
    out = run_agent(cfg(root), "整理", model=model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查")))
    ev = final_event(events(out))
    assert {"event", "step", "ts"} | FINAL_CHECK_FIELDS == set(ev)
    assert set(ev["index_rebuild"]) == {"added", "removed", "recovered"}
    assert set(ev["untouched"]) >= {"files", "truncated"}


def test_v28_run_end_new_fields_and_counts(root):
    sample_ws(root)
    out = run_agent(
        cfg(root),
        "整理",
        model=model(ai_call("scan_files", {}), AIMessage(content="主"), ai_call("scan_files", {}, "k1"), AIMessage(content="檢查")),
    )
    evs = events(out)
    idx = kinds(evs).index("final_check")
    after = evs[idx + 1 :]
    end = run_end(evs)
    assert end["final_check"] == "done"
    assert end["check_llm_calls"] == sum(e["event"] == "llm_call" for e in after) == 2
    assert end["check_tool_calls"] == sum(e["event"] == "tool_call" for e in after) == 1


def test_v29_step_keeps_increasing(root):
    sample_ws(root)
    out = run_agent(cfg(root), "整理", model=model(ai_call("scan_files", {}), AIMessage(content="主"), AIMessage(content="檢查")))
    evs = events(out)
    steps = [e["step"] for e in evs if e["event"] == "llm_call"]
    assert steps == [1, 2, 3]
    assert final_event(evs)["step"] == 2


@pytest.mark.parametrize(
    "msg_kind,expected",
    [
        ("bad_param", True),
        ("no_such_tool", True),
        ("already_in_folder", False),
        ("hidden_path", False),
        ("already_exists", False),
        ("success", False),
    ],
)
def test_v30_to_v33_arg_error(root, msg_kind, expected):
    make(root, "a.txt", "a")
    make(root, "Docs/a.txt", "other")
    make(root, "Docs/b.txt", "b")
    call = {
        "bad_param": ai_call("move_file", {"source": "a.txt"}),
        "no_such_tool": ai_call("delete_file", {"path": "a.txt"}),
        "already_in_folder": ai_call("move_file", {"src": "Docs/b.txt", "dst_dir": "Docs"}),
        "hidden_path": ai_call("create_folder", {"path": ".secret"}),
        "already_exists": ai_call("move_file", {"src": "a.txt", "dst_dir": "Docs"}),
        "success": ai_call("scan_files", {}),
    }[msg_kind]
    out = run_agent(cfg(root, final_check=False), "x", model=model(call, AIMessage(content="完成")))
    (ev,) = tool_events(events(out))
    assert ev["arg_error"] is expected
    if msg_kind in ("already_in_folder", "hidden_path"):
        assert ev["error_code"] == ErrorCode.INVALID_ARGUMENT
    if msg_kind == "already_exists":
        assert ev["error_code"] == ErrorCode.ALREADY_EXISTS


# ============================================================ 4 實際生效（F）


def test_f01_f02_f03_check_message_changes_files(root):
    make(root, "doc1.txt", "Abstract")
    m = model(
        ai_call("create_folder", {"path": "Lectures"}, "1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "Lectures"}, "2"),
        AIMessage(content="主階段：doc1.txt → Lectures"),
        ai_call("parse_content", {"path": "Lectures/doc1.txt"}, "k1"),
        ai_call("create_folder", {"path": "Papers"}, "k2"),
        ai_call("move_file", {"src": "Lectures/doc1.txt", "dst_dir": "Papers"}, "k3"),
        AIMessage(content="檢查階段：doc1.txt → Papers"),
    )
    out = run_agent(cfg(root), "把課程講義和論文分開整理", model=m)
    assert has_check_message(m.calls[-1]) and not any(has_check_message(c) for c in m.calls[:3])  # F-01
    n_main = 3
    assert [x["type"] for x in m.calls[n_main][: -1]] == [x["type"] for x in m.calls[n_main - 1]] + ["ai"]  # 主階段全部訊息之後多一則
    assert (root / "Papers/doc1.txt").exists() and not (root / "Lectures/doc1.txt").exists()  # F-02
    store = Store(Workspace(root))
    assert "Papers/doc1.txt" in store.load_index()["files"] and "Lectures/doc1.txt" not in store.load_index()["files"]
    ev = final_event(events(out))
    assert ev["unparsed_moves"] == [{"src": "doc1.txt", "dst": "Lectures/doc1.txt"}]
    assert out.final_answer.startswith("檢查階段")  # F-05


def test_f03_f04_check_phase_catches_up_and_undo_restores(root):
    sample_ws(root)
    store = Store(Workspace(root))
    before_files = sorted(p.name for p in root.iterdir() if p.is_file())
    m = model(
        AIMessage(content="我已經搬移了 8 個檔案"),  # 主階段 0 筆搬移就結束
        ai_call("create_folder", {"path": "Papers"}, "k1"),
        ai_call("move_file", {"src": "doc1.txt", "dst_dir": "Papers"}, "k2"),
        AIMessage(content="檢查階段：doc1.txt → Papers"),
    )
    out = run_agent(cfg(root), "整理論文", model=m)
    assert out.moves == 1 and out.final_check == "done"
    result = Ops(Workspace(root), store).undo_run(out.run_id, "human")
    assert result.ok
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == before_files
    assert not (root / "Papers").exists()  # 檢查階段建立的空資料夾被移除
    assert set(index_files(store)) == set(before_files)


# ============================================================ 5 回歸（R）


def test_r03_system_prompt_unchanged():
    # 3648c74 的 SYSTEM_PROMPT 的 SHA-256
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == "be44b03e8ce9be9cc834ee23c80451a6090ce2ab81621abcabd87389bff8a409"


def test_r09_off_sends_same_messages_as_homework2(root):
    make(root, "week1.pdf", "x")
    make(root, "doc1.txt", "hello")
    m = model(
        ai_call("scan_files", {}),
        ai_call("parse_content", {"path": "doc1.txt"}, "c2"),
        ai_call("create_folder", {"path": "Lectures"}, "c3"),
        ai_call("move_file", {"src": "week1.pdf", "dst_dir": "Lectures"}, "c4"),
        ai_call("no_such_tool", {"x": 1}, "c5"),
        AIMessage(content="搬移了 week1.pdf → Lectures/week1.pdf"),
    )
    out = run_agent(Config(workspace=str(root)), "整理講義", model=m)  # 預設值：final_check off
    expected = json.loads((FIXTURES / "r09_messages.json").read_text(encoding="utf-8"))
    assert (out.status, out.moves, out.final_answer) == (expected["status"], expected["moves"], expected["final_answer"])
    assert m.calls == expected["calls"]


OLD_TOOL_CALL_KEYS = {"event", "step", "ts", "name", "args", "ok", "error_code", "latency_ms", "result"}
OLD_RUN_END_KEYS = {"event", "ts", "status", "duration_ms", "llm_calls", "tool_calls", "tool_errors", "final_answer"}


def test_r10_off_trace_only_adds_documented_fields(root):
    sample_ws(root)
    out = run_agent(cfg(root, final_check=False), "整理", model=model(ai_call("scan_files", {}), AIMessage(content="完成")))
    evs = events(out)
    assert kinds(evs) == ["run_start", "llm_call", "tool_call", "llm_call", "run_end"]
    assert set(tool_events(evs)[0]) == OLD_TOOL_CALL_KEYS | {"arg_error"}
    assert set(run_end(evs)) == OLD_RUN_END_KEYS | {"final_check", "check_llm_calls", "check_tool_calls"}


@pytest.mark.parametrize("on", [True, False])
def test_r13_ollama_down_stops_in_main_phase(root, monkeypatch, capsys, on):
    sample_ws(root)
    code, out, err = run_cli(root, monkeypatch, capsys, model(fail_at=0), env="on" if on else "off")
    assert code == 1 and "Ollama" in err
    evs = [json.loads(l) for l in next((root / ".file_indexer/runs").iterdir()).read_text(encoding="utf-8").splitlines()]
    assert "final_check" not in kinds(evs)
    assert run_end(evs)["status"] == "error" and run_end(evs)["final_check"] == ("skipped" if on else "off")
    assert "任務結束前檢查" not in out


@pytest.mark.parametrize("on", [True, False])
def test_r14_trace_cannot_be_created(root, monkeypatch, on):
    def boom(self, run_id):
        raise OpError(ErrorCode.IO_ERROR, f"無法建立狀態目錄：Permission denied {root}/.file_indexer")

    monkeypatch.setattr(Store, "trace_path", boom)
    make(root, "a.txt", "x")
    m = model(AIMessage(content="不該被呼叫"))
    out = run_agent(cfg(root, final_check=on), "x", model=m)
    assert out.status == "error" and out.trace_path is None and out.moves == 0
    assert str(root) not in out.error and (root / "a.txt").exists() and m.calls == []


def test_r16_sandbox_holds_in_check_phase(root):
    make(root, "a.txt", "x")
    make(root, ".hidden.txt", "h")
    m = model(
        AIMessage(content="主"),
        ai_call("move_file", {"src": "a.txt", "dst_dir": "../"}, "k1"),
        ai_call("move_file", {"src": ".hidden.txt", "dst_dir": ""}, "k2"),
        ai_call("move_file", {"src": "/etc/passwd", "dst_dir": ""}, "k3"),
        AIMessage(content="檢查"),
    )
    out = run_agent(cfg(root), "x", model=m)
    codes = [e["error_code"] for e in tool_events(events(out))]
    assert codes == [ErrorCode.PATH_OUTSIDE_WORKSPACE, ErrorCode.INVALID_ARGUMENT, ErrorCode.PATH_OUTSIDE_WORKSPACE]
    assert (root / "a.txt").exists() and (root / ".hidden.txt").exists()
