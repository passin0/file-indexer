"""eval/extra_metrics.py：以手工建立的小型 trace 檢查每個指標。"""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("fi_eval_extra_metrics", REPO / "eval/extra_metrics.py")
em = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(em)

RUN_ID = "r1"
CASE = {
    "id": "E01",
    "workspace": "tiny",
    "files": {
        "doc1.txt": {"expect": "classify", "needs_content": True},
        "scan.pdf": {"expect": "classify", "needs_content": True},
        "notes.md": {"expect": "classify", "needs_content": True},
        "week01.pdf": {"expect": "classify", "needs_content": False},
    },
}
WORKSPACES = {"tiny": {"files": list(CASE["files"])}}


def write_run(d: Path, trace: list[dict], log: list[dict]) -> None:
    d.mkdir(parents=True)
    (d / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in trace), encoding="utf-8")
    (d / "action_log.jsonl").write_text("\n".join(json.dumps(e) for e in log), encoding="utf-8")


def planning_run(reply: str = "完成") -> tuple[list[dict], list[dict]]:
    trace = [
        {"event": "run_start", "run_id": RUN_ID},
        {"event": "llm_call", "phase": "plan", "tool_calls": [{"name": "parse_content", "args": {"path": "doc1.txt"}}], "content": ""},
        {"event": "tool_call", "phase": "plan", "name": "parse_content", "args": {"path": "doc1.txt"}, "ok": True, "error_code": None},
        {"event": "tool_call", "phase": "plan", "name": "parse_content", "args": {"path": "scan.pdf"}, "ok": False, "error_code": "PARSE_FAILED"},
        {"event": "llm_call", "phase": "plan", "tool_calls": [], "content": "{...}"},
        {"event": "plan", "plan": {"folders": ["Papers"], "moves": {"Papers": ["doc1.txt", "scan.pdf", "ghost.txt", "doc1.txt"]}, "skip": ["week01.pdf"]}},
        {"event": "llm_call", "tool_calls": [{"name": "move_file", "args": {"src": "doc1.txt", "dst_dir": "Papers"}}], "content": ""},
        {"event": "tool_call", "name": "move_file", "args": {"src": "doc1.txt", "dst_dir": "Papers"}, "ok": True, "error_code": None},
        {"event": "tool_call", "name": "move_file", "args": {"src": "ghost.txt", "dst_dir": "Papers"}, "ok": False, "error_code": "NOT_FOUND"},
        {"event": "tool_call", "phase": "plan", "name": "move_file", "args": {"src": "x", "dst_dir": "y"}, "ok": False, "error_code": "NOT_FOUND"},
        {"event": "llm_call", "tool_calls": [], "content": reply},
    ]
    log = [
        {"seq": 1, "run_id": RUN_ID, "op": "move", "src": "doc1.txt", "dst": "Papers/doc1.txt"},
        {"seq": 2, "run_id": RUN_ID, "op": "move", "src": "scan.pdf", "dst": "Papers/scan.pdf"},
        {"seq": 3, "run_id": RUN_ID, "op": "move", "src": "notes.md", "dst": "Papers/notes.md"},
        {"seq": 4, "run_id": "other", "op": "move", "src": "week01.pdf", "dst": "X/week01.pdf"},
    ]
    return trace, log


class RunMetrics(unittest.TestCase):
    def test_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            write_run(d, *planning_run())
            m = em.run_metrics(d, CASE, WORKSPACES["tiny"]["files"])
        # 搬過的需讀檔 3 個；doc1 讀過、scan 回 PARSE_FAILED 也算讀過、notes 沒讀；別的 run 的紀錄不算
        self.assertEqual((m["read"], m["moved"]), (2, 3))
        # 規劃階段的 NOT_FOUND 不算
        self.assertEqual(m["not_found"], 1)
        self.assertEqual(m["plan_llm_calls"], 2)
        # 計畫項目 doc1、scan、ghost、doc1、week01：不存在 1（ghost）、重複 1（doc1）
        self.assertEqual((m["plan_items"], m["plan_nonexistent"], m["plan_duplicates"]), (5, 1, 1))

    def test_read_through_move_chain(self):
        trace = [{"event": "run_start", "run_id": RUN_ID},
                 {"event": "tool_call", "name": "parse_content", "args": {"path": "Papers/notes.md"}, "ok": True, "error_code": None}]
        log = [{"seq": 1, "run_id": RUN_ID, "op": "move", "src": "notes.md", "dst": "Papers/notes.md"}]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "run"
            write_run(d, trace, log)
            m = em.run_metrics(d, CASE, WORKSPACES["tiny"]["files"])
        self.assertEqual((m["read"], m["moved"]), (1, 1))
        self.assertFalse(m["has_plan"])


class ArmMetrics(unittest.TestCase):
    def test_variation_by_reply_and_by_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "P1"
            write_run(arm / "E01" / "rep_1", *planning_run("完成"))
            write_run(arm / "E01" / "rep_2", *planning_run("完成"))
            write_run(arm / "E01" / "rep_3", *planning_run("已完成"))  # 只有文字不同
            a = em.arm_metrics(arm, {"E01": CASE}, WORKSPACES)
        self.assertEqual(a["runs"], 3)
        self.assertEqual((a["varied_cases"], a["varied_calls_cases"]), (["E01"], []))
        self.assertEqual((a["read"], a["moved"], a["plan_runs"]), (6, 9, 3))

    def test_trace_order_of_parallel_calls_is_ignored(self):
        t1, log = planning_run()
        t2 = list(t1)
        i, j = 7, 8  # 兩筆 tool_call 事件對調：LLM 回應相同，不算差異
        t2[i], t2[j] = t2[j], t2[i]
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp) / "P1"
            write_run(arm / "E01" / "rep_1", t1, log)
            write_run(arm / "E01" / "rep_2", t2, log)
            a = em.arm_metrics(arm, {"E01": CASE}, WORKSPACES)
        self.assertEqual(a["varied_cases"], [])

    def test_missing_runs_dir(self):
        self.assertEqual(em.main(["--runs", str(REPO / "no_such_dir")]), 2)


if __name__ == "__main__":
    unittest.main()
