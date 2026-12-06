"""PLANNING_MAX_STEPS 的預設值 ≥ 測試集最大工作區檔案數 ＋ 3。

放在 eval/tests/（image 沒有 eval/，放在 tests/ 會在容器內失敗或被跳過，C-2）。
config.py 只用標準函式庫，依路徑載入，不需要安裝 langchain。"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _config():
    spec = importlib.util.spec_from_file_location("fi_config", ROOT / "src" / "file_indexer" / "config.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 需要在 sys.modules 中找到模組
    spec.loader.exec_module(mod)
    return mod


class PlanningStepsTest(unittest.TestCase):
    def test_p14_default_covers_largest_workspace(self):
        doc = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
        used = {c["workspace"] for c in doc["cases"]}
        largest = max(len(doc["workspaces"][w]["files"]) for w in used)
        self.assertEqual(largest, 20)  # eval20；案例加大時這裡會先失敗，提醒調整
        self.assertGreaterEqual(_config().Config().planning_max_steps, largest + 3)

    def test_arms_x5(self):
        doc = json.loads((ROOT / "eval" / "arms_x5.json").read_text(encoding="utf-8"))
        arms = {a["id"]: a for a in doc["arms"]}
        self.assertEqual(set(arms), {"P0", "P1", "P2", "P3"})
        self.assertEqual([arms[k]["planning_reasoning"] for k in ("P0", "P1", "P2", "P3")], ["off", "off", "off", "on"])
        self.assertEqual(arms["P3"]["planning_context"], "plan_only")
        self.assertEqual((arms["P0"]["planning"], arms["P1"]["planning"], arms["P2"]["planning"]), ("off", "on", "on"))
        self.assertEqual([arms[k]["planning_context"] for k in ("P0", "P1", "P2")], ["plan_only", "plan_only", "continue"])
        for a in arms.values():
            self.assertEqual((a["model"], a["num_ctx"], a["loop_guard"]), ("qwen3:8b", 8192, "off"))


if __name__ == "__main__":
    unittest.main()


class PlanMetricsTest(unittest.TestCase):
    """aggregate.plan_metrics：只看有 plan 事件的 run。"""

    def setUp(self):
        spec = importlib.util.spec_from_file_location("fi_aggregate", ROOT / "eval" / "aggregate.py")
        self.agg = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.agg
        spec.loader.exec_module(self.agg)
        doc = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
        self.cases = {c["id"]: c for c in doc["cases"]}
        self.workspaces = doc["workspaces"]

    def test_synthetic_trace(self):
        import tempfile

        evs = [
            {"event": "tool_call", "phase": "plan", "name": "parse_content", "args": {"path": "doc1.txt"}, "ok": True, "error_code": None},
            {"event": "tool_call", "phase": "plan", "name": "parse_content", "args": {"path": "scan_0412.pdf"}, "ok": False, "error_code": "PARSE_FAILED"},
            {"event": "plan", "plan_status": "ok", "output_tokens": 120,
             "plan": {"folders": ["Papers"], "moves": {"Papers": ["doc1.txt", "scan_0412.pdf"]}, "skip": ["photos.zip"]}},
            {"event": "tool_call", "name": "move_file", "args": {"src": "doc1.txt", "dst_dir": "Papers/"}, "ok": True, "error_code": None},
            {"event": "tool_call", "name": "move_file", "args": {"src": "photos.zip", "dst_dir": "Misc"}, "ok": False, "error_code": "NOT_FOUND"},
            {"event": "tool_call", "name": "move_file", "args": {"src": "notes_memory.md", "dst_dir": "Notes"}, "ok": True, "error_code": None},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "P1" / "E01" / "rep_1"
            d.mkdir(parents=True)
            (d / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in evs), encoding="utf-8")
            a = self.agg.plan_metrics(Path(tmp), self.cases, self.workspaces)["P1"]
        self.assertEqual(a["status"], {"ok": 1})
        self.assertEqual((a["covered"], a["files"]), (3, len(self.workspaces["template"]["files"])))
        self.assertEqual((a["exec_moves"], a["adherent"], a["deviations"]), (2, 1, 1))
        self.assertEqual((a["plan_reads"], a["exec_not_found"], a["max_output_tokens"]), (2, 1, 120))
