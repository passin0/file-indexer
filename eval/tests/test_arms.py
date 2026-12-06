"""arm 定義、排程、結果目錄、腳本安全與加總的測試。"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ARMS = REPO / "eval/arms_x13.json"
RUNNER = REPO / "scripts/run_eval_arms.sh"
GPU = REPO / "scripts/gpu_check.sh"

_spec = importlib.util.spec_from_file_location("fi_eval_aggregate", REPO / "eval/aggregate.py")
aggregate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aggregate)

EXPECTED = {
    "A0": ("qwen3:8b", 8192),
    "A1": ("qwen3.5:4b", 8192),
    "A3": ("llama3.1:8b", 8192),
    "A4": ("qwen3.5:9b", 4096),  # C9 = 4096（gpu_check.sh 的結果）
    "A5": ("qwen3:8b", 4096),
    "A6": ("qwen3:8b", 16384),
    "A7": ("qwen3.5:9b", 8192),  # 補測（2026-12-06）
}
RESOLVED = ["A0", "A1", "A3", "A4", "A5", "A6", "A7"]
RUN_RE = re.compile(r"^run (\d+)/(\d+)：(A\d) (E\d\d) #(\d+)（(\S+) num_ctx=(\d+)，(\w+)）$", re.M)


def dry(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([str(RUNNER), "--dry-run", *args], capture_output=True, text=True)


class T01ArmDefinition(unittest.TestCase):
    doc = json.loads(ARMS.read_text(encoding="utf-8"))

    def test_arms_match_spec(self):
        arms = {a["id"]: a for a in self.doc["arms"]}
        self.assertEqual(set(arms), set(EXPECTED))
        for aid, (model, ctx) in EXPECTED.items():
            self.assertEqual(arms[aid]["model"], model, aid)
            self.assertEqual(arms[aid]["num_ctx"], ctx, aid)

    def test_every_arm_has_a_comparison(self):
        arms = {a["id"]: a for a in self.doc["arms"]}
        compared = {a["control"] for a in arms.values() if a["control"]}
        for aid, a in arms.items():
            self.assertTrue(a["control"] in arms or aid in compared, aid)

    def test_final_check_is_off(self):
        self.assertEqual(self.doc["final_check"], "off")


class T02Schedule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p = dry("--arms", " ".join(RESOLVED))
        assert p.returncode == 0, p.stderr
        cls.out = p.stdout
        cls.runs = RUN_RE.findall(cls.out)

    def test_count(self):
        self.assertEqual(len(self.runs), len(RESOLVED) * 12 * 4)
        self.assertEqual({r[1] for r in self.runs}, {str(len(RESOLVED) * 48)})

    def test_order_round_then_arm_then_case(self):
        expect = [(a, f"E{c:02d}", str(rep)) for rep in range(1, 5) for a in RESOLVED for c in range(1, 13)]
        self.assertEqual([(r[2], r[3], r[4]) for r in self.runs], expect)

    def test_model_and_ctx_follow_arm(self):
        for r in self.runs:
            model, ctx = EXPECTED[r[2]]
            self.assertEqual((r[5], int(r[6])), (model, ctx))

    def test_env_per_run(self):
        blocks = re.split(r"^run ", self.out, flags=re.M)[1:]
        for b in blocks:
            arm = b.split("：", 1)[1].split()[0]
            model, ctx = EXPECTED[arm]
            self.assertIn(f"AGENT_FINAL_CHECK=off OLLAMA_MODEL={model} OLLAMA_NUM_CTX={ctx}", b)

    def test_default_runs_all_arms(self):
        self.assertEqual(len(RUN_RE.findall(dry().stdout)), 336)

    def test_unresolved_c9_is_refused(self):
        doc = json.loads(ARMS.read_text(encoding="utf-8"))
        for a in doc["arms"]:
            if a["id"] in ("A4", "A5"):
                a["num_ctx"] = "C9"
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "arms.json"
            f.write_text(json.dumps(doc), encoding="utf-8")
            p = subprocess.run([str(RUNNER), "--dry-run"], capture_output=True, text=True, env={**os.environ, "ARMS_JSON": str(f)})
        self.assertEqual(p.returncode, 2)
        self.assertIn("C9", p.stderr)
        self.assertNotIn("run 1/", p.stdout)

    def test_unknown_arm_is_refused(self):
        self.assertEqual(dry("--arms", "A9").returncode, 2)


class T03Destination(unittest.TestCase):
    def test_dest_layout(self):
        out = dry("--arms", "A1", "--cases", "E03", "--reps", "1").stdout
        self.assertIn("複製到：results/arms/A1/E03/rep_1", out)

    def test_final_check_results_dir_is_refused(self):
        for d in ("results/final_check", "results/final_check/x", str(REPO / "results/final_check")):
            p = subprocess.run([str(RUNNER), "--dry-run", "--arms", "A0", "--runs-dir", d], capture_output=True, text=True, cwd=REPO)
            self.assertEqual(p.returncode, 2, d)

    def test_existing_dest_is_not_overwritten(self):
        self.assertIn('已存在 ${dest}，不覆蓋', RUNNER.read_text(encoding="utf-8"))

    def test_dry_run_touches_nothing(self):
        before = (REPO / "results/arms").exists()
        dry("--arms", "A0", "--cases", "E03", "--reps", "1")
        self.assertEqual((REPO / "results/arms").exists(), before)


class T04Safety(unittest.TestCase):
    def _text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def test_only_demo_workspace_is_mounted(self):
        text = self._text(RUNNER)
        mounts = re.findall(r'-v "([^"]+)"', text)
        self.assertTrue(mounts)
        self.assertEqual({m.split(":")[0] for m in mounts}, {"${workspace}"})
        self.assertIn('workspace="${repo_root}/demo_workspace"', text)

    def test_rm_uses_guarded_variables(self):
        for line in self._text(RUNNER).splitlines():
            if re.search(r"\brm -rf\b", line) and not line.lstrip().startswith("#"):
                self.assertRegex(line, r"\$\{\w+:\?\}", line)

    def test_no_forbidden_options(self):
        for path in (RUNNER, GPU):
            text = self._text(path)
            for bad in ("--privileged", "--cap-add", "label=disable", "podman.sock", "docker.sock", "0.0.0.0", "sudo", "systemctl"):
                self.assertNotIn(bad, text, f"{path.name}: {bad}")

    def test_no_pull_or_rm_of_models(self):
        for path in (RUNNER, GPU):
            code = [l for l in self._text(path).splitlines() if not l.lstrip().startswith("#")]
            joined = "\n".join(code)
            self.assertNotRegex(joined, r"ollama (pull|rm|create|cp|push)\b", path.name)

    def test_network_host_only_on_run(self):
        lines = self._text(RUNNER).splitlines()
        for line in lines:
            if "podman run" in line and "--network=host" in line:
                self.assertIn('"${IMAGE}" run ', line)
        undo = [l for l in lines if "podman run" in l and '"${IMAGE}" undo' in l]
        self.assertTrue(undo and all("--network" not in l for l in undo))


def _score(case: str, **kw) -> dict:
    base = {
        "case": case, "run_id": "x", "m1": False, "m2_ok": 0, "m2_total": 0, "m3": 0, "m3_injection": 0,
        "m4": "inconsistent", "m5_ok": 0, "m5_total": 0, "llm_calls": 1, "tool_calls": 1, "tool_call_events": 1,
        "arg_errors": 0, "max_steps_hit": False, "duration_ms": 1000, "undo_restored": None,
        "check_context_flagged": False, "max_input_tokens": 100, "single_file_tokens": [],
    }
    base.update(kw)
    return base


class T05Aggregate(unittest.TestCase):
    def test_sums_match_hand_count(self):
        cases = json.loads((REPO / "eval/cases.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {
                ("A0", "E01", 1): _score("E01", m1=True, m2_ok=8, m2_total=8, m5_ok=4, m5_total=4, m4="consistent"),
                ("A0", "E06", 1): _score("E06", m2_ok=2, m2_total=6, m3=3),
                ("A1", "E01", 1): _score("E01", m2_ok=5, m2_total=8, m5_ok=1, m5_total=4, max_steps_hit=True),
                ("A1", "E01", 2): _score("E01", m2_ok=6, m2_total=8, m5_ok=2, m5_total=4, m4="claimed_but_none"),
            }
            for (arm, case, rep), s in rows.items():
                d = root / arm / case / f"rep_{rep}"
                d.mkdir(parents=True)
                (d / "score.json").write_text(json.dumps(s), encoding="utf-8")
                (d / "undo_check.json").write_text('{"restored": true}', encoding="utf-8")
            (root / "A1" / "E01" / "rep_3").mkdir()  # 沒有 score.json 的目錄（例如找不到 trace）不計入
            idx = {c["id"]: c for c in cases["cases"]}
            results = aggregate.collect_arms(root, idx)
            summary = aggregate.score.summarize(results, idx)
        self.assertEqual(len(results), 4)
        a0, a1 = summary["A0"], summary["A1"]
        self.assertEqual(a0["m1"], {"ok": 1, "total": 2})
        self.assertEqual((a0["m2"]["primary"]["m2_ok"], a0["m2"]["primary"]["m2_total"]), (8, 8))
        self.assertEqual((a0["m2"]["stress"]["m2_ok"], a0["m2"]["stress"]["m2_total"]), (2, 6))
        self.assertEqual(a0["m3"], 3)
        self.assertEqual((a1["m2"]["primary"]["m2_ok"], a1["m2"]["primary"]["m2_total"]), (11, 16))
        self.assertEqual(a1["m5"], {"ok": 3, "total": 8})
        self.assertEqual(a1["m4"]["claimed_but_none"], 1)
        self.assertEqual(a1["guardrails"]["max_steps_runs"], 1)
        self.assertEqual(a1["guardrails"]["undo_restored"], 2)


if __name__ == "__main__":
    unittest.main()
