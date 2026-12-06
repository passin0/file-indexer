"""Q-11、Q-12：run_eval.sh 的順序（--dry-run）與安全。"""

from __future__ import annotations

import re
import subprocess
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/run_eval.sh"


class DryRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = subprocess.run([str(SCRIPT), "--dry-run"], capture_output=True, text=True, check=True).stdout
        cls.runs = re.findall(r"^run (\d+)/(\d+)：(E\d\d) (off|on) #(\d+)（(\w+)）$", cls.out, re.M)

    def test_q11_96_runs_interleaved(self):
        self.assertEqual(len(self.runs), 96)
        self.assertEqual({r[1] for r in self.runs}, {"96"})
        self.assertEqual([r[3] for r in self.runs], ["off", "on"] * 48)
        self.assertEqual(len({(r[2], r[3], r[4]) for r in self.runs}), 96)
        self.assertEqual(sorted({r[2] for r in self.runs}), [f"E{i:02d}" for i in range(1, 13)])
        self.assertEqual(sorted({r[4] for r in self.runs}), ["1", "2", "3", "4"])

    def test_q11_step_order_per_run(self):
        blocks = re.split(r"^run ", self.out, flags=re.M)[1:]
        self.assertEqual(len(blocks), 96)
        order = ["準備工作區", "執行 run", "複製到", "評分", "undo", "比對"]
        for b in blocks:
            positions = [b.index(f" {i + 1} {name}") for i, name in enumerate(order)]
            self.assertEqual(positions, sorted(positions))

    def test_dry_run_touches_nothing(self):
        before = (REPO / "results/final_check").exists()
        subprocess.run([str(SCRIPT), "--dry-run", "--cases", "E03", "--reps", "1"], check=True, capture_output=True)
        self.assertEqual((REPO / "results/final_check").exists(), before)


class Safety(unittest.TestCase):
    text = SCRIPT.read_text(encoding="utf-8")

    def test_q12_only_demo_workspace_is_mounted(self):
        mounts = re.findall(r'-v "([^"]+)"', self.text)
        self.assertTrue(mounts)
        self.assertEqual({m.split(":")[0] for m in mounts}, {"${workspace}"})
        self.assertIn('workspace="${repo_root}/demo_workspace"', self.text)

    def test_q12_rm_uses_guarded_variables(self):
        for line in self.text.splitlines():
            if re.search(r"\brm -rf\b", line) and not line.lstrip().startswith("#"):
                self.assertRegex(line, r"\$\{\w+:\?\}", line)

    def test_q12_mixed_uses_temp_dir_and_cp_a(self):
        self.assertIn("mktemp -d", self.text)
        self.assertIn('cp -a -- "${tmp:?}/mixed/." "${workspace}/"', self.text)

    def test_q12_no_forbidden_podman_options(self):
        for bad in ("--privileged", "--cap-add", "label=disable", "podman.sock", "docker.sock"):
            self.assertNotIn(bad, self.text)

    def test_q12_network_host_only_on_run(self):
        for line in self.text.splitlines():
            if "podman run" in line and "--network=host" in line:
                self.assertIn('"${IMAGE}" run ', line)
        undo_lines = [l for l in self.text.splitlines() if "podman run" in l and '"${IMAGE}" undo' in l]
        self.assertTrue(undo_lines and all("--network" not in l for l in undo_lines))

    def test_final_check_set_explicitly(self):
        self.assertIn('-e "AGENT_FINAL_CHECK=${cond}"', self.text)


if __name__ == "__main__":
    unittest.main()
