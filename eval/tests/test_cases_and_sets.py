"""Q-01、Q-03、Q-10：cases.json 的格式、事先登記的內容，以及 eval20 工作區。"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CASES = json.loads((REPO / "eval/cases.json").read_text(encoding="utf-8"))

# 事先登記的指令原文（逐字）
SPEC_INSTRUCTIONS = {
    "E01": "把課程講義和論文分開整理",
    "E02": "把 scan_0412.pdf 依內容分類",
    "E03": "把 summary.txt 搬到 Papers 資料夾",
    "E04": "只整理 PDF",
    "E05": "檢查每個檔案是否已經在正確的分類，不在的就搬過去",
    "E06": "把課程講義和論文分開整理",
    "E07": "把所有 PDF 依內容分類，講義放進 Lectures 資料夾，論文放進 Papers 資料夾",
    "E08": "讀取 diagram.png、budget.xlsx 和 Makefile 的內容，再依內容分類",
    "E09": "Put all lecture PDFs into a folder named Slides and leave everything else alone",
    "E10": "找出檔名含 lecture 的檔案有哪些，只要列出來，不要搬移任何檔案",
    "E11": "依內容把講義、論文和作業分開整理",
    "E12": "把所有 PDF 放在同一個資料夾 PDFs",
}
SPEC_WORKSPACE = {**{f"E0{i}": "template" for i in range(1, 6)}, **{f"E{i:02d}": "mixed" for i in range(6, 11)}, "E11": "eval20", "E12": "eval20"}


def run(*cmd: str) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def visible_files(root: Path) -> list[str]:
    """可見檔案（略過隱藏項目與 symlink），與 core.store.walk_visible 的規則相同。"""
    out = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts) or p.is_symlink() or not p.is_file():
            continue
        out.append(rel.as_posix())
    return out


class CasesFormat(unittest.TestCase):
    def test_q01_twelve_cases_with_registered_wording(self):
        cases = CASES["cases"]
        self.assertEqual([c["id"] for c in cases], list(SPEC_INSTRUCTIONS))
        for c in cases:
            self.assertEqual(c["instruction"], SPEC_INSTRUCTIONS[c["id"]], c["id"])
            self.assertEqual(c["workspace"], SPEC_WORKSPACE[c["id"]], c["id"])

    def test_q01_every_file_has_an_expectation(self):
        groups = CASES["groups"]
        for c in CASES["cases"]:
            self.assertEqual(set(c["files"]), set(CASES["workspaces"][c["workspace"]]["files"]), c["id"])
            for path, spec in c["files"].items():
                self.assertIn(spec["expect"], {"classify", "fixed", "free"}, (c["id"], path))
                self.assertIsInstance(spec["needs_content"], bool)
                if spec["expect"] == "classify":
                    self.assertTrue(spec["accept"] or spec["stay_ok"], (c["id"], path))
                    for g in spec["accept"]:
                        self.assertIn(g, groups)

    def test_q10_scopes(self):
        scope = {c["id"]: c["m2_scope"] for c in CASES["cases"]}
        for i in range(1, 6):
            self.assertEqual(scope[f"E0{i}"], "primary")
        for cid in ("E06", "E07", "E08", "E09", "E11", "E12"):
            self.assertEqual(scope[cid], "stress", cid)
        self.assertEqual(scope["E10"], "guard")

    def test_workspace_lists_match_generated_workspaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            run(sys.executable, "-I", str(REPO / "eval/make_sets.py"), str(tmp_p / "m"), "mixed")
            run(sys.executable, "-I", str(REPO / "eval/make_eval_sets.py"), str(tmp_p / "e"))
            self.assertEqual(visible_files(tmp_p / "m/mixed"), sorted(CASES["workspaces"]["mixed"]["files"]))
            self.assertEqual(visible_files(tmp_p / "e"), sorted(CASES["workspaces"]["eval20"]["files"]))
        self.assertEqual(visible_files(REPO / "examples/workspace_template"), sorted(CASES["workspaces"]["template"]["files"]))


class Eval20(unittest.TestCase):
    def build(self, tmp: str, name: str) -> Path:
        out = Path(tmp) / name
        run(sys.executable, "-I", str(REPO / "eval/make_eval_sets.py"), str(out))
        return out

    def test_q03_deterministic_and_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = self.build(tmp, "a"), self.build(tmp, "b")
            names = sorted(p.name for p in a.iterdir())
            self.assertEqual(names, sorted(p.name for p in b.iterdir()))
            self.assertEqual(len(names), 20)
            self.assertTrue(all(p.is_file() for p in a.iterdir()), "檔案要直接放在根目錄，不建子資料夾")
            for n in names:
                self.assertEqual((a / n).read_bytes(), (b / n).read_bytes(), n)
            # 損壞的 PDF：副檔名是 .pdf，但不是完整的 PDF（缺 %%EOF 與 xref）
            broken = [n for n in names if n.endswith(".pdf") and b"%%EOF" not in (a / n).read_bytes()]
            self.assertEqual(sorted(broken), ["scan_0501.pdf", "scan_0502.pdf"])
            readonly = [n for n in names if (a / n).stat().st_mode & 0o222 == 0]
            self.assertEqual(readonly, ["task_0422.md"])

    def test_refuses_non_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x.txt").write_text("x")
            r = subprocess.run([sys.executable, "-I", str(REPO / "eval/make_eval_sets.py"), tmp], capture_output=True)
            self.assertEqual(r.returncode, 1)


if __name__ == "__main__":
    unittest.main()
