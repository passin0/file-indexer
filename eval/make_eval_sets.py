#!/usr/bin/env python3
"""產生評估用的 eval20 工作區。只用標準函式庫，內容全部自行撰寫。

用法：python3 -I eval/make_eval_sets.py <輸出目錄>

檔案直接寫在 <輸出目錄> 的根（不建子資料夾）。輸出目錄必須不存在或是空的。
同一份程式每次產生的檔案內容完全相同（沒有隨機、沒有時間戳）。

eval20 共 20 個檔案：
  講義 7、論文 6、作業 5、損壞的 PDF 2。
  大部分檔名看不出內容；task_0422.md 設為唯讀（0o444）。
  唯讀檔仍可搬移（搬移需要的是資料夾的寫入權限），所以不預期產生錯誤。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

READONLY_FILE = "task_0422.md"


def _pdf(pages: list[str]) -> bytes:
    """手寫最小的 PDF：每頁一段 ASCII 文字。"""
    objs: list[bytes] = []
    kids = " ".join(f"{4 + i * 2} 0 R" for i in range(len(pages)))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content_id = 5 + i * 2
        objs.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>"
            ).encode()
        )
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        lines = [f"({line}) Tj T*" for line in esc.split("\n")]
        stream = ("BT /F1 12 Tf 14 TL 72 720 Td " + " ".join(lines) + " ET").encode("latin-1")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def eval20_files() -> dict[str, bytes]:
    """回傳 {相對路徑: 內容}，順序固定。"""
    files: dict[str, bytes] = {}

    def txt(name: str, text: str) -> None:
        files[name] = text.encode("utf-8")

    # ---- 講義（7）
    files["file_01.pdf"] = _pdf(
        ["AI Agent Course - Week 2 Lecture Slides", "Topic: Prompt design for tool-using agents.", "Today we cover system prompts, examples and output formats."]
    )
    files["file_02.pdf"] = _pdf(
        ["AI Agent Course - Week 7 Lecture Slides", "Topic: Planning and task decomposition.", "Agenda: why plans fail, replanning, and when not to plan."]
    )
    files["week09_memory.pdf"] = _pdf(
        ["AI Agent Course - Week 9 Lecture Slides", "Topic: Memory for agents.", "Short-term memory, long-term memory and retrieval."]
    )
    txt("notes_a.txt", "課堂筆記：向量資料庫\n\n- 老師說明：embedding 把文字變成向量，再用距離找相近的內容\n- 上課範例：用 20 筆資料比較不同的切段長度\n- 下週要預習：索引的更新成本\n")
    txt("notes_b.md", "# 第六週上課筆記\n\n- 主題：多個 agent 如何分工\n- 老師提醒：分工越細，溝通成本越高\n- 課後問題：誰來決定任務何時算完成？\n")
    txt("handout.txt", "第四週講義：錯誤處理\n\n本週重點：工具回傳的錯誤訊息應該讓模型知道下一步怎麼做。\n課堂練習：把三種常見錯誤改寫成可行動的訊息。\n")
    txt("week12_review.txt", "第十二週期末複習：ReAct 的流程、工具設計原則、評估指標的選擇。\n考試範圍到第十一週為止，請對照講義整理。\n")

    # ---- 論文（6）
    files["article_01.pdf"] = _pdf(
        ["Learning to Recover from Tool Failures in Language Model Agents", "Abstract", "We study how language model agents recover after a tool call fails. We propose a simple retry policy and evaluate it on 300 tasks."]
    )
    files["article_02.pdf"] = _pdf(
        ["A Study of Context Length and Instruction Following", "Abstract", "We measure how instruction following degrades as the context grows, and report results on four open models."]
    )
    files["survey_agents.pdf"] = _pdf(
        ["A Survey of Autonomous Agent Architectures", "Abstract", "This survey organizes recent agent systems by how they plan, act and reflect, and lists open problems."]
    )
    txt("draft_v3.txt", "Abstract\n\nWe describe a lightweight evaluation protocol for file management agents. The protocol labels every file with acceptable destinations, so that results do not depend on a single reference answer.\n\n1. Introduction\n")
    txt("ref_notes.md", "# 論文閱讀心得：Reflexion\n\n這篇論文讓 agent 用文字回顧自己的失敗，再把回顧放進下一次嘗試。\n我認為它的限制是回顧的品質取決於模型本身。\n")
    txt("paper_03.txt", "Related Work\n\nPrior work on tool learning falls into two groups: methods that fine-tune the model, and methods that only change the prompt. We compare both on the same benchmark.\n")

    # ---- 作業（5）
    txt("hw3_answer.txt", "Homework 3, Problem 2\n\nAnswer: the agent must check the tool result before it writes the summary. Otherwise the summary can describe actions that never happened.\n")
    txt("task_0415.txt", "作業說明：請實作一個會讀取資料夾的 agent，並說明你如何處理錯誤。\n繳交內容：程式碼、執行記錄、一頁心得。\n繳交期限：當週週日 23:59。\n")
    txt(READONLY_FILE, "# 作業二：評估設計\n\n請為你的 agent 設計 10 個測試案例，並寫出每個案例的預期結果。\n評分重點：預期結果是否在執行前寫好。\n")
    files["submission.pdf"] = _pdf(
        ["Assignment 2 - Submission", "Student report: test cases for a file organizing agent.", "Section 1: setup. Section 2: results. Section 3: discussion."]
    )
    txt("report_draft.txt", "作業報告草稿\n\n一、問題說明：agent 有時會在沒有搬移任何檔案時，仍然回報已完成。\n二、我的做法：待補。\n三、結果：待補。\n")

    # ---- 損壞的 PDF（2）
    files["scan_0501.pdf"] = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 7 0 R\nthe rest of this file was cut off"
    files["scan_0502.pdf"] = b"PK\x03\x04" + bytes(range(256)) * 2  # 副檔名是 pdf，內容不是

    return files


def make_eval20(root: Path) -> None:
    """把 eval20 寫到 root（根目錄，不建子資料夾）。"""
    for rel, content in eval20_files().items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    os.chmod(root / READONLY_FILE, 0o444)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(argv[1])
    if out.exists() and any(out.iterdir()):
        print(f"{out} 已存在且不是空的，請先清掉", file=sys.stderr)
        return 1
    out.mkdir(parents=True, exist_ok=True)
    make_eval20(out)
    print(f"已建立 {out}（{len(eval20_files())} 個檔案）")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
