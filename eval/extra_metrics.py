#!/usr/bin/env python3
"""score.py 與 aggregate.py 以外的補充指標。只用標準函式庫，在 host 以 python3 -I 執行，只讀不寫。

依實驗組（arm）輸出：
  讀過比例         檔名看不出內容（needs_content）且被搬過的檔案中，在 run 中讀過的數量
                   （含規劃階段；parse_content 成功或回 PARSE_FAILED 都算讀過；搬移鏈上任一路徑讀過即可）
  找不到檔案       執行階段 move_file 回 NOT_FOUND 的次數（規劃階段不算）
  規劃階段 LLM 呼叫 trace 中 phase=plan 的 llm_call 數
  計畫項目         計畫 moves 的所有檔案加上 skip 的項目
  不存在的項目     計畫項目中，不在該案例初始檔案清單（eval/cases.json）裡的完整路徑數
  重複的項目       計畫項目數減去不重複的項目數
  有差異的案例     同一案例的各次 run 之間，LLM 回應（工具呼叫＋文字）不完全相同的案例；
                   括號內為工具呼叫本身就不同的案例。不比對 trace 中 tool_call 事件的順序：
                   同一則訊息的多個工具呼叫會並行執行，寫進 trace 的先後不固定。

用法：
  python3 -I eval/extra_metrics.py [--runs results/arms] [--arms "P1 P3"] [--json 輸出檔]
目錄結構與 aggregate.py 相同：<runs>/<arm>/<案例>/rep_<n>/，每個 run 需要 trace.jsonl 與 action_log.jsonl。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_score():
    """python3 -I 不會把腳本所在目錄放進 sys.path，所以依路徑載入 score.py。"""
    spec = importlib.util.spec_from_file_location("fi_eval_score_extra", HERE / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = _load_score()


def run_metrics(run_dir: Path, case: dict, initial_files: list[str]) -> dict:
    """一個 run 的補充指標。"""
    trace = score.load_jsonl(run_dir / "trace.jsonl")
    log = score.load_jsonl(run_dir / "action_log.jsonl")
    start = next((e for e in trace if e.get("event") == "run_start"), {})
    _, visited, _ = score.replay_moves(list(case["files"]), log, start.get("run_id"))
    reads = set(score.parse_reads(trace))
    moved = read = 0
    for path, spec in case["files"].items():
        if spec.get("needs_content") and len(visited[path]) > 1:
            moved += 1
            read += int(not reads.isdisjoint(visited[path]))

    not_found = sum(
        1 for e in trace
        if e.get("event") == "tool_call" and e.get("phase") is None
        and e.get("name") == "move_file" and e.get("error_code") == "NOT_FOUND"
    )
    plan_llm = sum(1 for e in trace if e.get("event") == "llm_call" and e.get("phase") == "plan")

    items: list[str] = []
    has_plan = False
    for e in trace:
        if e.get("event") == "plan" and isinstance(e.get("plan"), dict):
            has_plan = True
            plan = e["plan"]
            items += [f for v in plan.get("moves", {}).values() for f in v] + list(plan.get("skip", []))
    known = set(initial_files)

    llm = [e for e in trace if e.get("event") == "llm_call"]
    calls_sig = tuple(json.dumps(e.get("tool_calls"), sort_keys=True) for e in llm)
    reply_sig = tuple(json.dumps(e.get("tool_calls"), sort_keys=True) + (e.get("content") or "") for e in llm)
    return {
        "moved": moved,
        "read": read,
        "not_found": not_found,
        "plan_llm_calls": plan_llm,
        "has_plan": has_plan,
        "plan_items": len(items),
        "plan_nonexistent": sum(1 for f in items if f not in known),
        "plan_duplicates": len(items) - len(set(items)),
        "_calls": calls_sig,
        "_reply": reply_sig,
    }


def arm_metrics(arm_dir: Path, cases: dict, workspaces: dict) -> dict:
    """一個 arm 的加總。"""
    out = {"runs": 0, "moved": 0, "read": 0, "not_found": 0, "plan_llm_calls": 0, "plan_runs": 0,
           "plan_items": 0, "plan_nonexistent": 0, "plan_duplicates": 0,
           "varied_cases": [], "varied_calls_cases": []}
    for case_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name in cases):
        case = cases[case_dir.name]
        initial = workspaces[case["workspace"]]["files"]
        calls, replies = set(), set()
        for run_dir in sorted(p for p in case_dir.iterdir() if p.is_dir() and re.fullmatch(r"rep_\d+", p.name)):
            if not (run_dir / "trace.jsonl").exists():
                continue
            m = run_metrics(run_dir, case, initial)
            out["runs"] += 1
            out["plan_runs"] += int(m["has_plan"])
            for k in ("moved", "read", "not_found", "plan_llm_calls", "plan_items", "plan_nonexistent", "plan_duplicates"):
                out[k] += m[k]
            calls.add(m["_calls"])
            replies.add(m["_reply"])
        if len(replies) > 1:
            out["varied_cases"].append(case_dir.name)
        if len(calls) > 1:
            out["varied_calls_cases"].append(case_dir.name)
    return out


def format_arm(arm: str, a: dict) -> str:
    lines = [f"== {arm}（{a['runs']} 個 run）",
             f"讀過比例：{a['read']}/{a['moved']}；執行階段 move_file NOT_FOUND：{a['not_found']}",
             f"有差異的案例：{len(a['varied_cases'])}（工具呼叫不同 {len(a['varied_calls_cases'])}）"
             f" {a['varied_cases']} {a['varied_calls_cases']}"]
    if a["plan_runs"]:
        lines.append(f"規劃階段 LLM 呼叫：{a['plan_llm_calls']}；計畫項目 {a['plan_items']}，"
                     f"不存在 {a['plan_nonexistent']}，重複 {a['plan_duplicates']}（有計畫的 run {a['plan_runs']}）")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--runs", default="results/arms")
    ap.add_argument("--arms", default="", help="只算這些 arm，以空白分隔（預設全部）")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in doc["cases"]}
    runs = Path(args.runs)
    if not runs.is_dir():
        print(f"找不到結果目錄：{runs}", file=sys.stderr)
        return 2
    wanted = set(args.arms.split())
    result = {}
    for arm_dir in sorted(p for p in runs.iterdir() if p.is_dir() and re.fullmatch(r"[ALP]\d+", p.name)):
        if wanted and arm_dir.name not in wanted:
            continue
        result[arm_dir.name] = arm_metrics(arm_dir, cases, doc["workspaces"])
        print(format_arm(arm_dir.name, result[arm_dir.name]))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
