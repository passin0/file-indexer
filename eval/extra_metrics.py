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
  任務結束前檢查   run_end 的 final_check 值的分布（off 以外），以及檢查階段的工具呼叫數（check_tool_calls）
  被擋的呼叫       run_end 的 blocked_calls 合計（只有 loop guard 開啟時才寫出）
  淨搬移           最後位置和原本不同的檔案數（依 action log 重播，與 score.py 的 net_moves 相同）

用法：
  python3 -I eval/extra_metrics.py [--runs results/arms] [--arms "P1 P3"] [--json 輸出檔]
支援兩種目錄結構，每個 run 需要 trace.jsonl 與 action_log.jsonl：
  run_eval_arms.sh：<runs>/<arm>/<案例>/rep_<n>/        依 arm 分組
  run_eval.sh：     <runs>/<案例>/<條件>_<n>/           依條件（off／on）分組，--arms 指定條件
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
    final, visited, _ = score.replay_moves(list(case["files"]), log, start.get("run_id"))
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

    end = next((e for e in reversed(trace) if e.get("event") == "run_end"), {})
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
        "final_check": end.get("final_check") or "off",
        "check_tool_calls": end.get("check_tool_calls") or 0,
        "blocked_calls": end.get("blocked_calls") or 0,
        "net_moves": sum(1 for f in case["files"] if final[f] != f),
        "_calls": calls_sig,
        "_reply": reply_sig,
    }


SUM_KEYS = ("moved", "read", "not_found", "plan_llm_calls", "plan_items", "plan_nonexistent", "plan_duplicates",
            "check_tool_calls", "blocked_calls", "net_moves")


def iter_runs(runs_dir: Path, cases: dict):
    """依目錄結構產生（分組, 案例 id, run 目錄）。"""
    if any((runs_dir / cid).is_dir() for cid in cases):  # run_eval.sh：<案例>/<條件>_<n>/
        for case_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name in cases):
            for run_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
                m = re.fullmatch(r"(\w+)_(\d+)", run_dir.name)
                if m:
                    yield m.group(1), case_dir.name, run_dir
        return
    for arm_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and re.fullmatch(r"[ALP]\d+", p.name)):
        for case_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name in cases):
            for run_dir in sorted(p for p in case_dir.iterdir() if p.is_dir() and re.fullmatch(r"rep_\d+", p.name)):
                yield arm_dir.name, case_dir.name, run_dir


def collect(runs_dir: Path, cases: dict, workspaces: dict, wanted: set[str] | None = None) -> dict[str, dict]:
    """依分組加總。"""
    out: dict[str, dict] = {}
    sigs: dict[tuple[str, str], tuple[set, set]] = {}
    for group, cid, run_dir in iter_runs(runs_dir, cases):
        if wanted and group not in wanted:
            continue
        if not (run_dir / "trace.jsonl").exists():
            continue
        case = cases[cid]
        m = run_metrics(run_dir, case, workspaces[case["workspace"]]["files"])
        a = out.setdefault(group, {"runs": 0, "plan_runs": 0, **{k: 0 for k in SUM_KEYS},
                                   "final_check": {}, "varied_cases": [], "varied_calls_cases": []})
        a["runs"] += 1
        a["plan_runs"] += int(m["has_plan"])
        for k in SUM_KEYS:
            a[k] += m[k]
        if m["final_check"] != "off":
            a["final_check"][m["final_check"]] = a["final_check"].get(m["final_check"], 0) + 1
        calls, replies = sigs.setdefault((group, cid), (set(), set()))
        calls.add(m["_calls"])
        replies.add(m["_reply"])
    for (group, cid), (calls, replies) in sorted(sigs.items()):
        if len(replies) > 1:
            out[group]["varied_cases"].append(cid)
        if len(calls) > 1:
            out[group]["varied_calls_cases"].append(cid)
    return out


def format_group(name: str, a: dict) -> str:
    lines = [f"== {name}（{a['runs']} 個 run）",
             f"讀過比例：{a['read']}/{a['moved']}；執行階段 move_file NOT_FOUND：{a['not_found']}；淨搬移：{a['net_moves']}",
             f"有差異的案例：{len(a['varied_cases'])}（工具呼叫不同 {len(a['varied_calls_cases'])}）"
             f" {a['varied_cases']} {a['varied_calls_cases']}"]
    if a["plan_runs"]:
        lines.append(f"規劃階段 LLM 呼叫：{a['plan_llm_calls']}；計畫項目 {a['plan_items']}，"
                     f"不存在 {a['plan_nonexistent']}，重複 {a['plan_duplicates']}（有計畫的 run {a['plan_runs']}）")
    if a["final_check"]:
        lines.append(f"任務結束前檢查：{dict(sorted(a['final_check'].items()))}；檢查階段工具呼叫：{a['check_tool_calls']}")
    if a["blocked_calls"]:
        lines.append(f"被擋的呼叫：{a['blocked_calls']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--runs", default="results/arms")
    ap.add_argument("--arms", default="", help="只算這些 arm（或 run_eval.sh 的條件），以空白分隔（預設全部）")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv)

    doc = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in doc["cases"]}
    runs = Path(args.runs)
    if not runs.is_dir():
        print(f"找不到結果目錄：{runs}", file=sys.stderr)
        return 2
    result = collect(runs, cases, doc["workspaces"], set(args.arms.split()))
    for name, a in result.items():
        print(format_group(name, a))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
