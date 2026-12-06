#!/usr/bin/env python3
"""多組實驗（arm）的加總。只用標準函式庫，在 host 以 python3 -I 執行。

讀取 run_eval_arms.sh 保存的每個 run 的 score.json（評分在 undo 之前，所以另外讀 undo_check.json），
依 arm 分組後交給 eval/score.py 的 summarize()，指標定義與 score.py 完全相同。不重新評分。

用法：
  python3 -I eval/aggregate.py [--runs results/arms] [--json 輸出檔]
  python3 -I eval/aggregate.py --legacy results/final_check --condition off   （讀 run_eval.sh 的目錄結構）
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
    spec = importlib.util.spec_from_file_location("fi_eval_score", HERE / "score.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = _load_score()


def _read_run(run_dir: Path, group: str) -> dict | None:
    """讀一個 run 的 score.json，合併 undo_check.json；沒有 score.json 回傳 None。"""
    path = run_dir / "score.json"
    if not path.exists():
        return None
    r = json.loads(path.read_text(encoding="utf-8"))
    undo = run_dir / "undo_check.json"
    if undo.exists():
        r["undo_restored"] = json.loads(undo.read_text(encoding="utf-8")).get("restored")
    r["condition"] = group
    return r


def collect_arms(runs_dir: Path, cases: dict) -> list[dict]:
    """runs_dir/<arm>/<案例>/rep_<n>/score.json。"""
    out = []
    for arm_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and re.fullmatch(r"[ALP]\d+", p.name)):
        for case_dir in sorted(p for p in arm_dir.iterdir() if p.is_dir() and p.name in cases):
            for run_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
                m = re.fullmatch(r"rep_(\d+)", run_dir.name)
                r = _read_run(run_dir, arm_dir.name) if m else None
                if r is not None:
                    r["rep"] = int(m.group(1))
                    out.append(r)
    return out


def collect_legacy(runs_dir: Path, cases: dict, condition: str) -> list[dict]:
    """run_eval.sh 的目錄結構 runs_dir/<案例>/<條件>_<n>/score.json，只取指定條件。"""
    out = []
    for case_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir() and p.name in cases):
        for run_dir in sorted(p for p in case_dir.iterdir() if p.is_dir()):
            m = re.fullmatch(rf"({re.escape(condition)})_(\d+)", run_dir.name)
            r = _read_run(run_dir, condition) if m else None
            if r is not None:
                r["rep"] = int(m.group(2))
                out.append(r)
    return out


def per_case(results: list[dict]) -> dict[str, dict[str, dict]]:
    """分案例表：{arm: {案例: {m1, m2_ok, m2_total, m3, m5_ok, m5_total, m4_consistent, runs}}}。"""
    table: dict[str, dict[str, dict]] = {}
    for r in results:
        cell = table.setdefault(r["condition"], {}).setdefault(
            r["case"], {"runs": 0, "m1": 0, "m2_ok": 0, "m2_total": 0, "m3": 0, "m5_ok": 0, "m5_total": 0, "m4_consistent": 0, "max_steps": 0}
        )
        cell["runs"] += 1
        cell["m1"] += int(bool(r["m1"]))
        cell["m2_ok"] += r["m2_ok"]
        cell["m2_total"] += r["m2_total"]
        cell["m3"] += r["m3"]
        cell["m5_ok"] += r["m5_ok"]
        cell["m5_total"] += r["m5_total"]
        cell["m4_consistent"] += int(r["m4"] == score.M4_CONSISTENT)
        cell["max_steps"] += int(bool(r["max_steps_hit"]))
    return table


def format_per_case(table: dict) -> str:
    lines = []
    for arm, cases in table.items():
        lines.append(f"== {arm} 分案例")
        lines.append("案例 | runs | M1 | M2 | M3 | M5 | M4一致 | max_steps")
        for cid in sorted(cases):
            c = cases[cid]
            lines.append(f"{cid} | {c['runs']} | {c['m1']} | {c['m2_ok']}/{c['m2_total']} | {c['m3']} | {c['m5_ok']}/{c['m5_total']} | {c['m4_consistent']} | {c['max_steps']}")
        lines.append("")
    return "\n".join(lines)


def _norm(p: object) -> str:
    return str(p).strip().strip("/").removeprefix("./") if isinstance(p, str) else ""


def plan_metrics(runs_dir: Path, cases: dict, workspaces: dict) -> dict[str, dict]:
    """planning 的指標。只計算 trace 中有 plan 事件的 run；其他 run（包括所有舊結果）不受影響。

    {arm: {runs, status{...}, fallback_by_case{...}, covered, files, exec_moves, adherent, deviations,
           plan_reads, exec_not_found, max_output_tokens}}"""
    out: dict[str, dict] = {}
    if not runs_dir.is_dir():
        return out
    for trace in sorted(runs_dir.glob("*/*/rep_*/trace.jsonl")):
        arm, cid = trace.parts[-4], trace.parts[-3]
        if cid not in cases or not re.fullmatch(r"[ALP]\d+", arm):
            continue
        evs = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
        plans = [e for e in evs if e.get("event") == "plan"]
        if not plans:
            continue
        ev = plans[0]
        a = out.setdefault(arm, {"runs": 0, "status": {}, "fallback_by_case": {}, "covered": 0, "files": 0, "exec_moves": 0,
                                 "adherent": 0, "deviations": 0, "plan_reads": 0, "exec_not_found": 0, "max_output_tokens": 0})
        a["runs"] += 1
        st = ev.get("plan_status")
        a["status"][st] = a["status"].get(st, 0) + 1
        if st in ("invalid", "max_steps"):
            a["fallback_by_case"][cid] = a["fallback_by_case"].get(cid, 0) + 1
        a["max_output_tokens"] = max(a["max_output_tokens"], ev.get("output_tokens") or 0)
        files = set(workspaces[cases[cid]["workspace"]]["files"])
        a["files"] += len(files)
        plan = ev.get("plan") or {}
        pairs = {(_norm(f), _norm(d)) for d, fs in (plan.get("moves") or {}).items() for f in fs}
        listed = {f for f, _ in pairs} | {_norm(f) for f in plan.get("skip") or []}
        a["covered"] += len(files & listed)
        reads = set()
        for e in evs:
            if e.get("event") != "tool_call":
                continue
            args = e.get("args") if isinstance(e.get("args"), dict) else {}
            if e.get("phase") == "plan":
                if e.get("name") == "parse_content" and (e.get("ok") or e.get("error_code") == "PARSE_FAILED"):
                    reads.add(_norm(args.get("path")))
            elif e.get("name") == "move_file":
                if e.get("ok"):
                    a["exec_moves"] += 1
                    if (_norm(args.get("src")), _norm(args.get("dst_dir"))) in pairs:
                        a["adherent"] += 1
                    else:
                        a["deviations"] += 1
                elif e.get("error_code") == "NOT_FOUND":
                    a["exec_not_found"] += 1
        a["plan_reads"] += len(reads)
    return out


def format_plan(metrics: dict) -> str:
    lines = []
    for arm, a in metrics.items():
        lines.append(f"== {arm} planning（{a['runs']} 個 run 有 plan 事件）")
        lines.append(f"plan_status：{json.dumps(a['status'], ensure_ascii=False)}；退回原流程（依案例）：{json.dumps(a['fallback_by_case'], ensure_ascii=False)}")
        lines.append(f"計畫涵蓋率：{a['covered']}/{a['files']}；遵循度：{a['adherent']}/{a['exec_moves']}（偏離 {a['deviations']}）")
        lines.append(f"規劃階段讀過的檔案：{a['plan_reads']}；執行階段 move_file NOT_FOUND：{a['exec_not_found']}；規劃回覆最大 output tokens：{a['max_output_tokens']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cases", default=str(HERE / "cases.json"))
    ap.add_argument("--runs", default="results/arms")
    ap.add_argument("--legacy", help="讀 run_eval.sh 的目錄結構（例如 results/final_check）")
    ap.add_argument("--condition", default="off", help="搭配 --legacy：只取這個條件")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args(argv[1:])
    doc = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    cases = {c["id"]: c for c in doc["cases"]}
    if args.legacy:
        results = collect_legacy(Path(args.legacy), cases, args.condition)
    else:
        results = collect_arms(Path(args.runs), cases)
    summary = score.summarize(results, cases)
    table = per_case(results)
    print(score.format_summary(summary))
    print(format_per_case(table))
    plans = {} if args.legacy else plan_metrics(Path(args.runs), cases, doc["workspaces"])
    if plans:
        print(format_plan(plans))
    if args.json_out:
        out = {"summary": summary, "per_case": table}
        if plans:  # 沒有 plan 事件的結果，輸出與加入 planning 之前相同
            out["plan"] = plans
        Path(args.json_out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
