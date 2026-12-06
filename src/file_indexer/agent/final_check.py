"""任務結束前檢查的報告。C1–C5 全部由程式計算，不經 LLM。

只讀 action log、trace 紀錄與檔案系統；唯一會寫入的是 C1 呼叫的既有 `Store.rebuild_index()`。
報告的欄位名稱與 trace 的 final_check 事件相同：trace 記錄的就是模型看到的內容。
"""

from __future__ import annotations

import json
from typing import Any

from file_indexer.core.result import ErrorCode, OpError
from file_indexer.core.store import Store, walk_visible
from file_indexer.core.workspace import Workspace

UNTOUCHED_LIMIT = 50  # C5 最多列出的檔案數
ARG_MAX_CHARS = 200  # C4 回填 LLM 傳來的字串時的長度上限

PATH_ARG_KEYS = ("path", "src", "subdir")  # C4 的 path 欄位依序取第一個存在的參數


def _read_path(ws: Workspace, raw: Any) -> str | None:
    """把 parse_content 的路徑參數轉成相對路徑；無法解析（工作區外、隱藏路徑、型別錯誤）回傳 None。"""
    try:
        return ws.to_rel(ws.resolve(raw))
    except OpError:
        return None


def read_paths(ws: Workspace, records: list[dict[str, Any]]) -> set[str]:
    """本次 run 讀過的路徑：parse_content 成功，或回 PARSE_FAILED 都算（C3）。"""
    out: set[str] = set()
    for r in records:
        if r["name"] != "parse_content":
            continue
        if not (r["ok"] or r["error_code"] == ErrorCode.PARSE_FAILED):
            continue
        args = r["args"]
        rel = _read_path(ws, args.get("path") if isinstance(args, dict) else None)
        if rel:
            out.add(rel)
    return out


def _move_chains(moves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """依搬移順序串成搬移鏈：a.txt 搬到 X/a.txt 再搬到 Y/a.txt，是同一個檔案的一條鏈。"""
    chains: list[dict[str, Any]] = []
    for m in moves:
        chain = next((c for c in chains if c["cur"] == m["src"]), None)
        if chain is None:
            chain = {"origin": m["src"], "cur": m["src"], "paths": {m["src"]}}
            chains.append(chain)
        chain["cur"] = m["dst"]
        chain["paths"].add(m["dst"])
    return chains


def _clip(value: Any) -> Any:
    """C4 原樣回填 LLM 傳來的字串（不解析成絕對路徑），只限制長度。"""
    if isinstance(value, str) and len(value) > ARG_MAX_CHARS:
        return value[:ARG_MAX_CHARS] + "…"
    return value


def failed_calls(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """C4：本次 run 失敗的工具呼叫（工具名稱、路徑、錯誤代碼）。"""
    out = []
    for r in records:
        if r["ok"]:
            continue
        args = r["args"] if isinstance(r["args"], dict) else {}
        path = next((args[k] for k in PATH_ARG_KEYS if k in args), None)
        item: dict[str, Any] = {"tool": _clip(r["name"]), "path": _clip(path), "error_code": r["error_code"]}
        if "dst_dir" in args:
            item["dst_dir"] = _clip(args["dst_dir"])
        out.append(item)
    return out


def build_report(ws: Workspace, store: Store, run_id: str, records: list[dict[str, Any]]) -> tuple[dict[str, Any], int]:
    """計算 C1–C5。回傳 (報告, 呼叫當下 action log 最後一筆的 seq)。

    任何失敗（OpError、OSError、ValueError）都由呼叫端轉成 report_error。
    """
    # C1：既有的 rebuild_index()，檢查與修復一次完成
    rebuilt = store.rebuild_index()
    index_rebuild = {"added": rebuilt["added"], "removed": rebuilt["removed"], "recovered": rebuilt["recovered"]}

    # C2：本次 run 的異動（尚未被還原的搬移與資料夾，另列被還原的動作）
    log = store.read_log()
    boundary = log[-1]["seq"] if log else 0
    mine = [e for e in log if e.get("run_id") == run_id]
    undone_seqs = store.undone_seqs(log)
    pending = [e for e in mine if e.get("op") in ("mkdir", "move") and e["seq"] not in undone_seqs]
    moves = [{"src": e["src"], "dst": e["dst"]} for e in pending if e["op"] == "move"]
    mkdirs = [p for e in pending if e["op"] == "mkdir" for p in e.get("created", [])]
    by_seq = {e["seq"]: e for e in log}
    undone = []
    for e in mine:
        if e.get("op") != "undo":
            continue
        target = by_seq.get(e.get("target_seq"), {})
        item: dict[str, Any] = {"seq": e.get("target_seq"), "op": target.get("op")}
        if target.get("op") == "move":
            item.update({"src": target.get("src"), "dst": target.get("dst")})
        elif target.get("op") == "mkdir":
            item["created"] = target.get("created", [])
        undone.append(item)

    # C3：搬移前沒有讀過內容的檔案（同一個搬移鏈上的任何路徑被讀過都算讀過）
    reads = read_paths(ws, records)
    unparsed_moves = [
        {"src": c["origin"], "dst": c["cur"]}
        for c in _move_chains(moves)
        if c["cur"] != c["origin"] and reads.isdisjoint(c["paths"])
    ]

    # C4：失敗的工具呼叫
    failed = failed_calls(records)

    # C5：本次 run 沒有異動的檔案（排序後取前 UNTOUCHED_LIMIT 筆）
    _, files = walk_visible(ws.root)
    touched = {p for m in moves for p in (m["src"], m["dst"])}
    untouched_all = sorted(rel for rel in (ws.to_rel(f) for f in files) if rel not in touched)
    untouched = {
        "files": untouched_all[:UNTOUCHED_LIMIT],
        "total": len(untouched_all),
        "truncated": len(untouched_all) > UNTOUCHED_LIMIT,
    }

    report = {
        "index_rebuild": index_rebuild,
        "moves": moves,
        "mkdirs": mkdirs,
        "undone": undone,
        "unparsed_moves": unparsed_moves,
        "failed_calls": failed,
        "untouched": untouched,
    }
    return report, boundary


def report_json(report: dict[str, Any]) -> str:
    """送給模型的 JSON：緊湊格式、保留中文（owner 審查意見 (3)：不用縮排，省 token）。"""
    return json.dumps(report, ensure_ascii=False, separators=(",", ":"))


def phase_counts(store: Store, run_id: str, boundary: int, main_moves: int) -> dict[str, int]:
    """檢查結果段落的筆數：主階段搬移（檢查開始時尚未被還原的）、檢查階段搬移與還原（seq 大於 boundary 的紀錄）。"""
    log = store.read_log()
    mine = [e for e in log if e.get("run_id") == run_id and e["seq"] > boundary]
    return {
        "main_moves": main_moves,
        "check_moves": sum(1 for e in mine if e.get("op") == "move"),
        "check_undone": sum(1 for e in mine if e.get("op") == "undo"),
    }
