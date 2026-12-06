"""子指令解析與輸出。scan / search / undo / index / log 直接呼叫 core，只有 run 會呼叫 LLM。"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

from file_indexer.config import Config, load_config

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    """建立 argparse 解析器，包含所有子指令。"""
    parser = argparse.ArgumentParser(
        prog="file-indexer",
        description="File Indexer：用一句自然語言整理工作區，所有搬移都可還原。",
    )
    parser.add_argument("--workspace", metavar="PATH", help="工作區根目錄，覆寫 FILE_INDEXER_WORKSPACE")
    sub = parser.add_subparsers(dest="command", metavar="<子指令>")
    sub.required = True

    sub.add_parser("check", help="檢查工作區可讀寫、Ollama 可連線、模型存在")

    p_run = sub.add_parser("run", help="依自然語言指令執行一次整理（會呼叫 LLM）")
    p_run.add_argument("goal", help="整理目標，例如「把課程講義和論文分開整理」")
    p_run.add_argument("--max-steps", type=int, metavar="N", help="工具呼叫輪數上限，覆寫 AGENT_MAX_STEPS")

    p_scan = sub.add_parser("scan", help="列出工作區的檔案與資料夾")
    p_scan.add_argument("subdir", nargs="?", default="", metavar="SUBDIR", help="只列出這個子資料夾")

    p_search = sub.add_parser("search", help="查詢索引")
    p_search.add_argument("--keyword", default="", metavar="K", help="比對檔名（不含資料夾）")
    p_search.add_argument("--category", default="", metavar="C", help="比對所在資料夾路徑")

    p_undo = sub.add_parser("undo", help="還原指定的 run；不帶參數時還原最近一個")
    p_undo.add_argument("--run", dest="run_id", metavar="RUN_ID", help="要還原的 run_id")

    p_index = sub.add_parser("index", help="索引維護")
    index_sub = p_index.add_subparsers(dest="index_command", metavar="<動作>")
    index_sub.required = True
    index_sub.add_parser("rebuild", help="依實際檔案重建 index.json")

    p_log = sub.add_parser("log", help="列出最近的 action log")
    p_log.add_argument("--limit", type=int, default=20, metavar="N", help="顯示筆數，預設 20")

    return parser


def _print_error(code: str, message: str) -> None:
    """以統一格式印出錯誤代碼與訊息。"""
    print(f"錯誤 [{code}]：{message}", file=sys.stderr)


# ---------------------------------------------------------------- check


def _check_workspace(root: Path) -> tuple[bool, str]:
    """確認工作區存在、可讀、可寫。"""
    if not root.exists():
        return False, f"工作區不存在：{root}（確認 volume 掛載或 --workspace）"
    if not root.is_dir():
        return False, f"工作區不是資料夾：{root}"
    try:
        list(root.iterdir())
    except OSError as exc:
        return False, f"無法讀取工作區：{exc}"
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".fi_check_"):
            pass
    except OSError as exc:
        return False, f"無法寫入工作區：{exc}"
    return True, f"可讀寫：{root}"


def fetch_ollama_models(base_url: str, timeout: float = 5.0) -> list[str]:
    """呼叫 Ollama 的 /api/tags，回傳已下載的模型名稱；連不上時拋 OSError。"""
    url = base_url.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - 固定的 http 位址
        payload = json.loads(resp.read().decode("utf-8"))
    return [m.get("name", "") for m in payload.get("models", [])]


def _model_present(model: str, names: list[str]) -> bool:
    """判斷模型是否在清單中；未寫 tag 時視為 :latest。"""
    want = model if ":" in model else f"{model}:latest"
    return want in names


def cmd_check(cfg: Config) -> int:
    """逐項檢查執行環境並印出結果。"""
    all_ok = True

    ok, msg = _check_workspace(Path(cfg.workspace))
    print(f"[{'OK' if ok else 'NG'}] 工作區　{msg}")
    all_ok &= ok

    names: list[str] | None = None
    try:
        names = fetch_ollama_models(cfg.ollama_base_url)
        print(f"[OK] Ollama　可連線：{cfg.ollama_base_url}")
    except (OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        print(f"[NG] Ollama　連不上 {cfg.ollama_base_url}：{reason}")
        print("　　　　　　確認 Ollama 正在執行（systemctl status ollama），且容器以 --network=host 啟動")
        all_ok = False

    if names is None:
        print(f"[NG] 模型　　無法確認 {cfg.ollama_model}（Ollama 連不上）")
        all_ok = False
    elif _model_present(cfg.ollama_model, names):
        print(f"[OK] 模型　　{cfg.ollama_model} 存在")
    else:
        print(f"[NG] 模型　　找不到 {cfg.ollama_model}，請在 host 執行 ollama pull {cfg.ollama_model}")
        all_ok = False

    return EXIT_OK if all_ok else EXIT_FAIL


# ---------------------------------------------------------------- core 子指令


def open_core(cfg: Config):
    """建立 Workspace、Store、Ops；工作區不存在時回傳 None 並印出錯誤。"""
    from file_indexer.core.ops import Ops
    from file_indexer.core.store import Store
    from file_indexer.core.workspace import Workspace

    root = Path(cfg.workspace)
    if not root.is_dir():
        _print_error("NOT_FOUND", f"工作區不存在或不是資料夾：{root}（確認 volume 掛載或 --workspace）")
        return None
    ws = Workspace(root)
    store = Store(ws)
    ops = Ops(
        ws,
        store,
        parse_max_chars=cfg.parse_max_chars,
        scan_max_files=cfg.scan_max_files,
        undo_limit=cfg.undo_limit,
    )
    return ws, store, ops


def _report_failure(result) -> int:
    """印出失敗的 ToolResult，回傳結束代碼 1。"""
    _print_error(result.error["code"], result.error["message"])
    return EXIT_FAIL


def cmd_scan(cfg: Config, subdir: str) -> int:
    """列出工作區的檔案與資料夾。"""
    core = open_core(cfg)
    if core is None:
        return EXIT_FAIL
    result = core[2].scan_files(subdir)
    if not result.ok:
        return _report_failure(result)
    data = result.data
    print(f"資料夾（{len(data['folders'])}）：")
    for folder in data["folders"]:
        print(f"  {folder}/")
    print(f"檔案（{data['total_files']}）：")
    for f in data["files"]:
        mark = "" if f["supported"] else "　（不解析內容）"
        print(f"  {f['path']}　{f['size_bytes']} bytes{mark}")
    if data["truncated"]:
        print(f"（結果已截斷，最多顯示 {cfg.scan_max_files} 筆）")
    return EXIT_OK


def cmd_search(cfg: Config, keyword: str, category: str) -> int:
    """查詢索引並印出結果。"""
    core = open_core(cfg)
    if core is None:
        return EXIT_FAIL
    result = core[2].search_index(keyword=keyword, category=category)
    if not result.ok:
        return _report_failure(result)
    data = result.data
    print(f"找到 {data['total']} 筆：")
    for m in data["matches"]:
        print(f"  {m['path']}　［分類：{m['category'] or '（根目錄）'}］")
    if data["truncated"]:
        print("（結果已截斷，最多顯示 50 筆）")
    return EXIT_OK


def cmd_undo(cfg: Config, run_id: str | None) -> int:
    """還原指定的 run（或最近一個），印出已還原、失敗、尚未處理的 seq。"""
    core = open_core(cfg)
    if core is None:
        return EXIT_FAIL
    result = core[2].undo_run(run_id, actor="human")
    data = result.data
    if data is None:
        return _report_failure(result)
    print(f"run：{data['run_id']}")
    print(f"已還原的 seq：{data['undone'] or '無'}")
    if data["failed"]:
        f = data["failed"]
        print(f"失敗的 seq：{f['seq']}［{f['code']}］{f['message']}")
        print(f"尚未處理的 seq：{data['remaining'] or '無'}")
        return _report_failure(result)
    print("還原完成。")
    return EXIT_OK


def cmd_index_rebuild(cfg: Config) -> int:
    """依實際檔案重建 index.json。"""
    from file_indexer.core.result import OpError

    core = open_core(cfg)
    if core is None:
        return EXIT_FAIL
    try:
        r = core[1].rebuild_index()
    except OpError as exc:
        _print_error(exc.code, exc.message)
        return EXIT_FAIL
    if r["recovered"]:
        print("舊的 index.json 已損壞，已視為空 index 重建。")
    print(f"index 重建完成：新增 {r['added']} 筆、移除 {r['removed']} 筆，共 {r['total']} 筆。")
    return EXIT_OK


def _describe_log(entry: dict) -> str:
    """把一筆 action log 轉成一行可讀文字。"""
    op = entry.get("op")
    if op == "mkdir":
        return "建立資料夾 " + "、".join(entry.get("created", []))
    if op == "move":
        return f"搬移 {entry.get('src')} → {entry.get('dst')}"
    if op == "undo":
        return f"還原 seq {entry.get('target_seq')}"
    return json.dumps(entry, ensure_ascii=False)


def cmd_log(cfg: Config, limit: int) -> int:
    """列出最近的 action log。"""
    from file_indexer.core.result import OpError

    if limit <= 0:
        _print_error("INVALID_ARGUMENT", "--limit 必須大於 0")
        return EXIT_USAGE
    core = open_core(cfg)
    if core is None:
        return EXIT_FAIL
    store = core[1]
    try:
        log = store.read_log()
    except OpError as exc:
        _print_error(exc.code, exc.message)
        return EXIT_FAIL
    if not log:
        print("action log 是空的。")
        return EXIT_OK
    undone = store.undone_seqs(log)
    for e in log[-limit:]:
        mark = "　（已還原）" if e["seq"] in undone else ""
        print(f"#{e['seq']:<4} {e.get('ts')}  run={e.get('run_id')}  {e.get('actor'):<5}  {_describe_log(e)}{mark}")
    return EXIT_OK


def format_final_check(outcome) -> list[str]:
    """任務結束前檢查的輸出：全部由程式計算，不經 LLM。"""
    if outcome.check_note:
        return ["── 任務結束前檢查 ──", outcome.check_note]
    summary = outcome.check_summary
    if not summary:
        return []
    rb = summary["index_rebuild"]
    if rb["added"] == 0 and rb["removed"] == 0 and not rb["recovered"]:
        index_line = "index 與檔案系統：一致"
    else:
        index_line = f"index 與檔案系統：發現不一致，新增 {rb['added']} 筆、移除 {rb['removed']} 筆，已重建"
    lines = ["── 任務結束前檢查 ──", index_line]
    if "check_moves" in summary:
        lines.append(
            f"主階段搬移 {summary['main_moves']} 筆，檢查階段搬移 {summary['check_moves']} 筆，"
            f"檢查階段還原 {summary['check_undone']} 筆"
        )
    return lines


def cmd_run(cfg: Config, goal: str) -> int:
    """執行一次 agent 整理，由 runner（不是 LLM）印出結果摘要。"""
    if open_core(cfg) is None:
        return EXIT_FAIL
    if not goal.strip():
        _print_error("INVALID_ARGUMENT", "請提供整理目標，例如「把課程講義和論文分開整理」")
        return EXIT_USAGE
    try:
        from file_indexer.agent.runner import STATUS_COMPLETED, run_agent
    except ImportError as exc:
        _print_error("IO_ERROR", f"無法載入 agent 套件：{exc}")
        return EXIT_FAIL

    print(f"開始整理：{goal}（模型 {cfg.ollama_model}，步數上限 {cfg.max_steps}）", flush=True)
    outcome = run_agent(cfg, goal)

    print()
    if outcome.final_answer:
        print("── Agent 回覆 ──")
        print(outcome.final_answer.strip())
        print()
    check_lines = format_final_check(outcome)
    if check_lines:
        print("\n".join(check_lines))
        print()
    if outcome.error:
        print(f"── 狀態：{outcome.status} ──", file=sys.stderr)
        print(outcome.error, file=sys.stderr)
    print(f"run_id：{outcome.run_id}")
    print(f"狀態：{outcome.status}")
    print(f"本次 run 的搬移筆數：{outcome.moves}")
    if outcome.trace_path is None:
        print("trace 檔：（未建立）")
    else:
        print(f"trace 檔：{Path(cfg.workspace).name or cfg.workspace}/.file_indexer/runs/{outcome.trace_path.name}")
    print(f"還原指令：undo --run {outcome.run_id}")
    return EXIT_OK if outcome.status == STATUS_COMPLETED else EXIT_FAIL


# ---------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    """CLI 進入點，回傳結束代碼。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "max_steps", None) is not None and args.max_steps <= 0:
        _print_error("INVALID_ARGUMENT", "--max-steps 必須大於 0")
        return EXIT_USAGE
    try:
        cfg = load_config(workspace=args.workspace, max_steps=getattr(args, "max_steps", None))
    except ValueError as exc:
        _print_error("INVALID_ARGUMENT", str(exc))
        return EXIT_USAGE

    if args.command == "check":
        return cmd_check(cfg)
    if args.command == "run":
        return cmd_run(cfg, args.goal)
    if args.command == "scan":
        return cmd_scan(cfg, args.subdir)
    if args.command == "search":
        return cmd_search(cfg, args.keyword, args.category)
    if args.command == "undo":
        return cmd_undo(cfg, args.run_id)
    if args.command == "index":
        return cmd_index_rebuild(cfg)
    if args.command == "log":
        return cmd_log(cfg, args.limit)

    _print_error("NOT_IMPLEMENTED", f"子指令 {args.command} 尚未實作")
    return EXIT_FAIL
