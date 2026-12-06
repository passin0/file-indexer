"""規劃階段的計畫取出與格式檢查。計畫是 LLM 的輸出，只檢查格式、不修正，也不依計畫執行任何操作。"""

from __future__ import annotations

import json
from typing import Any

READ_ONLY_TOOLS = ("scan_files", "parse_content", "search_index")  # 規劃階段只綁定這 3 個

PLAN_OK = "ok"
PLAN_INVALID = "invalid"
PLAN_MAX_STEPS = "max_steps"
PLAN_ERROR = "error"


def _is_str_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def check_plan(obj: Any) -> str | None:
    """格式正確回 None，否則回原因。不檢查路徑是否存在或合法。"""
    if not isinstance(obj, dict):
        return "計畫不是 JSON 物件"
    if not _is_str_list(obj.get("folders")):
        return "folders 必須是字串陣列"
    moves = obj.get("moves")
    if not isinstance(moves, dict) or not all(isinstance(k, str) and _is_str_list(v) for k, v in moves.items()):
        return "moves 必須是「資料夾 → 檔案字串陣列」的物件"
    if not _is_str_list(obj.get("skip")):
        return "skip 必須是字串陣列"
    reasons = obj.get("reasons", {})
    if not isinstance(reasons, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in reasons.items()):
        return "reasons 必須是「檔案 → 字串」的物件"
    return None


def extract_plan(text: str | None) -> tuple[dict | None, str]:
    """從每一個 { 依序以 raw_decode 嘗試，取第一個格式正確的物件。回傳（計畫，原因）。"""
    if not text:
        return None, "規劃階段沒有文字回覆"
    decoder = json.JSONDecoder()
    first_reason = "找不到 JSON 物件"
    pos = text.find("{")
    while pos != -1:
        try:
            obj, _ = decoder.raw_decode(text, pos)
        except ValueError:
            pass
        else:
            reason = check_plan(obj)
            if reason is None:
                plan = {"folders": obj["folders"], "moves": obj["moves"], "skip": obj["skip"]}
                if obj.get("reasons"):
                    plan["reasons"] = obj["reasons"]
                return plan, ""
            if first_reason == "找不到 JSON 物件":
                first_reason = reason
        pos = text.find("{", pos + 1)
    return None, first_reason


def plan_counts(plan: dict) -> dict[str, int]:
    """plan 事件的筆數欄位。"""
    return {"folders": len(plan["folders"]), "moves": sum(len(v) for v in plan["moves"].values()), "skip": len(plan["skip"])}


def plan_json(plan: dict) -> str:
    """送給執行階段的計畫文字（重新序列化）。"""
    return json.dumps(plan, ensure_ascii=False)
