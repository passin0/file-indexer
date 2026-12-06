"""planning 的測試。以假模型驅動，不需要 Ollama。預設步數上限的檢查在 eval/tests/test_planning_steps.py。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from pydantic import Field

from file_indexer.agent import planning as pl
from file_indexer.agent.prompts import PLAN_TEMPLATE, PLANNING_PROMPT, SYSTEM_PROMPT, build_plan_message
from file_indexer.agent.runner import STATUS_COMPLETED, STATUS_ERROR, run_agent
from file_indexer.config import Config, load_config
from tests.conftest import make
from tests.test_final_check import RecModel

GOAL = "把論文放進 Papers"
PLAN = {"folders": ["Papers"], "moves": {"Papers": ["a.txt"]}, "skip": ["b.txt"]}


class BindModel(RecModel):
    """另外記錄每次 bind_tools 的工具名稱（每次 LLM 呼叫綁定一次）。"""

    bindings: list = Field(default_factory=list)

    def bind_tools(self, tools: Any, **kwargs: Any) -> "BindModel":
        self.bindings.append([t.name for t in tools])
        return self


def call(name: str, args: dict, cid: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": cid, "type": "tool_call"}])


def text(content: str) -> AIMessage:
    return AIMessage(content=content)


def run(root: Path, *msgs: AIMessage, **kw: Any):
    m = BindModel(messages=iter(list(msgs)), fail_at=kw.pop("fail_at", None))
    cfg = Config(workspace=str(root), planning=kw.pop("planning", True), **kw)
    out = run_agent(cfg, GOAL, model=m)
    evs = [json.loads(line) for line in out.trace_path.read_text(encoding="utf-8").splitlines() if line]
    return out, evs, m


def first_human(m: BindModel, call_index: int) -> list[str]:
    """第 call_index 次 LLM 呼叫收到的 human 訊息內容。"""
    return [x["content"] for x in m.calls[call_index] if x["type"] == "human"]


def plan_event(evs: list[dict]) -> dict:
    return next(e for e in evs if e["event"] == "plan")


@pytest.fixture
def ws(root: Path) -> Path:
    make(root, "a.txt", "Abstract: we study agents")
    make(root, "b.txt", "Lecture week 3")
    return root


def test_p01_plan_phase_has_only_read_only_tools(ws):
    out, evs, m = run(ws, call("move_file", {"src": "a.txt", "dst_dir": "Papers"}, "c1"), text(json.dumps(PLAN)), text("完成"))
    assert m.bindings[0] == m.bindings[1] == list(pl.READ_ONLY_TOOLS)  # 規劃階段的 2 次 LLM 呼叫
    assert len(m.bindings[2]) == 6  # 執行階段
    bad = [e for e in evs if e["event"] == "tool_call" and e["name"] == "move_file"]
    assert len(bad) == 1 and bad[0]["ok"] is False and bad[0]["arg_error"] is True and bad[0]["phase"] == "plan"
    assert (ws / "a.txt").exists() and not (ws / "Papers").exists()


def test_p02_ok_plan_sent_without_plan_dialogue(ws):
    out, evs, m = run(
        ws,
        call("parse_content", {"path": "a.txt"}, "c1"),
        text("說明文字\n" + json.dumps(PLAN, ensure_ascii=False)),
        call("create_folder", {"path": "Papers"}, "c2"),
        call("move_file", {"src": "a.txt", "dst_dir": "Papers"}, "c3"),
        text("完成"),
    )
    assert plan_event(evs)["plan_status"] == pl.PLAN_OK
    assert plan_event(evs)["plan"] == PLAN
    exec_msgs = m.calls[2]
    assert [x["type"] for x in exec_msgs] == ["system", "human"]
    assert exec_msgs[0]["content"] == SYSTEM_PROMPT
    assert exec_msgs[1]["content"] == build_plan_message(GOAL, pl.plan_json(PLAN))
    assert "Abstract" not in exec_msgs[1]["content"]  # 規劃階段讀到的內文不帶入
    assert out.status == STATUS_COMPLETED and (ws / "Papers/a.txt").exists()


@pytest.mark.parametrize(
    "raw",
    [
        "計畫如下：" + json.dumps(PLAN) + "\n以上。",
        "先說明 {這不是 JSON} 再給 " + json.dumps(PLAN),
        '{"note": "x"} ' + json.dumps(PLAN),
    ],
)
def test_p03_extract_first_valid_object(raw):
    plan, reason = pl.extract_plan(raw)
    assert plan == PLAN and reason == ""


def test_p03_braces_inside_strings():
    want = {"folders": ["A{1}"], "moves": {"A{1}": ["x}.txt"]}, "skip": [], "reasons": {"x}.txt": "含 { 字元"}}
    plan, _ = pl.extract_plan("plan: " + json.dumps(want, ensure_ascii=False))
    assert plan == want


@pytest.mark.parametrize(
    "raw",
    [
        "沒有 JSON",
        json.dumps({"folders": [], "moves": {}}),  # 缺 skip
        json.dumps({"folders": "Papers", "moves": {}, "skip": []}),
        json.dumps({"folders": [], "moves": [{"src": "a", "dst_dir": "b"}], "skip": []}),
        json.dumps(PLAN)[:-5],  # 截斷
        "",
    ],
)
def test_p04_invalid_falls_back_to_goal(ws, raw):
    out, evs, m = run(ws, text(raw), text("完成"))
    ev = plan_event(evs)
    assert ev["plan_status"] == pl.PLAN_INVALID and ev["reason"]
    assert "raw" in ev and "plan" not in ev
    assert first_human(m, 1) == [GOAL]
    assert out.status == STATUS_COMPLETED


def test_p05_plan_max_steps(ws):
    scans = [call("scan_files", {}, f"s{i}") for i in range(3)]
    out, evs, m = run(ws, *scans, text("完成"), planning_max_steps=2)
    assert plan_event(evs)["plan_status"] == pl.PLAN_MAX_STEPS
    assert first_human(m, len(m.calls) - 1) == [GOAL]
    assert out.status == STATUS_COMPLETED
    assert evs[-1]["plan_status"] == pl.PLAN_MAX_STEPS


def test_p06_plan_phase_exception(ws):
    out, evs, m = run(ws, text("x"), fail_at=0)
    assert out.status == STATUS_ERROR and out.moves == 0
    assert evs[-1]["event"] == "run_end" and evs[-1]["plan_status"] == pl.PLAN_ERROR
    assert not any(e["event"] == "plan" for e in evs)
    assert len(m.bindings) == 1  # 沒有進入執行階段


def test_p07_plan_does_not_bypass_sandbox(ws):
    bad = {"folders": [], "moves": {"..": ["../a.txt"]}, "skip": []}
    out, evs, m = run(ws, text(json.dumps(bad)), call("move_file", {"src": "../a.txt", "dst_dir": ".."}, "c1"), text("完成"))
    assert plan_event(evs)["plan_status"] == pl.PLAN_OK  # 程式不檢查路徑
    t = [e for e in evs if e["event"] == "tool_call"]
    assert t[-1]["error_code"] == "PATH_OUTSIDE_WORKSPACE"
    assert (ws / "a.txt").exists()


def test_p08_off_unchanged(ws):
    out, evs, m = run(ws, call("scan_files", {}, "c1"), text("完成"), planning=False)
    assert m.bindings and all(len(b) == 6 for b in m.bindings)
    assert first_human(m, 0) == [GOAL]
    assert not any(e["event"] == "plan" for e in evs)
    assert all("phase" not in e for e in evs)
    assert not {"plan_status", "plan_llm_calls", "plan_tool_calls"} & evs[-1].keys()


def test_p09_settings(monkeypatch):
    monkeypatch.setenv("AGENT_PLANNING", "yes")
    with pytest.raises(ValueError, match="AGENT_PLANNING"):
        load_config()
    monkeypatch.setenv("AGENT_PLANNING", " ON ")
    assert load_config().planning is True
    monkeypatch.delenv("AGENT_PLANNING")
    assert load_config().planning is False
    assert load_config().planning_max_steps == 25
    monkeypatch.setenv("PLANNING_MAX_STEPS", "0")
    with pytest.raises(ValueError, match="PLANNING_MAX_STEPS"):
        load_config()
    monkeypatch.setenv("PLANNING_MAX_STEPS", "7")
    assert load_config().planning_max_steps == 7


def test_p10_trace_phase_and_counts(ws):
    out, evs, m = run(
        ws,
        call("scan_files", {}, "c1"),
        call("parse_content", {"path": "a.txt"}, "c2"),
        text(json.dumps(PLAN)),
        call("create_folder", {"path": "Papers"}, "c3"),
        text("完成"),
    )
    plan_idx = next(i for i, e in enumerate(evs) if e["event"] == "plan")
    before = [e for e in evs[:plan_idx] if e["event"] in ("llm_call", "tool_call")]
    after = [e for e in evs[plan_idx:] if e["event"] in ("llm_call", "tool_call")]
    assert before and all(e["phase"] == "plan" for e in before)
    assert after and all("phase" not in e for e in after)
    ev = plan_event(evs)
    assert (ev["folders"], ev["moves"], ev["skip"]) == (1, 1, 1)
    end = evs[-1]
    assert (end["plan_llm_calls"], end["plan_tool_calls"]) == (3, 2)
    assert (end["llm_calls"], end["tool_calls"]) == (5, 3)


def test_p10_full_plan_not_truncated(ws):
    big = {"folders": ["Lectures"], "moves": {"Lectures": [f"week{i:02d}_很長的講義檔名_{i}.pdf" for i in range(40)]}, "skip": []}
    out, evs, m = run(ws, text(json.dumps(big, ensure_ascii=False)), text("完成"))
    assert plan_event(evs)["plan"] == big


def test_p11_with_final_check_order_and_c3(ws):
    out, evs, m = run(
        ws,
        call("parse_content", {"path": "a.txt"}, "c1"),
        text(json.dumps(PLAN)),
        call("create_folder", {"path": "Papers"}, "c2"),
        call("move_file", {"src": "a.txt", "dst_dir": "Papers"}, "c3"),
        text("完成"),
        text("檢查完成"),
        final_check=True,
    )
    order = [e["event"] for e in evs if e["event"] in ("plan", "final_check", "run_end")]
    assert order == ["plan", "final_check", "run_end"]
    report = next(e for e in evs if e["event"] == "final_check")
    assert report["moves"] == [{"src": "a.txt", "dst": "Papers/a.txt"}]
    assert report["unparsed_moves"] == []  # 規劃階段的讀取算讀過（S-3）
    assert evs[-1]["final_check"] == "done"


def test_p12_template_with_braces():
    goal = "整理 {plan} 與 {goal}"
    pj = json.dumps({"folders": ["{goal}"], "moves": {}, "skip": []})
    msg = build_plan_message(goal, pj)
    assert f"User's instruction: {goal}\n" in msg and f"Plan (JSON): {pj}\n" in msg
    assert msg.count("[Plan]") == 1


def test_p13_prompt_hashes():
    # 評估用的 prompt 版本；改動 prompt 會讓評估結果無法比較，所以固定雜湊值
    assert hashlib.sha256(PLANNING_PROMPT.encode()).hexdigest() == "299b4ce1c3571e59f552a3527643245c6135cc61cfc99c646b9d66431f3f0757"
    assert hashlib.sha256(PLAN_TEMPLATE.encode()).hexdigest() == "b827fe041d0211960af651aba7435810c8d79f72b7f44f9a7c69230f471bd6dd"
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == "be44b03e8ce9be9cc834ee23c80451a6090ce2ab81621abcabd87389bff8a409"


# ---------------------------------------------------------------- PLANNING_CONTEXT


def test_p15_continue_carries_plan_dialogue(ws):
    out, evs, m = run(
        ws,
        call("parse_content", {"path": "a.txt"}, "c1"),
        text(json.dumps(PLAN)),
        call("create_folder", {"path": "Papers"}, "c2"),
        text("完成"),
        planning_context="continue",
    )
    exec_msgs = m.calls[2]
    assert [x["type"] for x in exec_msgs] == ["system", "human", "ai", "tool", "ai", "human"]
    assert exec_msgs[0]["content"] == SYSTEM_PROMPT  # 規劃 prompt 不帶入
    assert exec_msgs[1]["content"] == GOAL
    assert "Abstract" in exec_msgs[3]["content"]  # 規劃階段的 tool result 帶入
    assert exec_msgs[-1]["content"] == build_plan_message(GOAL, pl.plan_json(PLAN))
    assert plan_event(evs)["context"] == "continue"
    assert out.status == STATUS_COMPLETED


def test_p16_continue_invalid_falls_back_to_goal(ws):
    out, evs, m = run(ws, call("scan_files", {}, "c1"), text("沒有 JSON"), text("完成"), planning_context="continue")
    assert plan_event(evs)["plan_status"] == pl.PLAN_INVALID
    assert [x["type"] for x in m.calls[2]] == ["system", "human"]
    assert first_human(m, 2) == [GOAL]


def test_p17_planning_context_setting(monkeypatch):
    assert load_config().planning_context == "plan_only"
    monkeypatch.setenv("PLANNING_CONTEXT", " Continue ")
    assert load_config().planning_context == "continue"
    monkeypatch.setenv("PLANNING_CONTEXT", "full")
    with pytest.raises(ValueError, match="PLANNING_CONTEXT"):
        load_config()


def test_p18_plan_only_event_context(ws):
    out, evs, m = run(ws, text(json.dumps(PLAN)), text("完成"))
    assert plan_event(evs)["context"] == "plan_only"
    assert [x["type"] for x in m.calls[1]] == ["system", "human"]


# ---------------------------------------------------------------- PLANNING_REASONING

from file_indexer.agent import runner as runner_mod  # noqa: E402
from file_indexer.config import LLM_NUM_PREDICT, PLANNING_NUM_PREDICT  # noqa: E402


def _patch_build(monkeypatch, plan_msgs, exec_msgs):
    """以替身取代 build_llm：reasoning=True 時回規劃用替身，其他回執行用替身；記錄每次呼叫的參數。"""
    seen: list[dict] = []
    plan_m = BindModel(messages=iter(plan_msgs))
    exec_m = BindModel(messages=iter(exec_msgs))

    def fake_build(cfg, reasoning=False, num_predict=LLM_NUM_PREDICT):
        seen.append({"reasoning": reasoning, "num_predict": num_predict})
        return plan_m if reasoning else exec_m

    monkeypatch.setattr(runner_mod, "build_llm", fake_build)
    return seen, plan_m, exec_m


def _events(out) -> list[dict]:
    return [json.loads(line) for line in out.trace_path.read_text(encoding="utf-8").splitlines() if line]


def test_t01_t04_planning_llm_has_reasoning(ws, monkeypatch):
    thought = "doc 是論文，b 是講義……" * 200
    seen, plan_m, exec_m = _patch_build(
        monkeypatch,
        [AIMessage(content=json.dumps(PLAN), additional_kwargs={"reasoning_content": thought})],
        [text("完成")],
    )
    out = run_agent(Config(workspace=str(ws), planning=True, planning_reasoning=True), GOAL)
    assert seen == [{"reasoning": False, "num_predict": LLM_NUM_PREDICT}, {"reasoning": True, "num_predict": PLANNING_NUM_PREDICT}]
    assert plan_m.bindings == [list(pl.READ_ONLY_TOOLS)] and len(exec_m.bindings[0]) == 6
    evs = _events(out)
    # 思考內容寫進 trace（截斷），計畫只從 content 取出
    llm = [e for e in evs if e["event"] == "llm_call" and e.get("phase") == "plan"][0]
    assert llm["reasoning_chars"] == len(thought) and "已截斷" in llm["reasoning"]
    ev = plan_event(evs)
    assert ev["plan_status"] == pl.PLAN_OK and ev["plan"] == PLAN and ev["reasoning"] == "on"
    # 執行階段收不到思考內容
    exec_texts = [x["content"] for x in exec_m.calls[0]]
    assert all("論文，b 是講義" not in str(t) for t in exec_texts)
    assert exec_m.calls[0][-1]["content"] == build_plan_message(GOAL, pl.plan_json(PLAN))


def test_t02_reasoning_off_single_llm(ws, monkeypatch):
    seen, plan_m, exec_m = _patch_build(monkeypatch, [], [text(json.dumps(PLAN)), text("完成")])
    out = run_agent(Config(workspace=str(ws), planning=True), GOAL)
    assert seen == [{"reasoning": False, "num_predict": LLM_NUM_PREDICT}]
    evs = _events(out)
    assert plan_event(evs)["reasoning"] == "off"
    assert all("reasoning_chars" not in e for e in evs)


def test_t05_setting(monkeypatch):
    assert load_config().planning_reasoning is False
    monkeypatch.setenv("PLANNING_REASONING", "ON")
    assert load_config().planning_reasoning is True
    monkeypatch.setenv("PLANNING_REASONING", "think")
    with pytest.raises(ValueError, match="PLANNING_REASONING"):
        load_config()


def test_t06_no_effect_without_planning(ws, monkeypatch):
    seen, plan_m, exec_m = _patch_build(monkeypatch, [], [text("完成")])
    out = run_agent(Config(workspace=str(ws), planning=False, planning_reasoning=True), GOAL)
    assert seen == [{"reasoning": False, "num_predict": LLM_NUM_PREDICT}]
    assert not any(e["event"] == "plan" for e in _events(out))
