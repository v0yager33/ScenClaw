"""多策略编排的离线测试：禁止网络请求，不读取本地密钥。"""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from nanobot.agent.tools._afsim_orchestrator import (
    MODES,
    STRATEGIES,
    AfsimOrchestrator,
    OrchestrationOptions,
)
from nanobot.agent.tools.afsim_agent_loop import AFSIMAgentLoopTool
from nanobot.agent.tools.memory_store import MemoryStore
from nanobot.trajectory import core

CONTEXT = {"coa_data": {"entities": [{"unit_id": "B1"}], "matrix": []},
           "coords": {"home": [27.5, 122.5]}, "matches": {"matched": True},
           "scenario_name": "offline", "end_time": 3600}


def actions(*names, **inputs):
    return {"thought": "依据真实工具反馈决策", "actions": [
        {"action": name, "input": inputs if name == names[-1] else {}} for name in names]}


def candidate(*rules):
    return {"actions": [{"action": "fix", "input": {"rule_id": r}} for r in rules]}


def checklist():
    return {"checks": [{"id": "scope", "criterion": "实体和任务符合来源"}]}


def review(status="pass", fixes=()):
    return {"checks": [{"id": "scope", "status": status, "evidence": "对照来源和验证结果"}],
            "actions": candidate(*fixes)["actions"], "runtime_verified": True, "score": 999}


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = []
        self.last_finish_reason = "stop"

    def chat(self, messages, **kwargs):
        request = json.loads(messages[1]["content"])
        self.messages.append(copy.deepcopy(messages))
        self.requests.append({**request, "kwargs": kwargs})
        if not self.replies:
            raise AssertionError(f"未预期的模型调用：{request['phase']}")
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)


class FakeTools:
    def __init__(self, code="BAD_A\nBAD_B"):
        self.code = code
        self.generated = []
        self.validated = []
        self.fixed = []

    def generate(self, *args):
        self.generated.append(copy.deepcopy(args))
        return {"scenario_code": self.code}

    def validate(self, code):
        self.validated.append(code)
        issues = [{"rule": r, "description": f"问题{r}", "severity": "error", "line": 1}
                  for r in ("A", "B") if f"BAD_{r}" in code]
        return {"score": 100 - 10 * len(issues), "summary": {"errors": len(issues)}, "issues": issues}

    def fix(self, code, issue):
        self.fixed.append((code, issue["rule"]))
        return code.replace(f"BAD_{issue['rule']}", f"GOOD_{issue['rule']}"), None

    def registry(self):
        return {"generate": self.generate, "validate": self.validate, "fix": self.fix,
                "analyze": lambda issues: {"root_causes": [(0, 1.0)] if issues else []}}


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("离线测试禁止真实网络")
    monkeypatch.setattr(httpx.Client, "send", forbidden)
    monkeypatch.setattr(httpx.AsyncClient, "send", forbidden)
    monkeypatch.setattr(core, "_RECORDER", core.Recorder("ScenClaw", tmp_path / "traces", False))


def engine(mode, replies, *, tools=None, **kwargs):
    tools = tools or FakeTools()
    llm = FakeLLM(replies)
    options = OrchestrationOptions.from_kwargs({"mode": mode, **kwargs})
    orchestrator = AfsimOrchestrator(llm, tools.registry(), MemoryStore(), options)
    return orchestrator, llm, tools


def test_react_actions_use_actual_results_and_preserve_fields():
    run, llm, tools = engine("react", [actions("generate", "validate"),
        actions("analyze"), actions("fix", rule_id="A"), actions("fix", rule_id="B")])
    result = run.run("编译来源COA", CONTEXT)
    assert result["success"] and result["llm_calls"] == 4
    assert result["selected_strategy"] == "react"
    assert len(result["strategy_history"]) == 1
    assert result["validated_artifact_hash"] == result["artifact_hash"]
    assert tools.generated == [(CONTEXT["coa_data"], CONTEXT["coords"], CONTEXT["matches"], "offline", 3600)]
    assert "Root causes" in llm.requests[2]["state"]["recent_observations"][-1]["observation"]
    assert result["trajectory"][0]["thought"]
    assert result["memory_stats"]["total_runs"] == 1
    assert not result["runtime_verified"]


def test_self_ask_topological_answers_then_synthesis():
    questions = {"questions": [
        {"id": "q2", "question": "如何修正？", "depends_on": ["q1"]},
        {"id": "q1", "question": "当前问题？", "depends_on": []}]}
    run, llm, _ = engine("self-ask", [questions, {"answer": "两条真实错误"},
        {"answer": "依次修复A和B"}, {"actions": candidate("A", "B")["actions"]}])
    result = run.run("处理依赖", CONTEXT)
    assert result["success"]
    assert [r["phase"] for r in llm.requests] == ["self-ask:decompose", "self-ask:answer",
                                                 "self-ask:answer", "self-ask:synthesize"]
    assert llm.requests[1]["question"]["id"] == "q1"
    assert llm.requests[1]["state"]["validated"]
    assert llm.requests[2]["dependency_answers"] == {"q1": "两条真实错误"}


@pytest.mark.parametrize("questions", [
    [{"id": "a", "question": "Q", "depends_on": ["a"]}],
    [{"id": "a", "question": "Q", "depends_on": ["missing"]}],
    [{"id": "a", "question": "Q"}, {"id": "a", "question": "Q"}],
])
def test_self_ask_rejects_invalid_dependencies(questions):
    reply = {"questions": questions}
    run, _, tools = engine("self-ask", [reply, reply])
    result = run.run("不能无限递归", CONTEXT)
    assert result["termination_reason"] == "format_error"
    assert not tools.generated and result["llm_calls"] == 2


def test_step_back_reabstracts_after_stagnation_without_reset():
    run, llm, tools = engine("step-back", [
        {"principles": ["保持来源范围"]}, actions("generate", "validate"),
        actions("analyze"), actions("analyze"), {"principles": ["优先修复真实错误"]},
        {"actions": candidate("A", "B")["actions"]},
    ])
    result = run.run("先抽象再行动", CONTEXT)
    assert result["success"] and len(tools.generated) == 1
    abstractions = [r for r in llm.requests if r["phase"] == "step-back:abstract"]
    assert len(abstractions) == 2 and abstractions[-1]["state"]["stagnant_cycles"] == 2
    assert llm.requests[-1]["principles"] == ["优先修复真实错误"]


def test_verify_revalidates_and_reviews_changed_code():
    run, llm, tools = engine("verify", [checklist(), review("fail", ("A", "B")), review()])
    result = run.run("独立审查", CONTEXT)
    assert result["success"] and result["llm_calls"] == 3
    assert "state" not in llm.requests[0]
    assert llm.requests[1]["state"]["code"] == "BAD_A\nBAD_B"
    assert llm.requests[2]["state"]["code"] == "GOOD_A\nGOOD_B"
    assert len(tools.validated) == 3
    assert result["verification_report"]["source"] == "model_review"
    assert result["verification_report"]["artifact_hash"] == result["artifact_hash"]
    assert result["final_score"] == 100 and not result["runtime_verified"]
    assert not result["verification_report"]["runtime_verified"]


def test_verify_model_cannot_override_real_errors():
    run, _, _ = engine("verify", [checklist(), review()], max_rounds=1)
    result = run.run("模型说通过不是工具通过", CONTEXT)
    assert not result["success"] and result["final_errors"] == 2


def test_verify_static_pass_does_not_skip_review_or_budget():
    run, llm, _ = engine("verify", [checklist()], tools=FakeTools("GOOD"), max_llm_calls=1)
    result = run.run("不能跳过审查", CONTEXT)
    assert result["final_score"] == 100 and not result["success"]
    assert result["termination_reason"] == "budget_exhausted"
    assert result["verification_report"]["status"] == "review_unconfirmed"
    assert len(llm.requests) == 1


def test_verify_modification_on_last_cycle_is_not_reviewed():
    run, _, _ = engine("verify", [checklist(), review("fail", ("A", "B"))], max_rounds=1)
    result = run.run("审查旧版本不能放行新版本", CONTEXT)
    assert result["final_score"] == 100 and not result["success"]
    assert result["termination_reason"] == "review_unconfirmed"
    assert not result["verification_report"]["current_review_valid"]


@pytest.mark.parametrize("reply", [{"checks": []}, review("invalid"),
    {"checks": [{"id": "scope", "status": "pass", "evidence": ""}]}])
def test_verify_rejects_incomplete_or_invalid_review(reply):
    run, _, _ = engine("verify", [checklist(), reply, reply], tools=FakeTools("GOOD"))
    result = run.run("检查项完整性", CONTEXT)
    assert result["termination_reason"] == "format_error" and not result["success"]


@pytest.mark.parametrize("bad_actions", [None, False, 0, "", {}, "fix", [{}, {}, {}, {}]])
def test_verify_requires_an_explicit_bounded_actions_list(bad_actions):
    invalid = review()
    invalid["actions"] = bad_actions
    run, _, _ = engine("verify", [checklist(), invalid, invalid], tools=FakeTools("GOOD"))
    result = run.run("不接受伪装为空列表的响应", CONTEXT)
    assert not result["success"] and result["termination_reason"] == "format_error"


def test_verify_requires_actions_field_even_when_no_fixes_are_needed():
    invalid = review()
    invalid.pop("actions")
    run, _, _ = engine("verify", [checklist(), invalid, invalid], tools=FakeTools("GOOD"))
    result = run.run("审查响应须遵循明确协议", CONTEXT)
    assert not result["success"] and result["termination_reason"] == "format_error"


def test_breadth_isolated_candidates_choose_best_and_commit_only_best_memory():
    run, llm, tools = engine("breadth", [{"candidates": [candidate("A"), candidate("B", "A")]}])
    result = run.run("探索不同修复顺序", CONTEXT)
    assert result["success"] and result["llm_calls"] == 1
    assert tools.fixed == [("BAD_A\nBAD_B", "A"), ("BAD_A\nBAD_B", "B"), ("BAD_A\nGOOD_B", "A")]
    assert result["scenario_code"] == "GOOD_A\nGOOD_B"
    assert len(result["candidate_history"]) == 2
    assert [c["accepted"] for c in result["candidate_history"]] == [False, True]
    assert [e.rule_id for e in run.memory._short_term] == ["B", "A"]
    assert run.memory.get_reflections()[0].total_rounds == 2
    assert run.memory.get_stats()["total_runs"] == 1 and len(llm.requests) == 1


def test_breadth_deduplicates_actions_and_no_change_outputs():
    tools = FakeTools()
    tools.fix = Mock(return_value=(tools.code, None))
    run, _, _ = engine("breadth", [{"candidates": [candidate("A"), candidate("A"), candidate("B")]}],
                       tools=tools, max_rounds=1)
    result = run.run("去重", CONTEXT)
    assert not result["success"] and result["scenario_code"] == tools.code
    assert tools.fix.call_count == 2
    assert all(c["duplicate"] for c in result["candidate_history"])
    assert not run.memory._short_term


def test_breadth_failure_in_one_candidate_does_not_destroy_others():
    run, _, _ = engine("breadth", [{"candidates": [candidate("missing"), candidate("A", "B")]}])
    result = run.run("分支失败隔离", CONTEXT)
    assert result["success"]
    assert result["candidate_history"][0]["accepted"] is False
    assert "error" in result["candidate_history"][0]


def test_breadth_rolls_back_worse_candidates():
    tools = FakeTools()
    tools.fix = Mock(return_value=("BAD_A\nBAD_B\nWORSE", None))
    original = tools.validate
    def validate(code):
        data = original(code)
        if "WORSE" in code:
            data["score"] = 0
        return data
    tools.validate = validate
    run, _, _ = engine("breadth", [{"candidates": [candidate("A")]}], tools=tools, max_rounds=1)
    result = run.run("保留基线", CONTEXT)
    assert result["scenario_code"] == tools.code and result["final_score"] == 80
    assert not run.memory._short_term


@pytest.mark.parametrize("bad", [actions("generate"), actions("reflect"),
    actions("fix", rule_id="A", coords={}), {"actions": []},
    {"actions": candidate("A", "B", "A", "B")["actions"]}])
def test_breadth_rejects_unbounded_or_side_effect_candidates(bad):
    reply = {"candidates": [bad]}
    run, _, tools = engine("breadth", [reply, reply])
    result = run.run("限定候选权限", CONTEXT)
    assert result["termination_reason"] == "format_error" and not tools.fixed


def test_breadth_does_not_repeat_deterministic_generation_when_already_good():
    run, llm, tools = engine("breadth", [], tools=FakeTools("GOOD"))
    result = run.run("基线已通过不重复生成", CONTEXT)
    assert result["success"] and result["llm_calls"] == 0 and len(tools.generated) == 1


def test_auto_selects_once_and_remains_fixed():
    run, llm, _ = engine("auto", [{"strategy": "react", "reason": "需要逐步反馈"},
        actions("generate", "validate"), {"actions": candidate("A", "B")["actions"]}])
    result = run.run("一次选型", CONTEXT)
    assert result["success"] and result["requested_mode"] == "auto"
    assert [r["phase"] for r in llm.requests].count("route") == 1
    assert result["selected_strategy"] == "react" and len(result["strategy_history"]) == 1


def test_hybrid_switches_without_resetting_code_or_budget():
    run, llm, tools = engine("hybrid", [
        {"strategy": "react", "reason": "生成基线"}, actions("generate", "validate"),
        {"strategy": "breadth", "reason": "尝试不同修复"},
        {"candidates": [candidate("A", "B")]},
    ], allowed_strategies=["react", "breadth"])
    result = run.run("自主混合", CONTEXT)
    assert result["success"] and result["llm_calls"] == 4 and len(tools.generated) == 1
    assert llm.requests[2]["state"]["validated"]
    assert llm.requests[2]["state"]["remaining_llm_calls"] == 18
    assert [r["switch"] for r in result["strategy_history"]] == [False, True]
    assert result["selected_strategy"] == "breadth"


def test_hybrid_keep_and_review_obligation_survive_switch():
    run, _, _ = engine("hybrid", [
        {"strategy": "verify", "reason": "先独立核对"}, checklist(), review("unknown"),
        {"strategy": "react", "reason": "尝试修复"}, {"actions": candidate("A", "B")["actions"]},
        {"strategy": "keep", "reason": "检查当前状态"}, actions("stop"),
    ])
    result = run.run("不能切换绕过审查", CONTEXT)
    assert not result["success"] and result["final_score"] == 100
    assert [r["switch"] for r in result["strategy_history"]] == [False, True, False]
    assert result["verification_report"]["status"] == "review_unconfirmed"


@pytest.mark.parametrize("choice", ["classic", "hybrid", "keep", "verify"])
def test_router_cannot_escape_allowed_strategies(choice):
    reply = {"strategy": choice, "reason": "越界选择"}
    run, _, tools = engine("auto", [reply, reply], allowed_strategies=["react"])
    result = run.run("限定策略", CONTEXT)
    assert result["termination_reason"] == "format_error" and not tools.generated


@pytest.mark.parametrize("mode,replies", [
    ("react", ["bad", "bad"]),
    ("auto", [{"strategy": "react", "reason": "选择"}]),
    ("self-ask", [{"questions": [{"id": "a", "question": "Q"}]}]),
    ("step-back", [{"principles": ["保持范围"]}]),
    ("verify", [checklist()]),
    ("breadth", ["bad"]),
    ("hybrid", [{"strategy": "react", "reason": "选择"}]),
])
def test_every_model_phase_consumes_shared_budget(mode, replies):
    run, llm, _ = engine(mode, replies, max_llm_calls=1)
    result = run.run("限制所有额外调用", CONTEXT)
    assert result["termination_reason"] == "budget_exhausted"
    assert result["llm_calls"] == len(llm.requests) == 1 and not result["success"]
    assert result["budget"]["remaining_llm_calls"] == 0


def test_format_retry_counted_and_kept_in_diagnostics():
    run, llm, _ = engine("react", ["not json", actions("generate", "validate")], tools=FakeTools("GOOD"))
    result = run.run("格式重试", CONTEXT)
    assert result["success"] and result["llm_calls"] == 2
    assert result["diagnostics"][0]["response"] == "not json"
    assert len(llm.requests) == 2


def test_api_failure_does_not_fallback_or_retry():
    run, llm, tools = engine("react", [RuntimeError("API不可用")])
    result = run.run("不要隐藏回退", CONTEXT)
    assert result["termination_reason"] == "llm_error"
    assert len(llm.requests) == 1 and not tools.generated


def test_truncated_model_output_is_not_accepted():
    run, llm, tools = engine("react", [actions("generate"), actions("generate")])
    llm.last_finish_reason = "length"
    result = run.run("不能接受截断决策", CONTEXT)
    assert result["termination_reason"] == "format_error" and not tools.generated


@pytest.mark.parametrize("reply", [actions("stop"), actions("generate", "stop")])
def test_early_stop_without_current_validation_is_failure(reply):
    run, _, _ = engine("react", [reply])
    result = run.run("不能提前停止成功", CONTEXT)
    assert not result["success"] and result["termination_reason"] == "model_stop_unverified"


def test_empty_code_and_tool_failure_never_succeed():
    run, _, _ = engine("react", [actions("generate", "validate")], tools=FakeTools(""))
    result = run.run("没有产物", CONTEXT)
    assert not result["success"] and result["termination_reason"] == "tool_error"
    assert result["trajectory"][0]["status"] == "error"


def test_code_change_invalidates_same_score_validation():
    tools = FakeTools("FIRST")
    tools.generate = Mock(side_effect=[{"scenario_code": "FIRST"}, {"scenario_code": "SECOND"}])
    run, _, _ = engine("react", [actions("generate", "validate", "generate"), actions("stop")], tools=tools)
    result = run.run("同分但新代码未验证", CONTEXT)
    assert not result["success"] and not result["validated_artifact_hash"]
    assert result["scenario_code"] == "SECOND" and result["best_verified"]["scenario_code"] == "FIRST"


def test_external_validation_cannot_replace_current_artifact():
    run, _, tools = engine("react", [actions("generate"), actions("validate", code="FAKE")])
    result = run.run("拒绝外部验证代码", CONTEXT)
    assert result["termination_reason"] == "tool_error" and not tools.validated


@pytest.mark.parametrize("field,value", [("coa_data", {}), ("coords", {}), ("matches", {}), ("end_time", 1)])
def test_generate_rejects_model_overriding_source(field, value):
    reply = actions("generate", **{field: value})
    run, _, tools = engine("react", [reply, reply])
    result = run.run("保护来源范围", CONTEXT)
    assert result["termination_reason"] == "format_error" and not tools.generated


def test_reusing_instance_resets_state_and_records_one_reflection_per_run():
    run, _, tools = engine("react", [actions("generate", "validate"), actions("stop")], tools=FakeTools("GOOD"))
    first = run.run("首轮", CONTEXT)
    second = run.run("第二轮", CONTEXT)
    assert first["success"] and not second["success"] and second["scenario_code"] == ""
    assert first["llm_calls"] == second["llm_calls"] == 1 and len(tools.generated) == 1
    assert second["memory_stats"]["total_runs"] == 2


def test_round_limit_and_instance_context_are_preserved():
    source = copy.deepcopy(CONTEXT)
    run, _, _ = engine("react", [actions("generate", "validate")], max_rounds=1)
    result = run.run("有界运行", source)
    assert not result["success"] and result["termination_reason"] == "max_rounds"
    assert source == CONTEXT and result["best_verified"]["score"] == 80


@pytest.mark.parametrize("kwargs", [
    {"mode": "invalid"}, {"max_rounds": 0}, {"max_llm_calls": 0}, {"breadth_width": 4},
    {"breadth_width": 0}, {"max_tokens": 0}, {"max_rounds": True}, {"target_score": 101},
    {"timeout_s": float("nan")}, {"timeout_s": 0}, {"timeout_s": "x"},
    {"allowed_strategies": []}, {"allowed_strategies": ["classic"]},
    {"allowed_strategies": ["auto"]}, {"allowed_strategies": "react"},
])
async def test_invalid_params_fail_before_preprocessing(kwargs):
    result = json.loads(await AFSIMAgentLoopTool().execute(coa_file_path="not-existing", **kwargs))
    assert result["termination_reason"] == "invalid_params" and result["llm_calls"] == 0


def test_allowed_strategies_deduplication_and_tool_schema():
    options = OrchestrationOptions.from_kwargs({"allowed_strategies": ["react", "breadth", "react"]})
    assert options.allowed_strategies == ("react", "breadth")
    schema = AFSIMAgentLoopTool().parameters["properties"]
    assert tuple(schema["mode"]["enum"]) == MODES and schema["mode"]["default"] == "classic"
    assert schema["breadth_width"]["maximum"] == 3
    assert set(schema["allowed_strategies"]["items"]["enum"]) == set(STRATEGIES)


def test_internal_module_is_not_tool_plugin():
    from nanobot.agent.tools.loader import ToolLoader
    assert [cls for cls in ToolLoader().discover() if cls.__name__ == "AFSIMAgentLoopTool"] == [AFSIMAgentLoopTool]
    assert not any(cls.__module__.endswith("_afsim_orchestrator") for cls in ToolLoader().discover())


async def test_classic_output_backwards_compatible_without_llm():
    path = Path(__file__).resolve().parents[2] / "nanobot/skills/afsim-scenario/examples/simplified_sead.md"
    result = json.loads(await AFSIMAgentLoopTool().execute(coa_file_path=str(path)))
    assert result["success"] and result["llm_calls"] == 0
    assert {"converged", "rounds", "history", "score_trajectory", "total_fixes"} <= result.keys()


@pytest.mark.parametrize("mode", STRATEGIES + ("auto", "hybrid"))
async def test_tool_dispatch_and_client_limits(monkeypatch, mode):
    from nanobot.agent.tools import memory_store, react_engine
    memory = MemoryStore()
    monkeypatch.setattr(memory_store, "MemoryStore", lambda **kwargs: memory)
    replies = {
        "react": [actions("generate", "validate")],
        "self-ask": [{"questions": [{"id": "a", "question": "检查来源"}]},
                     {"answer": "工具静态通过"}, actions("validate")],
        "step-back": [{"principles": ["保持执行范围"]}, actions("generate", "validate")],
        "verify": [checklist(), review()], "breadth": [],
    }
    target = "react" if mode in {"auto", "hybrid"} else mode
    scripted = list(replies[target])
    if mode in {"auto", "hybrid"}:
        scripted.insert(0, {"strategy": "react", "reason": "简单任务逐步执行"})
    llm = FakeLLM(scripted)
    constructor = Mock(return_value=llm)
    monkeypatch.setattr(react_engine, "DeepSeekClient", constructor)
    path = Path(__file__).resolve().parents[2] / "nanobot/skills/afsim-scenario/examples/simplified_sead.md"
    result = json.loads(await AFSIMAgentLoopTool().execute(
        coa_file_path=str(path), mode=mode, timeout_s=19, max_tokens=321, max_llm_calls=9))
    assert result["success"] and result["requested_mode"] == mode
    assert {"trajectory", "total_steps", "reflections", "memory_stats"} <= result.keys()
    assert constructor.call_args.kwargs == {"api_key": "", "timeout": 19, "max_retries": 1}
    assert all(r["kwargs"] == {"max_tokens": 321, "json_object": True} for r in llm.requests)


def test_step_back_counts_changed_but_unimproved_artifacts_as_stagnation():
    tools = FakeTools()
    tools.generate = Mock(side_effect=[{"scenario_code": tools.code + f"\nrevision{i}"}
                                      for i in range(3)])
    run, llm, _ = engine("step-back", [
        {"principles": ["保持来源"]}, actions("generate", "validate"),
        actions("generate", "validate"), actions("generate", "validate"),
        {"principles": ["换原则修复"]}, {"actions": candidate("A", "B")["actions"]},
    ], tools=tools)
    result = run.run("改动不等于改善", CONTEXT)
    assert result["success"] and tools.generate.call_count == 3
    assert llm.requests[-2]["phase"] == "step-back:abstract"
    assert llm.requests[-2]["state"]["stagnant_cycles"] == 2


def test_verify_invalidates_passed_report_in_next_model_input():
    run, llm, _ = engine("verify", [checklist(), review("pass", ("A", "B")), review()])
    result = run.run("补充意见绑定具体代码", CONTEXT)
    assert result["success"]
    next_state = llm.requests[-1]["state"]
    assert not next_state["current_review_valid"]
    assert not next_state["verification_report"]["confirmed"]
    assert next_state["verification_report"]["status"] == "review_invalidated"


def test_failure_preserves_current_and_best_verified_artifact():
    run, _, tools = engine("react", [actions("generate", "validate"), RuntimeError("服务不可用")])
    result = run.run("保留失败前的工作", CONTEXT)
    assert result["termination_reason"] == "llm_error" and not result["success"]
    assert result["scenario_code"] == tools.code
    assert result["best_verified"]["scenario_code"] == tools.code
    assert result["validated_artifact_hash"] == result["artifact_hash"]
    assert result["final_score"] == 80


@pytest.mark.parametrize("validation", [
    {"score": 100, "issues": []},
    {"score": float("inf"), "summary": {"errors": 0}, "issues": []},
    {"score": 100, "summary": {"errors": False}, "issues": []},
    {"score": 100, "summary": {"errors": -1}, "issues": []},
    {"score": 100, "summary": {"errors": 0}, "issues": ["invalid"]},
])
def test_malformed_validator_output_cannot_confirm_success(validation):
    tools = FakeTools("GOOD")
    tools.validate = Mock(return_value=validation)
    run, _, _ = engine("react", [actions("generate", "validate")], tools=tools)
    result = run.run("验证输出完整性", CONTEXT)
    assert result["termination_reason"] == "tool_error" and not result["success"]
    assert not result["validated_artifact_hash"] and result["best_verified"] is None


@pytest.mark.parametrize("mode", STRATEGIES)
def test_fixed_mode_cannot_be_switched_by_model_metadata(mode):
    replies = {
        "react": [actions("generate", "validate")],
        "self-ask": [{"questions": [{"id": "a", "question": "核对来源"}]},
                     {"answer": "静态通过"}, actions("validate")],
        "step-back": [{"principles": ["保持来源"]}, actions("generate", "validate")],
        "verify": [checklist(), review()], "breadth": [],
    }
    scripted = [{**r, "strategy": "verify" if mode == "react" else "react"}
                for r in replies[mode]]
    run, llm, _ = engine(mode, scripted, tools=FakeTools("GOOD"), allowed_strategies=["react"])
    result = run.run("固定策略隔离", CONTEXT)
    assert result["success"] and result["selected_strategy"] == mode
    assert len(result["strategy_history"]) == 1
    assert not any(r["phase"] == "route" for r in llm.requests)


def test_hybrid_strategy_work_and_memory_survive_switch():
    run, llm, tools = engine("hybrid", [
        {"strategy": "step-back", "reason": "先提炼约束"},
        {"principles": ["保留执行范围"]}, actions("generate", "validate"),
        {"strategy": "react", "reason": "修复第一项"}, actions("fix", rule_id="A"),
        {"strategy": "step-back", "reason": "回到原有约束"}, actions("fix", rule_id="B"),
    ])
    result = run.run("切换不丢工作记录", CONTEXT)
    assert result["success"] and len(tools.generated) == 1
    last = llm.requests[-1]
    assert last["principles"] == ["保留执行范围"]
    assert "fix_A" in last["state"]["memory"]
    assert last["state"]["strategy_work"]["step-back"]["principles"] == ["保留执行范围"]
    assert [r["phase"] for r in llm.requests].count("step-back:abstract") == 1


def test_breadth_equal_scores_prefer_fewer_line_changes():
    tools = FakeTools()
    original = tools.fix
    def fix(code, issue):
        value, _ = original(code, issue)
        return value + ("\nextra\nextra" if issue["rule"] == "A" else ""), None
    tools.fix = fix
    run, _, _ = engine("breadth", [{"candidates": [candidate("A"), candidate("B")]}],
                       tools=tools, max_rounds=1)
    result = run.run("同错误数同分按改动择优", CONTEXT)
    assert result["scenario_code"] == "BAD_A\nGOOD_B"
    assert [c["accepted"] for c in result["candidate_history"]] == [False, True]


def test_breadth_error_count_has_priority_over_score():
    tools = FakeTools()
    original = tools.validate
    def validate(code):
        data = original(code)
        if "GOOD_A" in code and "GOOD_B" in code:
            data["score"] = 50
        return data
    tools.validate = validate
    run, _, _ = engine("breadth", [{"candidates": [candidate("A"), candidate("A", "B")]}],
                       tools=tools, max_rounds=1)
    result = run.run("错误清零优先于分数", CONTEXT)
    assert result["scenario_code"] == "GOOD_A\nGOOD_B"
    assert result["final_errors"] == 0 and result["final_score"] == 50 and not result["success"]


def test_breadth_deduplicates_identical_results_from_different_orders():
    run, _, _ = engine("breadth", [{"candidates": [candidate("A", "B"), candidate("B", "A")]}])
    result = run.run("不同顺序相同产物", CONTEXT)
    assert result["success"] and result["candidate_history"][1]["duplicate"]
    assert [c["accepted"] for c in result["candidate_history"]] == [True, False]
    assert [e.rule_id for e in run.memory._short_term] == ["A", "B"]


def test_breadth_writes_memory_only_once_after_selection(tmp_path):
    run, _, _ = engine("breadth", [{"candidates": [candidate("A"), candidate("B", "A")]}])
    run.memory = MemoryStore(persist_path=tmp_path / "memory.json")
    save = Mock(wraps=run.memory._save)
    run.memory._save = save
    result = run.run("不保存未采用分支", CONTEXT)
    assert result["success"] and save.call_count == 1
    saved = json.loads((tmp_path / "memory.json").read_text(encoding="utf-8"))
    assert saved["stats"]["total_runs"] == 1
    assert all(r["occurrence_count"] == 1 for r in saved["rules"])


async def test_missing_api_key_returns_explicit_error_without_network(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    path = Path(__file__).resolve().parents[2] / "nanobot/skills/afsim-scenario/examples/simplified_sead.md"
    result = json.loads(await AFSIMAgentLoopTool().execute(coa_file_path=str(path), mode="react"))
    assert result["termination_reason"] == "llm_error"
    assert result["llm_calls"] == 0 and not result["success"]


def test_orchestration_events_include_choices_reviews_candidates_and_format_errors(monkeypatch):
    from nanobot.agent.tools import _afsim_orchestrator as module
    events = []
    monkeypatch.setattr(module, "emit", lambda event, data: events.append((event, copy.deepcopy(data))))
    run, _, _ = engine("hybrid", [
        {"strategy": "verify", "reason": "需要独立核对"}, checklist(), review("unknown"),
        {"strategy": "breadth", "reason": "搜索修复"}, "bad",
        {"candidates": [candidate("A", "B")]},
        {"strategy": "verify", "reason": "确认当前版本"}, review(),
    ])
    result = run.run("保留编排诊断轨迹", CONTEXT)
    assert result["success"]
    names = {event for event, _ in events}
    assert {"orchestration_strategy", "orchestration_review", "orchestration_candidate",
            "orchestration_candidate_selected", "orchestration_format_error"} <= names
    selected = next(data for event, data in events if event == "orchestration_candidate_selected")
    assert selected["candidate_id"] == 0 and selected["artifact_hash"] == result["artifact_hash"]


@pytest.mark.parametrize("phase,key,limit", [
    ("self-ask:decompose", "questions_count", "1–3"),
    ("step-back:abstract", "principles_count", "1–8"),
    ("verify:checklist", "checks_count", "1–8"),
    ("verify:review", "actions_count", "0–3"),
    ("breadth:candidates", "candidates_count", "1–2"),
    ("react:act", "actions_count", "1–3"),
])
def test_phase_contract_explicitly_describes_enforced_limits(phase, key, limit):
    run, _, _ = engine("react", [], breadth_width=2)
    contract = run._response_contract(phase)
    assert contract[key].startswith(limit)
    if phase in {"verify:review", "breadth:candidates"}:
        assert set(contract["allowed_actions"]) == {"fix", "validate", "analyze", "recall"}
        assert contract["forbidden_actions"] == ["generate", "reflect", "stop"]
        assert set(contract["action_inputs"]["fix"]) == {"rule_id"}


def test_checklist_retry_repeats_correct_phase_without_replaying_bad_structure():
    bad = {"action": "validate", "input": checklist()}
    run, llm, _ = engine("verify", [bad, checklist(), review()], tools=FakeTools("GOOD"))
    result = run.run("修复真实接口误解", CONTEXT)
    assert result["success"] and result["llm_calls"] == 3
    assert "response_contract" in llm.requests[0]
    retried = llm.messages[1]
    assert not any(m["role"] == "assistant" for m in retried)
    correction = json.loads(retried[-1]["content"])
    assert correction["phase"] == "verify:checklist"
    assert correction["response_contract"]["checks_count"].startswith("1–8")
    assert "顶层" in correction["instructions"]


def test_verify_stops_with_evidence_when_source_gap_has_no_tool_fix():
    run, llm, tools = engine("verify", [checklist(), review("fail")], tools=FakeTools("GOOD"))
    result = run.run("不能假修复未实现的任务", CONTEXT)
    assert not result["success"] and result["termination_reason"] == "review_unconfirmed"
    assert result["llm_calls"] == 2 and not tools.fixed
    assert result["verification_report"]["checks"][0]["status"] == "fail"
    assert result["verification_report"]["current_review_valid"]
    assert llm.requests[-1]["state"]["allowed_fix_rules"] == []


def test_verify_rejects_check_id_as_rule_and_can_return_unresolved_review():
    bad = review("fail", ("scope",))
    run, llm, tools = engine("verify", [checklist(), bad, review("fail")], tools=FakeTools("GOOD"))
    result = run.run("检查项id不是修复规则", CONTEXT)
    assert result["termination_reason"] == "review_unconfirmed" and not tools.fixed
    assert result["llm_calls"] == 3
    assert "不能引用检查项id" in result["diagnostics"][0]["error"]
    assert llm.requests[-1]["response_contract"]["actions_count"] == "0–3"


def test_breadth_retry_identifies_exact_forbidden_action():
    bad = {"actions": [*candidate("A", "B")["actions"], {"action": "stop", "input": {}}]}
    run, llm, _ = engine("breadth", [{"candidates": [bad]},
                                    {"candidates": [candidate("A", "B")]}])
    result = run.run("不得让候选停止主流程", CONTEXT)
    assert result["success"] and result["llm_calls"] == 2
    assert "stop" in result["diagnostics"][0]["error"]
    assert llm.requests[-1]["state"]["allowed_fix_rules"] == ["A", "B"]
    assert result["candidate_history"][0]["accepted"]


async def real_pipeline():
    from nanobot.agent.tools.afsim_generator_tool import ScenarioGenerator
    from nanobot.agent.tools.coa_parser_tool import COAParseTool
    from nanobot.agent.tools.coord_resolver_tool import CoordResolveTool
    from nanobot.agent.tools.template_matcher_tool import TemplateMatchTool

    path = Path(__file__).resolve().parents[2] / "nanobot/skills/afsim-scenario/examples/simplified_sead.md"
    coa = json.loads(await COAParseTool().execute(file_path=str(path)))
    matches = json.loads(await TemplateMatchTool().execute(entities_json=json.dumps(coa["entities"])))
    coords = json.loads(await CoordResolveTool().execute(geo_refs_json=json.dumps(coa["geo_refs"])))
    generator = ScenarioGenerator(coa, coords, matches)
    context = {"coa_data": coa, "coords": coords, "matches": matches,
               "scenario_name": coa["name"], "end_time": 21600}
    return generator, context


async def test_breadth_repairs_repeated_real_rule_with_independent_validation():
    from nanobot.agent.tools.afsim_agent_loop import FixStrategyLibrary
    from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator

    generator, context = await real_pipeline()
    original = generator.generate(context["scenario_name"], 21600)
    damaged = original + "\nend_sensor\nend_mover\n"
    assert ScenarioValidator(damaged).validate_all().errors == 2

    def validate(code):
        result = ScenarioValidator(code).validate_all()
        return {"score": result.score, "summary": {"errors": result.errors}, "issues": [
            {"rule": i.rule_id, "line": i.line_number, "description": i.description,
             "severity": i.severity} for i in result.issues]}

    llm = FakeLLM([{"candidates": [candidate("SYN_001"), candidate("SYN_001", "SYN_001")]}])
    run = AfsimOrchestrator(llm, {"generate": lambda *args: {"scenario_code": damaged},
        "validate": validate, "fix": FixStrategyLibrary().apply_fix}, MemoryStore(),
        OrchestrationOptions.from_kwargs({"mode": "breadth"}))
    result = run.run("修复真实同规则多条错误", context)
    actual = ScenarioValidator(result["scenario_code"]).validate_all()
    assert result["success"] and actual.errors == 0 and actual.score == 100
    assert [c["accepted"] for c in result["candidate_history"]] == [False, True]
    assert len(run.memory._short_term) == 2
    assert llm.requests[0]["state"]["allowed_fix_rules"] == ["SYN_001"]


async def test_generator_uses_entity_specific_coordinates_and_preserves_callsign_mapping():
    from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator

    generator, context = await real_pipeline()
    before = copy.deepcopy(context)
    code = generator.generate(context["scenario_name"], 21600)
    expected = {"red_sam_1": "27:30:00n 122:30:00e",
                "red_hq22_1": "27:35:00n 122:25:00e",
                "red_hq22_2": "27:35:00n 122:25:00e",
                "red_ew": "27:32:00n 122:28:00e"}
    for name, coordinate in expected.items():
        block = re.search(rf"^platform {name} .*?^end_platform", code, re.M | re.S)
        assert block and f"position {coordinate}" in block[0]
    assert "red-hq22-1 -> red_hq22_1" in code
    assert "confidence=0.5" in code and "未经外部核验" in code
    assert "未实现阶段触发" in code and "未实现行动" in code
    assert ScenarioValidator(code).validate_all().errors == 0
    assert generator.stats.lines_of_code == len(code.splitlines())
    assert generator.generate(context["scenario_name"], 21600) == code
    assert context == before


@pytest.mark.parametrize("base", ["-", "<BASE:missing>"])
def test_ambiguous_or_missing_source_coordinates_are_not_replaced(base):
    from nanobot.agent.tools.afsim_generator_tool import ScenarioGenerator

    coords = {"resolved": [
        {"ref_id": "<TARGET:A>", "afsim_coord": "30:00:00n 120:00:00e"},
        {"ref_id": "<TARGET:B>", "afsim_coord": "31:00:00n 121:00:00e"}]}
    generator = ScenarioGenerator({}, coords, {})
    assert generator._find_coord_for_entity("unknown", {"base": base, "side": "RED"}) == ""
    assert generator.warnings


@pytest.mark.parametrize("callsigns,expected", [
    ("RED-HQ22-1, RED-HQ22-2", ["red-hq22-1", "red-hq22-2"]),
    ("THUNDER_11~14", [f"thunder_{i}" for i in range(11, 15)]),
    ("KNIGHT_1, KNIGHT_2", ["knight_1", "knight_2"]),
])
def test_callsign_numbers_in_model_names_are_not_descending_ranges(callsigns, expected):
    from nanobot.agent.tools.afsim_generator_tool import ScenarioGenerator

    assert ScenarioGenerator({}, {}, {})._parse_callsigns(callsigns) == expected
