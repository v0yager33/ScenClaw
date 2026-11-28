"""Offline binding tests: shared tools honor task-local UI options over model kwargs."""
from __future__ import annotations

import asyncio
import json
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nanobot.agent.tools import afsim_agent_loop as loop_module
from nanobot.agent.tools import afsim_generator_tool as generator_module
from nanobot.agent.tools import coa_parser_tool as coa_module
from nanobot.agent.tools import nl_scenario_planner as planner_module
from nanobot.agent.tools import react_engine
from nanobot.agent.tools.afsim_agent_loop import AFSIMAgentLoopTool
from nanobot.agent.tools.afsim_generator_tool import AFSIMGenerateTool
from nanobot.agent.tools.coa_parser_tool import COAParseTool
from nanobot.agent.tools.context import (
    RequestContext,
    bind_request_context,
    current_request_context,
    reset_request_context,
)
from nanobot.agent.tools.coord_resolver_tool import CoordResolveTool
from nanobot.agent.tools.filesystem import ReadFileTool
from nanobot.agent.tools.nl_scenario_planner import NLToAfsimTool, ScenarioCompileTool
from nanobot.agent.tools.shell import ExecTool
from nanobot.agent.tools.template_matcher_tool import TemplateMatchTool
from nanobot.webui.scenario_options import (
    CODEGEN_STRATEGIES,
    validate_scenario_options,
)
from nanobot.webui.scenario_options import (
    SCENARIO_OPTIONS_METADATA_KEY as KEY,
)


async def execute_with_options(tool, options, *, chat_id="test", **kwargs):
    token = bind_request_context(RequestContext(
        channel="websocket", chat_id=chat_id, session_key=f"websocket:{chat_id}",
        metadata={KEY: options},
    ))
    try:
        return json.loads(await tool.execute(request="离线测试", **kwargs))
    finally:
        reset_request_context(token)


@pytest.fixture
def codegen_spy(monkeypatch):
    def run(tool, kwargs):
        ctx = current_request_context()
        return json.dumps({"kwargs": kwargs, "chat_id": ctx.chat_id if ctx else None,
                           "generation_mode": kwargs["generation_mode"],
                           "codegen_strategy": kwargs.get("codegen_strategy", "react")})
    spy = Mock(side_effect=run)
    monkeypatch.setattr(planner_module, "_run_model_codegen", spy)
    return spy


@pytest.mark.parametrize("strategy", CODEGEN_STRATEGIES)
@pytest.mark.parametrize("runtime", [False, True])
async def test_context_overrides_actual_codegen_kwargs(strategy, runtime, codegen_spy, tmp_path):
    options = validate_scenario_options({"generation_mode": "llm_direct", "codegen_strategy": strategy,
                                         "runtime_validate": runtime})
    result = await execute_with_options(
        NLToAfsimTool(tmp_path), options, generation_mode="ir_compile", codegen_strategy="model-invented",
        runtime_validate=not runtime,
        codegen_profile="single_file_noncombat" if strategy == "react" else "model-invented",
        max_codegen_steps=3,
    )
    kwargs = codegen_spy.call_args.args[1]
    assert kwargs["generation_mode"] == "llm_direct"
    assert kwargs["codegen_strategy"] == strategy and kwargs["runtime_validate"] is runtime
    if strategy != "react":
        assert kwargs["codegen_profile"] == "single_file_noncombat"
    assert kwargs["max_codegen_steps"] == 3  # Preferences cannot set budgets/paths.
    assert result["generation_mode"] == "llm_direct" and result["codegen_strategy"] == strategy
    assert current_request_context() is None


async def test_react_context_preserves_explicit_restrictive_profile(codegen_spy, tmp_path):
    result = await execute_with_options(
        NLToAfsimTool(tmp_path), validate_scenario_options({"generation_mode": "llm_direct"}),
        codegen_profile="single_file_noncombat", runtime_validate=True,
    )
    assert result["kwargs"]["codegen_profile"] == "single_file_noncombat"
    assert result["kwargs"]["runtime_validate"] is False


@pytest.mark.parametrize("runtime", [False, True])
async def test_from_ir_removes_strategy_and_profile_from_real_kwargs(runtime, codegen_spy, tmp_path):
    result = await execute_with_options(
        NLToAfsimTool(tmp_path), validate_scenario_options({"generation_mode": "llm_from_ir",
                                                          "runtime_validate": runtime}),
        generation_mode="llm_direct", codegen_strategy="breadth", codegen_profile="single_file_noncombat",
        runtime_validate=not runtime,
    )
    kwargs = result["kwargs"]
    assert kwargs["generation_mode"] == "llm_from_ir" and kwargs["runtime_validate"] is runtime
    assert "codegen_strategy" not in kwargs and "codegen_profile" not in kwargs


async def test_ir_context_routes_compiler_not_codegen(monkeypatch, codegen_spy, tmp_path):
    planned = SimpleNamespace(success=False, out_of_scope=None, attempts=[], rounds=1, capability_gaps=[])
    planner = SimpleNamespace(plan=Mock(return_value=planned))
    factory = Mock(return_value=planner)
    monkeypatch.setattr(planner_module, "_make_planner", factory)
    result = await execute_with_options(
        NLToAfsimTool(tmp_path), validate_scenario_options({}), generation_mode="llm_direct",
        codegen_strategy="verify", codegen_profile="single_file_noncombat", runtime_validate=True,
    )
    codegen_spy.assert_not_called()
    kwargs = factory.call_args.args[0]
    assert kwargs["generation_mode"] == "ir_compile" and kwargs["runtime_validate"] is False
    assert "codegen_strategy" not in kwargs and "codegen_profile" not in kwargs
    assert result["generation_mode"] == "ir_compile" and result["trace"] == []


@pytest.mark.parametrize("bad", [{"generation_mode": "private-secret"}, {"api_key": "private-secret"},
                                  {"codegen_strategy": "verify"}, {"runtime_validate": "true"}])
async def test_invalid_context_does_not_call_backend(bad, codegen_spy, tmp_path):
    result = await execute_with_options(NLToAfsimTool(tmp_path), bad, generation_mode="llm_direct")
    assert result["reason"] == "invalid_scenario_options" and "private-secret" not in json.dumps(result)
    codegen_spy.assert_not_called()


async def test_concurrent_contexts_stay_isolated_through_to_thread(monkeypatch, tmp_path):
    barrier = Barrier(2)
    tool = NLToAfsimTool(tmp_path)
    def run(shared, kwargs):
        barrier.wait(timeout=10)
        assert shared is tool
        ctx = current_request_context()
        return json.dumps({"chat_id": ctx.chat_id, "kwargs": kwargs})
    monkeypatch.setattr(planner_module, "_run_model_codegen", run)
    first, second = await asyncio.gather(
        execute_with_options(tool, validate_scenario_options({"generation_mode": "llm_direct",
                                                              "codegen_strategy": "breadth"}), chat_id="one"),
        execute_with_options(tool, validate_scenario_options({"generation_mode": "llm_from_ir",
                                                              "runtime_validate": True}), chat_id="two"),
    )
    assert first["chat_id"] == "one" and first["kwargs"]["codegen_strategy"] == "breadth"
    assert first["kwargs"]["runtime_validate"] is False
    assert second["chat_id"] == "two" and second["kwargs"]["generation_mode"] == "llm_from_ir"
    assert second["kwargs"]["runtime_validate"] is True and "codegen_strategy" not in second["kwargs"]
    assert current_request_context() is None


async def test_without_options_legacy_kwargs_are_unchanged(codegen_spy, tmp_path):
    tool = NLToAfsimTool(tmp_path)
    supplied = {"request": "legacy", "generation_mode": "llm_direct", "codegen_strategy": "verify",
                "runtime_validate": True}
    await tool.execute(**supplied)
    assert codegen_spy.call_args.args[1] == supplied  # No forced profile outside UI context.
    token = bind_request_context(RequestContext(channel="cli", chat_id="legacy", metadata={"other": "ignored"}))
    try:
        await tool.execute(**supplied)
        assert codegen_spy.call_args.args[1] == supplied
    finally:
        reset_request_context(token)
    result = json.loads(await tool.execute(request="legacy", generation_mode="llm_from_ir",
                                           codegen_strategy="verify"))
    assert result["reason"] == "codegen_strategy requires llm_direct"


async def test_without_context_default_still_routes_ir_compiler(monkeypatch, tmp_path):
    planned = SimpleNamespace(success=False, out_of_scope=None, attempts=[], rounds=1, capability_gaps=[])
    factory = Mock(return_value=SimpleNamespace(plan=Mock(return_value=planned)))
    monkeypatch.setattr(planner_module, "_make_planner", factory)
    await NLToAfsimTool(tmp_path).execute(request="legacy")
    assert factory.call_args.args[0] == {"request": "legacy"}


def test_runtime_settings_fallback_reaches_codegen_without_env(monkeypatch, tmp_path):
    from nanobot.afsim import code_react
    monkeypatch.delenv("AFSIM_MISSION_EXE", raising=False)
    config = SimpleNamespace(afsim=SimpleNamespace(mission_exe=str(tmp_path / "mission.exe")),
                             api_key="private-secret")
    loader = Mock(return_value=config)
    monkeypatch.setattr("nanobot.config.loader.load_config", loader)
    llm = Mock(side_effect=AssertionError("No model calls"))
    monkeypatch.setattr(planner_module, "_make_llm", Mock(return_value=llm))
    runner = Mock(return_value=SimpleNamespace(run=Mock(return_value={
        "success": False, "runtime_verified": False, "llm_calls": 0, "trace": [],
    })))
    monkeypatch.setattr(code_react, "AfsimCodeReAct", runner)
    policy = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True)
    result = json.loads(planner_module._run_model_codegen(NLToAfsimTool(tmp_path, policy), {
        "request": "offline", "generation_mode": "llm_direct", "runtime_validate": True,
        "codegen_strategy": "verify", "codegen_profile": "single_file_noncombat",
    }))
    loader.assert_called_once_with()
    assert runner.call_args.kwargs["exec_tool"] is policy
    assert runner.call_args.kwargs["runtime_validate"] is True
    assert result["runtime_verified"] is False and "private-secret" not in json.dumps(result)
    llm.assert_not_called()


def test_settings_runtime_path_still_uses_original_exec_guard(monkeypatch, tmp_path):
    from nanobot.afsim.code_react import AfsimCodeReAct
    monkeypatch.delenv("AFSIM_MISSION_EXE", raising=False)
    exe = tmp_path / "mission.exe"
    exe.write_bytes(b"offline placeholder; never executed")
    monkeypatch.setattr("nanobot.config.loader.load_config", lambda: SimpleNamespace(
        afsim=SimpleNamespace(mission_exe=str(exe))))
    policy = Mock()
    policy._prepare_command.return_value = "blocked by original exec policy"
    engine = AfsimCodeReAct(Mock(), tmp_path, exec_tool=policy, noncombat=True)
    subprocess_run = Mock(side_effect=AssertionError("No simulator calls"))
    monkeypatch.setattr("nanobot.afsim.code_react.subprocess.run", subprocess_run)
    result = engine._runtime(tmp_path, "offline", {})
    assert result["blocked"] and result["error"] == "blocked by original exec policy"
    policy._prepare_command.assert_called_once()
    assert str(exe) in policy._prepare_command.call_args.args[0]
    subprocess_run.assert_not_called()


def test_options_cannot_bypass_codegen_workspace_guard(monkeypatch, tmp_path):
    llm_factory = Mock(side_effect=AssertionError("No model calls"))
    monkeypatch.setattr(planner_module, "_make_llm", llm_factory)
    tool = NLToAfsimTool(tmp_path, ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True))
    result = json.loads(planner_module._run_model_codegen(tool, {
        "request": "offline", "generation_mode": "llm_direct", "runtime_validate": False,
        "codegen_strategy": "verify", "output_path": str(tmp_path.parent / "outside"),
    }))
    assert result["success"] is False and result["error_type"] == "WorkspaceBoundaryError"
    llm_factory.assert_not_called()


UI_GENERATION_ERROR = (
    "Error: 界面已选择想定生成模式，请读取冻结COA并使用nl_to_afsim；"
    "不可用旧模板工具绕过选择"
)
INVALID_UI_GENERATION_ERROR = (
    "Error: 界面想定生成选项无效，请检查选项后读取冻结COA并使用nl_to_afsim；"
    "不可用旧模板工具绕过选择"
)
LEGACY_UI_OPTIONS = [
    {},
    {"generation_mode": "ir_compile", "codegen_strategy": "react", "runtime_validate": False},
    *({"generation_mode": "llm_direct", "codegen_strategy": strategy, "runtime_validate": runtime}
      for strategy in CODEGEN_STRATEGIES for runtime in (False, True)),
    *({"generation_mode": "llm_from_ir", "runtime_validate": runtime} for runtime in (False, True)),
]
MALFORMED_UI_OPTIONS = [
    None, "private-secret", ["private-secret"], False, 42,
    {"api_key-private-secret": "private-secret"},
    {"generation_mode": "private-secret"},
    {"generation_mode": {"api_key": "private-secret"}},
    {"codegen_strategy": "private-secret"},
    {"codegen_strategy": ["private-secret"]},
    {"runtime_validate": "private-secret"},
    {"runtime_validate": 1},
    {"generation_mode": "ir_compile", "runtime_validate": True},
    {"generation_mode": "ir_compile", "codegen_strategy": "verify"},
    {"generation_mode": "llm_from_ir", "codegen_strategy": "breadth"},
]
LEGACY_INPUT_ERRORS = {
    "afsim_generate": "Error generating AFSIM scenario: 'coa_data_json'",
    "afsim_agent_loop": "Error in agent loop: 'coa_file_path'",
    "scenario_compile": "Error: provide either 'scenario_ir_json' or 'scenario_ir_path'.",
}


@pytest.fixture(params=[AFSIMGenerateTool, AFSIMAgentLoopTool, ScenarioCompileTool],
                ids=["afsim_generate", "afsim_agent_loop", "scenario_compile"])
def legacy_artifact_tool(request):
    return request.param()


@pytest.fixture
def legacy_backend_spies(monkeypatch):
    """Fail if a guarded execute reaches parsing, artifacts, compilation or models."""
    spies = []
    for module, name in [
        (generator_module, "ScenarioGenerator"),
        (loop_module, "AgentLoop"),
        (coa_module, "COAParseTool"),
        (planner_module, "ScenarioIR"),
        (planner_module, "AfsimCompiler"),
        (planner_module, "_make_llm"),
        (planner_module, "_run_model_codegen"),
        (planner_module, "_write_project_output"),
        (react_engine, "DeepSeekClient"),
    ]:
        spy = Mock(side_effect=AssertionError(f"Offline test must not execute {name}"))
        monkeypatch.setattr(module, name, spy)
        spies.append(spy)
    yield spies
    for spy in spies:
        spy.assert_not_called()


def legacy_artifact_kwargs(tmp_path):
    # A valid legacy JSON payload must still be rejected before generation; all
    # path/model/credential arguments are deliberately irrelevant to the guard.
    return {
        "coa_data_json": "{}", "coords_json": "{}", "matches_json": "{}",
        "coa_file_path": str(tmp_path / "private-secret-frozen.txt"),
        "scenario_ir_json": "{}", "scenario_ir_path": str(tmp_path / "private-secret-ir.json"),
        "output_path": str(tmp_path / "private-secret-output" / "scenario.txt"),
        "scenario_name": "private-secret", "api_key": "private-secret", "mode": "react",
    }


async def execute_legacy_with_metadata(tool, metadata, **kwargs):
    token = bind_request_context(RequestContext(
        channel="websocket", chat_id="legacy-ui", session_key="websocket:legacy-ui",
        metadata=metadata,
    ))
    try:
        return await tool.execute(**kwargs)
    finally:
        reset_request_context(token)


@pytest.mark.parametrize("options", LEGACY_UI_OPTIONS)
async def test_ui_options_reject_all_real_legacy_artifact_tools(
    options, legacy_artifact_tool, legacy_backend_spies, tmp_path,
):
    metadata = {KEY: options}
    before = json.dumps(metadata, sort_keys=True)
    result = await execute_legacy_with_metadata(
        legacy_artifact_tool, metadata, **legacy_artifact_kwargs(tmp_path),
    )
    assert result == UI_GENERATION_ERROR
    assert json.dumps(metadata, sort_keys=True) == before
    assert "private-secret" not in result
    assert list(tmp_path.iterdir()) == []
    assert current_request_context() is None


@pytest.mark.parametrize("bad", MALFORMED_UI_OPTIONS)
async def test_malformed_ui_options_reject_without_echo_or_backend(
    bad, legacy_artifact_tool, legacy_backend_spies, tmp_path,
):
    result = await execute_legacy_with_metadata(
        legacy_artifact_tool, {KEY: bad}, **legacy_artifact_kwargs(tmp_path),
    )
    assert result == INVALID_UI_GENERATION_ERROR
    assert "private-secret" not in result
    assert list(tmp_path.iterdir()) == []
    assert current_request_context() is None


@pytest.mark.parametrize("kwargs", [{}, {"mode": "private-secret", "max_rounds": 0,
                                        "coa_data_json": "private-secret", "scenario_ir_json": "private-secret"}])
async def test_ui_guard_precedes_legacy_argument_validation(
    kwargs, legacy_artifact_tool, legacy_backend_spies,
):
    result = await execute_legacy_with_metadata(
        legacy_artifact_tool, {KEY: {"generation_mode": "llm_direct"}}, **kwargs,
    )
    assert result == UI_GENERATION_ERROR


async def test_real_legacy_tools_keep_no_context_and_no_options_behavior(
    legacy_artifact_tool, legacy_backend_spies,
):
    assert current_request_context() is None
    expected = LEGACY_INPUT_ERRORS[legacy_artifact_tool.name]
    assert await legacy_artifact_tool.execute() == expected
    result = await execute_legacy_with_metadata(
        legacy_artifact_tool, {"other": "ignored", "generation_mode": "llm_direct"},
    )
    assert result == expected
    assert current_request_context() is None


async def test_shared_legacy_tools_isolate_concurrent_ui_and_legacy_contexts(
    legacy_artifact_tool, legacy_backend_spies,
):
    cases = [
        ({KEY: {"generation_mode": "llm_direct", "codegen_strategy": "breadth"}}, UI_GENERATION_ERROR),
        ({KEY: {"generation_mode": "ir_compile"}}, UI_GENERATION_ERROR),
        ({KEY: {"generation_mode": "llm_from_ir"}}, UI_GENERATION_ERROR),
        ({KEY: {"api_key": "private-secret"}}, INVALID_UI_GENERATION_ERROR),
        ({"other": "ignored"}, LEGACY_INPUT_ERRORS[legacy_artifact_tool.name]),
        (None, LEGACY_INPUT_ERRORS[legacy_artifact_tool.name]),
    ]
    barrier = asyncio.Barrier(len(cases))

    async def run(index, metadata, expected):
        ctx = RequestContext(channel="websocket", chat_id=str(index), metadata=metadata) if metadata is not None else None
        token = bind_request_context(ctx) if ctx is not None else None
        try:
            # Every context is bound before any of the shared execute calls.
            await asyncio.wait_for(barrier.wait(), timeout=10)
            assert current_request_context() is ctx
            result = await legacy_artifact_tool.execute()
            assert result == expected
            assert current_request_context() is ctx
            return result
        finally:
            if token is not None:
                reset_request_context(token)
            assert current_request_context() is None

    results = await asyncio.gather(*(run(index, metadata, expected)
                                     for index, (metadata, expected) in enumerate(cases)))
    assert results == [expected for _, expected in cases]
    assert current_request_context() is None
    assert await legacy_artifact_tool.execute() == LEGACY_INPUT_ERRORS[legacy_artifact_tool.name]


@pytest.mark.parametrize("options", [*LEGACY_UI_OPTIONS, {"api_key": "private-secret"}])
async def test_ui_options_do_not_block_real_reading_and_analysis_tools(options, tmp_path):
    source = tmp_path / "frozen_coa.txt"
    text = "# COA方案: Frozen offline COA\n## Overview\n" + "Read-only source for analysis. " * 6
    source.write_text(text, encoding="utf-8")
    token = bind_request_context(RequestContext(channel="websocket", chat_id="read-ui", metadata={KEY: options}))
    try:
        read_result = await ReadFileTool(workspace=tmp_path).execute(path=str(source))
        assert "Frozen offline COA" in read_result
        parsed = json.loads(await COAParseTool().execute(file_path=str(source)))
        assert parsed["name"] == "Frozen offline COA" and parsed["entities"] == []
        coords = json.loads(await CoordResolveTool().execute(geo_refs_json="[]"))
        assert coords["summary"]["total"] == 0
        matches = json.loads(await TemplateMatchTool().execute(entities_json="[]"))
        assert matches["matches"] == []
        assert source.read_text(encoding="utf-8") == text
    finally:
        reset_request_context(token)
