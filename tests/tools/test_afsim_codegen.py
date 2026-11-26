"""Contract tests for the opt-in, model-authored nl_to_afsim generation modes.

The scenario below is handwritten, not compiler output. Offline tests use a
scripted synchronous chat client; only the mission smoke tests need
AFSIM_MISSION_EXE. A missing code_react module is a test failure, not a skip.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from nanobot import afsim as afsim_package
from nanobot.afsim import AfsimCompiler, ScenarioIR, lint_afsim
from nanobot.afsim import compiler as compiler_module
from nanobot.afsim import project_emitter as emitter_module
from nanobot.agent.tools import nl_scenario_planner as planner_module
from nanobot.agent.tools.context import ToolContext
from nanobot.agent.tools.nl_scenario_planner import NLToAfsimTool, ScenarioIRPlanner
from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator
from nanobot.agent.tools.shell import ExecTool
from nanobot.config.schema import Config
from tests.tools.test_nl_scenario_planner import _valid_ir

# Two nearby airborne platforms; only blue carries the geometric observer.
# Output and the standard simulation script are intentional profile positives.
AFSIM_CODE = """# Handwritten codegen geometry probe; never emitted by AfsimCompiler.
log_file output/mission.log
end_time 10 s

event_output
   file output/events.evt
   disable all
   enable PLATFORM_ADDED
   enable SENSOR_DETECTION_ATTEMPT
   enable SENSOR_TRACK_INITIATED
end_event_output

platform_type GEOMETRY_PROBE WSF_PLATFORM
   mover WSF_AIR_MOVER
   end_mover
   sensor eyes WSF_GEOMETRIC_SENSOR
      on
      frame_time 1 s
      maximum_range 20 km
      azimuth_field_of_view -180 deg 180 deg
      elevation_field_of_view -90 deg 90 deg
      reports_range
      reports_bearing
      reports_elevation
      reports_velocity
   end_sensor
   processor tracks WSF_TRACK_PROCESSOR
   end_processor
end_platform_type

platform blue_probe GEOMETRY_PROBE
   side blue
   position 30.0n 120.0e altitude 6000 m
   heading 90 deg
   route
      position 30.0n 120.0e altitude 6000 m speed 400 knots
      position 30.0n 120.1e altitude 6000 m speed 400 knots
   end_route
end_platform

platform red_probe WSF_PLATFORM
   side red
   position 30.0n 120.01e altitude 6000 m
end_platform

execute at_time 1 s absolute
   WsfPlatform target = WsfSimulation.FindPlatform("red_probe");
   writeln("CODEGEN_PROBE ", target.Name(), " at T=", TIME_NOW);
end_execute
"""
EVENT_BLOCK = AFSIM_CODE.split("event_output\n", 1)[1].split("end_event_output", 1)[0]
REQUEST = "蓝方几何传感器观察附近红方平台，仿真10秒，输出真实探测事件。"


def _acceptance() -> dict[str, Any]:
    return {
        "expected_platforms": {"blue_probe": "blue", "red_probe": "red"},
        "minimum_observers": 1,
        "event_assertions": [{
            "event_type": "SENSOR_TRACK_INITIATED",
            "source_platform": "blue_probe",
            "target_platform": "red_probe",
            "minimum_count": 1,
        }],
    }


def _probe_ir() -> dict[str, Any]:
    """Adapt the established IR fixture to the handwritten two-platform probe."""
    payload = _valid_ir()
    payload["mission"]["duration_s"] = 10
    for index, (platform_id, longitude) in enumerate((("blue_probe", 120.0), ("red_probe", 120.01))):
        physical = payload["platforms"][index]
        intent = payload["mission"]["platforms"][index]
        position = {"latitude_deg": 30.0, "longitude_deg": longitude, "altitude_m": 6000.0}
        physical.update(platform_id=platform_id, position=copy.deepcopy(position))
        intent.update(platform_id=platform_id, domain="air", initial_position=copy.deepcopy(position),
                      type_hint="几何观察机" if index == 0 else "静止目标")
    blue = payload["platforms"][0]
    blue["platform_type"] = "GEOMETRY_PROBE"
    blue["sensors"][0]["instance_name"] = "eyes"
    blue["route"] = [{
        "position": {"latitude_deg": 30.0, "longitude_deg": 120.1, "altitude_m": 6000.0},
        "speed_mps": 400 * 1852 / 3600,
    }]
    payload["sensors"][0]["maximum_range_m"] = 20_000.0
    payload["assertions"][0].update(
        event_type="SENSOR_TRACK_INITIATED", source_platform="blue_probe",
        target_platform="red_probe", sensor_name="eyes",
    )
    return payload


def _action(action: str, **fields: Any) -> dict[str, Any]:
    return {"action": action, "reason": "scripted contract test", **fields}


def _write(code: str = AFSIM_CODE) -> dict[str, Any]:
    return _action("write_code", code=code)


def _patch(old: str, new: str) -> dict[str, Any]:
    return _action("patch_code", replacements=[{"old": old, "new": new}])


class ScriptedModel:
    """Return exactly the scripted JSON/error, recording immutable conversations."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = copy.deepcopy(responses)
        self.calls: list[dict[str, Any]] = []
        self.last_finish_reason: str | None = None
        self.last_usage = None

    def chat(
        self, messages: list[dict], temperature: float = 0.3,
        max_tokens: int = 8192, json_object: bool = True, **kwargs: Any,
    ) -> str:
        self.calls.append({
            "messages": copy.deepcopy(messages), "temperature": temperature,
            "max_tokens": max_tokens, "json_object": json_object, **kwargs,
        })
        assert json_object is True, "Code actions and extraction must request JSON mode"
        assert self.responses, "Model called beyond its scripted budget"
        response = self.responses.pop(0)
        self.last_finish_reason = "stop"
        if isinstance(response, BaseException):
            raise response
        if isinstance(response, tuple):
            response, self.last_finish_reason = response
        return response if isinstance(response, str) else json.dumps(response, ensure_ascii=False)


@pytest.fixture
def codegen_module() -> Any:
    # Delayed import keeps the independent scenario/legacy tests collectable
    # while the production module is being implemented. Do not importorskip.
    return importlib.import_module("nanobot.afsim.code_react")


def _run(module: Any, root: Path, steps: list[Any], **kwargs: Any) -> tuple[dict, ScriptedModel]:
    model = ScriptedModel(steps)
    options = {"max_steps": len(steps), "runtime_validate": False, **kwargs}
    runner = module.AfsimCodeReAct(model, root / "run", **options)
    result = runner.run(REQUEST, hints={"duration_s": 10}, acceptance=_acceptance())
    assert isinstance(result, dict)
    assert len(model.calls) <= options["max_steps"]
    assert isinstance(result["trace"], list)
    assert all("action" in step and "observation" in step for step in result["trace"])
    return result, model


def _failed(result: dict[str, Any]) -> None:
    assert result["success"] is False, result
    assert isinstance(result["termination_reason"], str) and result["termination_reason"], result


def _artifact(result: dict, expected: str, root: Path, *, verified: bool = True) -> Path:
    entry = Path(result["project"]["entry"])
    project_root = Path(result["project"]["project_root"])
    assert entry.is_absolute() and project_root.is_absolute()
    assert entry.is_relative_to(root.resolve())
    assert entry.is_relative_to(project_root)
    assert entry.name == "scenario.txt"
    assert re.fullmatch(r"version_\d{3}", entry.parent.name)
    source = entry.read_bytes()
    assert source == expected.encode("utf-8"), "No rewriting, patching, or newline conversion by host"
    assert result["afsim_code"].encode("utf-8") == source
    assert result["artifact_hash"] == hashlib.sha256(source).hexdigest()
    if verified:
        assert result["validated_artifact_hash"] == result["artifact_hash"]
    assert result["source_unchanged"] is True
    return entry


def _forbid_compiler(monkeypatch: pytest.MonkeyPatch, module: Any) -> list[Mock]:
    constructor = Mock(side_effect=AssertionError("Model modes must not construct AfsimCompiler"))
    compile_call = Mock(side_effect=AssertionError("Model modes must not compile IR"))
    emit_call = Mock(side_effect=AssertionError("Model modes must not emit an include project"))
    monkeypatch.setattr(AfsimCompiler, "__init__", constructor)
    monkeypatch.setattr(AfsimCompiler, "compile", compile_call)
    for owner in (afsim_package, compiler_module, emitter_module, planner_module, module):
        if hasattr(owner, "emit_project"):
            monkeypatch.setattr(owner, "emit_project", emit_call)
        if hasattr(owner, "compile_scenario"):
            monkeypatch.setattr(owner, "compile_scenario", compile_call)
    return [constructor, compile_call, emit_call]


def _no_subprocess(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record forbidden spawns even if production catches their AssertionError."""
    calls = Mock()
    for owner, name, factory in (
        (subprocess, "run", Mock), (subprocess, "Popen", Mock),
        (asyncio, "create_subprocess_exec", AsyncMock),
        (asyncio, "create_subprocess_shell", AsyncMock),
    ):
        spawn = factory(side_effect=AssertionError("This test must not start a host process"))
        calls.attach_mock(spawn, name)
        monkeypatch.setattr(owner, name, spawn)
    return calls


def _no_exec(monkeypatch: pytest.MonkeyPatch) -> Mock:
    calls = _no_subprocess(monkeypatch)
    execute = AsyncMock(side_effect=AssertionError("An unvalidated source must never reach ExecTool"))
    calls.attach_mock(execute, "execute")
    monkeypatch.setattr(ExecTool, "execute", execute)
    return calls


def _blocked_mission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An existing mission-named path; process tripwires forbid its execution."""
    mission = tmp_path / "mission.exe"
    mission.write_bytes(b"MZ-test-placeholder-not-an-executable")
    monkeypatch.setenv("AFSIM_MISSION_EXE", str(mission))


def _mission() -> Path:
    executable = os.environ.get("AFSIM_MISSION_EXE")
    if not executable:
        pytest.skip("Set AFSIM_MISSION_EXE to enable the real AFSIM mission smoke tests")
    mission = Path(executable)
    assert mission.is_absolute() and mission.is_file(), "AFSIM_MISSION_EXE must be an existing absolute path"
    return mission


def test_handwritten_geometry_fixture_passes_both_real_static_validators() -> None:
    lint = lint_afsim(AFSIM_CODE)
    report = ScenarioValidator(AFSIM_CODE).validate_all()
    assert lint.is_valid, lint.diagnostics
    assert report.errors == 0, [(issue.rule_id, issue.description) for issue in report.issues]
    assert len(re.findall(r"^platform ", AFSIM_CODE, re.M)) == 2
    assert "file output/events.evt" in EVENT_BLOCK
    assert "include" not in AFSIM_CODE
    payload = _probe_ir()
    planner_module._sync_intents(payload)
    ScenarioIR.model_validate(payload)


def test_static_error_is_observed_then_only_model_patch_repairs_it(
    codegen_module: Any, tmp_path: Path,
) -> None:
    bad = AFSIM_CODE.replace("end_mover\n", "# missing end_mover\n", 1)
    result, model = _run(codegen_module, tmp_path, [
        _write(bad), _action("validate_static"),
        _patch("# missing end_mover\n", "end_mover\n"),
        _action("validate_static"), _action("finish"),
    ])
    assert result["success"] is True, result
    assert result["runtime_verified"] is False
    assert not result["runtime_artifact_hash"]
    _artifact(result, AFSIM_CODE, tmp_path)
    assert (tmp_path / "run" / "version_001" / "scenario.txt").read_bytes() == bad.encode()
    assert (tmp_path / "run" / "version_002" / "scenario.txt").read_bytes() == AFSIM_CODE.encode()
    assert [step["action"] for step in result["trace"]] == [
        "write_code", "validate_static", "patch_code", "validate_static", "finish",
    ]
    feedback = json.dumps(model.calls[2]["messages"], ensure_ascii=False)
    assert "end_mover" in feedback
    assert any(word in feedback.lower() for word in ("error", "mismatch", "missing", "错误"))


def test_validate_static_really_invokes_linter_and_scenario_validator(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    lint_spy = Mock(wraps=lint_afsim)
    validator_spy = Mock()
    # Patch public functions and any already-imported local alias, without
    # substituting synthetic successful reports for the real checks.
    for owner in (afsim_package, importlib.import_module("nanobot.afsim.linter"), codegen_module):
        if hasattr(owner, "lint_afsim"):
            monkeypatch.setattr(owner, "lint_afsim", lint_spy)
    original_validate = ScenarioValidator.validate_all

    def validate(instance: ScenarioValidator) -> Any:
        validator_spy(instance)
        return original_validate(instance)

    # Preserve method binding and execute the real validator exactly once per call.
    monkeypatch.setattr(ScenarioValidator, "validate_all", validate)
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("validate_static"), _action("finish"),
    ])
    assert result["success"] is True, result
    assert lint_spy.call_count >= 1 and validator_spy.call_count >= 1
    assert any(call.args[0] == AFSIM_CODE for call in lint_spy.call_args_list)


@pytest.mark.parametrize("steps", [
    [_action("finish")],
    [_write(), _action("finish")],
    [_write(AFSIM_CODE.replace("end_time 10 s", "")), _action("validate_static"), _action("finish")],
], ids=["no-source", "no-static", "failed-static"])
def test_early_finish_cannot_report_success(codegen_module: Any, tmp_path: Path, steps: list) -> None:
    result, _ = _run(codegen_module, tmp_path, steps)
    _failed(result)
    assert not result["validated_artifact_hash"]
    assert result["runtime_verified"] is False


@pytest.mark.parametrize("change_action", ["write_code", "patch_code"])
def test_each_new_source_invalidates_old_static_acceptance(
    codegen_module: Any, tmp_path: Path, change_action: str,
) -> None:
    changed = AFSIM_CODE.replace("heading 90 deg", "heading 91 deg")
    change = _write(changed) if change_action == "write_code" else _patch("heading 90 deg", "heading 91 deg")
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("validate_static"), change, _action("finish"),
    ])
    _failed(result)
    _artifact(result, changed, tmp_path, verified=False)
    assert not result["validated_artifact_hash"], "A new version must clear the old validation hash"
    assert not result["runtime_artifact_hash"]
    assert (tmp_path / "run" / "version_001" / "scenario.txt").read_bytes() == AFSIM_CODE.encode()


@pytest.mark.parametrize("bad_code", [
    AFSIM_CODE.replace("end_time 10 s", ""),
    AFSIM_CODE.replace("end_time 10 s", "end_time 11 s"),
    AFSIM_CODE.replace("end_time 10 s", "end_time 0 s"),
    AFSIM_CODE.replace("event_output\n" + EVENT_BLOCK + "end_event_output\n", ""),
    AFSIM_CODE.replace("output/events.evt", "output/not_events.evt"),
], ids=["missing-end-time", "duration-mismatch", "zero-duration", "missing-events", "wrong-event-path"])
def test_duration_and_required_event_output_are_static_gates(
    codegen_module: Any, tmp_path: Path, bad_code: str,
) -> None:
    result, _ = _run(codegen_module, tmp_path, [
        _write(bad_code), _action("validate_static"), _action("finish"),
    ])
    _failed(result)
    assert not result["validated_artifact_hash"]


@pytest.mark.parametrize("replacement", [
    {"old": "not present in source", "new": "anything"},
    {"old": "end_platform", "new": "anything"},
], ids=["missing-old", "ambiguous-old"])
def test_patch_requires_one_exact_match_and_cannot_overwrite_source(
    codegen_module: Any, tmp_path: Path, replacement: dict,
) -> None:
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("patch_code", replacements=[replacement]),
    ])
    _failed(result)
    _artifact(result, AFSIM_CODE, tmp_path, verified=False)
    assert len(list(tmp_path.rglob("version_*/scenario.txt"))) == 1


@pytest.mark.parametrize("response", [
    ('{"action":"write_code","code":"end_time 10 s', "length"),
    '{"action":"run_runtime","reason":"unfinished"',
    '```json\n{"action":"finish","reason":"pretend"}\n```',
    '{"action":"finish","reason":"pretend"} trailing text',
], ids=["truncated-code", "truncated-runtime", "markdown-not-json", "trailing-text"])
def test_malformed_or_truncated_json_never_creates_runnable_source(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, response: Any,
) -> None:
    execute = _no_exec(monkeypatch)
    _blocked_mission(tmp_path, monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [response, _action("run_runtime"), _action("finish")],
                     runtime_validate=True)
    _failed(result)
    assert not execute.mock_calls
    assert not list(tmp_path.rglob("version_*/scenario.txt"))
    assert not result["runtime_artifact_hash"]


@pytest.mark.parametrize("prefix", [
    'include_once "shared.txt"\n',
    'include "../outside.txt"\n',
    'include "C:/outside.txt"\n',
    'include "C:\\outside.txt"\n',
    'include_path ../outside\n',
    'script_path ../outside\n',
], ids=["relative-include", "traversal-include", "absolute-include", "windows-include", "include-path", "script-path"])
def test_single_file_profile_rejects_include_and_external_paths(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prefix: str,
) -> None:
    execute = _no_exec(monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [
        _write(prefix + AFSIM_CODE), _action("validate_static"),
        _action("run_runtime"), _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert not result["validated_artifact_hash"]
    assert not execute.mock_calls


@pytest.mark.parametrize("unsafe_code", [
    AFSIM_CODE.replace("output/events.evt", "../escaped.evt"),
    AFSIM_CODE.replace("output/mission.log", "C:/escaped.log"),
    AFSIM_CODE.replace('writeln("CODEGEN_PROBE ", target.Name(), " at T=", TIME_NOW);',
                       'FileIO file = FileIO(); file.Open("../escaped.txt", "w");'),
    AFSIM_CODE.replace('writeln("CODEGEN_PROBE ", target.Name(), " at T=", TIME_NOW);',
                       'System.Execute("cmd /c whoami");'),
], ids=["event-traversal", "absolute-log", "script-file-io", "script-host-exec"])
def test_single_file_profile_rejects_host_io_not_simulation_interfaces(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unsafe_code: str,
) -> None:
    execute = _no_exec(monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [
        _write(unsafe_code), _action("validate_static"), _action("run_runtime"), _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert not result["validated_artifact_hash"]
    assert not execute.mock_calls
    assert not (tmp_path.parent / "escaped.evt").exists()
    assert not (tmp_path.parent / "escaped.txt").exists()


def test_runtime_cannot_execute_current_source_before_static_validation(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = _no_exec(monkeypatch)
    _blocked_mission(tmp_path, monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("run_runtime"), _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert not execute.mock_calls
    assert not result["runtime_artifact_hash"]


def test_patch_requires_revalidation_before_another_runtime_attempt(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    execute = _no_exec(monkeypatch)
    _blocked_mission(tmp_path, monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("validate_static"), _patch("heading 90 deg", "heading 91 deg"),
        _action("run_runtime"), _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert not execute.mock_calls
    assert not result["validated_artifact_hash"] and not result["runtime_artifact_hash"]


@pytest.mark.parametrize("ending", [_action("finish"), _action("run_runtime")], ids=["finish", "run"])
def test_no_mission_environment_never_claims_runtime_verification(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ending: dict,
) -> None:
    monkeypatch.delenv("AFSIM_MISSION_EXE", raising=False)
    execute = _no_exec(monkeypatch)
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("validate_static"), ending, _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert not execute.mock_calls
    assert result["runtime_verified"] is False and not result["runtime_artifact_hash"]


@pytest.mark.parametrize("tail", [[], [TimeoutError("model timed out")]], ids=["step-budget", "model-error"])
def test_budget_or_model_error_is_not_success_even_after_valid_static_source(
    codegen_module: Any, tmp_path: Path, tail: list,
) -> None:
    result, _ = _run(codegen_module, tmp_path, [_write(), _action("validate_static"), *tail])
    _failed(result)
    assert result["validated_artifact_hash"] == result["artifact_hash"]
    assert result["runtime_verified"] is False


def test_caller_request_hints_ir_and_acceptance_are_not_mutated(
    codegen_module: Any, tmp_path: Path,
) -> None:
    request = "  " + REQUEST + "\n"
    hints = {"duration_s": 10, "nested": {"caller_owned": [1, 2]}}
    ir_payload = _probe_ir()
    planner_module._sync_intents(ir_payload)
    ir = ScenarioIR.model_validate(ir_payload).model_dump(mode="json")
    acceptance = _acceptance()
    before = copy.deepcopy((request, hints, ir, acceptance))
    model = ScriptedModel([_write(), _action("validate_static"), _action("finish")])
    result = codegen_module.AfsimCodeReAct(model, tmp_path / "run", max_steps=3).run(
        request, hints=hints, scenario_ir=ir, acceptance=acceptance,
    )
    assert (request, hints, ir, acceptance) == before
    assert (tmp_path / "run" / "request.txt").read_bytes() == request.encode("utf-8")
    assert result["success"] is True, result
    _artifact(result, AFSIM_CODE, tmp_path)


@pytest.mark.parametrize("conflict", ["duration", "roster"])
def test_model_ir_cannot_override_explicit_caller_duration_or_acceptance(
    codegen_module: Any, tmp_path: Path, conflict: str,
) -> None:
    payload = _probe_ir()
    planner_module._sync_intents(payload)
    spec = ScenarioIR.model_validate(payload).model_dump(mode="json")
    hints = {"duration_s": 11 if conflict == "duration" else 10}
    acceptance = _acceptance()
    if conflict == "roster":
        acceptance["expected_platforms"]["red_probe"] = "blue"
    before = copy.deepcopy((hints, spec, acceptance))
    model = ScriptedModel([_write(), _action("validate_static"), _action("finish")])
    result = codegen_module.AfsimCodeReAct(model, tmp_path / "run", max_steps=3).run(
        REQUEST, hints=hints, scenario_ir=spec, acceptance=acceptance,
    )
    assert (hints, spec, acceptance) == before
    _failed(result)
    assert not result["validated_artifact_hash"], "Model-extracted IR is not authority over caller constraints"


def test_profile_accepts_speed_units_but_not_host_path_tokens(codegen_module: Any) -> None:
    code = AFSIM_CODE.replace("400 knots", "200 m/s")
    assert not codegen_module._profile_errors(code)
    assert codegen_module._profile_errors("external_table D:/outside/table.txt\n" + code)


def test_one_truncated_control_response_can_recover_within_budget(codegen_module: Any, tmp_path: Path) -> None:
    result, model = _run(codegen_module, tmp_path, [
        _write(), ("", "length"), _action("validate_static"), _action("finish"),
    ])
    assert result["success"] is True, result
    assert len(model.calls) == 4 and result["llm_calls"] == 4
    assert model.calls[2]["reasoning_effort"] == "low"
    _artifact(result, AFSIM_CODE, tmp_path)


def test_model_response_containing_api_key_is_not_persisted(codegen_module: Any, tmp_path: Path) -> None:
    secret = "test-secret-never-persist-this"
    model = ScriptedModel([_write(AFSIM_CODE + "# " + secret)])
    model.api_key = secret
    result = codegen_module.AfsimCodeReAct(model, tmp_path / "run", max_steps=1).run(REQUEST)
    _failed(result)
    assert result["llm_calls"] == 1
    assert all(secret not in path.read_text(encoding="utf-8") for path in tmp_path.rglob("*") if path.is_file())


def test_rf_ir_mounts_stock_and_scalars_cannot_be_downgraded(codegen_module: Any) -> None:
    from tests.tools.test_afsim_rf_radar import scenario_payload

    spec = ScenarioIR.model_validate(scenario_payload()).model_dump(mode="json")
    code = AfsimCompiler().compile(ScenarioIR.model_validate(spec))
    assert not codegen_module._ir_component_errors(code, spec)
    for old, new in (("quantity 2", "quantity 0"), ("power 1000 watts", "power 1 watts"),
                     ("noise_power -130 dbw", "noise_power -120 dbw")):
        assert codegen_module._ir_component_errors(code.replace(old, new), spec)


def test_formal_tool_exposes_codegen_options_but_not_a_host_executable() -> None:
    properties = NLToAfsimTool().parameters["properties"]
    assert {"ir_compile", "llm_direct", "llm_from_ir"} <= set(properties["generation_mode"]["enum"])
    for name in ("runtime_validate", "max_codegen_steps", "runtime_timeout_s", "acceptance_json"):
        assert name in properties
    assert not {"mission_exe", "executable", "exec_tool", "AFSIM_MISSION_EXE"} & properties.keys()


async def test_default_mode_preserves_existing_ir_compile_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _valid_ir()
    expected = AfsimCompiler().compile(ScenarioIR.model_validate(payload))
    model = ScriptedModel([payload])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    compile_spy = Mock()
    original = AfsimCompiler.compile

    def compile_ir(instance: AfsimCompiler, *args: Any, **kwargs: Any) -> str:
        compile_spy(instance, *args, **kwargs)
        return original(instance, *args, **kwargs)

    monkeypatch.setattr(AfsimCompiler, "compile", compile_ir)
    output = json.loads(await NLToAfsimTool().execute(
        request="预警机搜索红方雷达", output_path=str(tmp_path / "legacy"),
        audit_requirements=False, check_requirements=False, max_repair_rounds=1,
    ))
    assert output["success"] is True, output
    assert output["runtime_verified"] is False
    assert output["afsim_code"] == expected
    assert output["scenario_ir"]["scenario_id"] == payload["scenario_id"]
    assert compile_spy.call_count > 0
    assert Path(output["project"]["entry"]).name == "main.txt"
    assert (tmp_path / "legacy" / "scenario_single.txt").is_file()


async def test_direct_tool_is_model_authored_and_does_not_extract_or_compile_ir(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = _forbid_compiler(monkeypatch, codegen_module)
    plan = Mock(side_effect=AssertionError("Direct mode must not extract IR"))
    monkeypatch.setattr(ScenarioIRPlanner, "plan", plan)
    model = ScriptedModel([_write(), _action("validate_static"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    arguments = {
        "request": REQUEST, "generation_mode": "llm_direct", "output_path": str(tmp_path),
        "duration_s": 10, "runtime_validate": False, "max_codegen_steps": 3,
        "runtime_timeout_s": 7, "max_tokens": 2048,
        "acceptance_json": json.dumps(_acceptance()),
    }
    before = copy.deepcopy(arguments)
    output = json.loads(await NLToAfsimTool().execute(**arguments))
    assert arguments == before
    assert output["success"] is True, output
    assert output["scenario_ir"] is None  # The existing official output key, not a new alias.
    assert output["runtime_verified"] is False
    _artifact(output, AFSIM_CODE, tmp_path)
    assert len(model.calls) == 3
    assert all(call["max_tokens"] == 2048 for call in model.calls)
    plan.assert_not_called()
    for spy in forbidden:
        spy.assert_not_called()


async def test_from_ir_only_normalizes_validates_then_asks_model_for_code(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = _forbid_compiler(monkeypatch, codegen_module)
    plan = Mock(side_effect=AssertionError("From-IR extraction must not run the compiling planner"))
    monkeypatch.setattr(ScenarioIRPlanner, "plan", plan)
    normalize = Mock(wraps=planner_module.normalize_ir_payload)
    sync = Mock(wraps=planner_module._sync_intents)
    for owner in (planner_module, codegen_module):
        for name, spy in (("normalize_ir_payload", normalize), ("_sync_intents", sync)):
            if hasattr(owner, name):
                monkeypatch.setattr(owner, name, spy)
    payload = _probe_ir()
    payload["mission"]["assumptions_note"] = None
    payload["mission"]["platforms"][0]["initial_position"]["longitude_deg"] = 120.99
    original = copy.deepcopy(payload)
    model = ScriptedModel([payload, _write(), _action("validate_static"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    output = json.loads(await NLToAfsimTool().execute(
        request=REQUEST, generation_mode="llm_from_ir", output_path=str(tmp_path),
        duration_s=10, max_codegen_steps=3, runtime_validate=False,
        acceptance_json=json.dumps(_acceptance()),
    ))
    assert output["success"] is True, output
    source_ir = output["scenario_ir"]
    ScenarioIR.model_validate(source_ir)
    assert "assumptions_note" not in source_ir["mission"]
    assert source_ir["mission"]["platforms"][0]["initial_position"] == source_ir["platforms"][0]["position"]
    assert payload == original
    assert normalize.call_count >= 1 and sync.call_count >= 1
    assert len(model.calls) == 4, "Exactly one IR extraction, then the three model code actions"
    assert "blue_probe" in json.dumps(model.calls[1]["messages"])
    _artifact(output, AFSIM_CODE, tmp_path)
    plan.assert_not_called()
    for spy in forbidden:
        spy.assert_not_called()


@pytest.mark.parametrize("conflict", ["duration", "roster"])
async def test_from_ir_repairs_caller_contract_before_freezing_spec(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, conflict: str,
) -> None:
    forbidden = _forbid_compiler(monkeypatch, codegen_module)
    valid = _probe_ir()
    wrong = copy.deepcopy(valid)
    if conflict == "duration":
        wrong["mission"]["duration_s"] = 11
    else:
        wrong["mission"]["platforms"][1]["side"] = "blue"
        wrong["platforms"][1]["side"] = "blue"
    before = copy.deepcopy((wrong, valid))
    model = ScriptedModel([wrong, valid, _write(), _action("validate_static"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    output = json.loads(await NLToAfsimTool().execute(
        request=REQUEST, generation_mode="llm_from_ir", output_path=str(tmp_path),
        duration_s=10, max_repair_rounds=2, max_codegen_steps=3,
        acceptance_json=json.dumps(_acceptance()),
    ))
    assert output["success"] is True, output
    assert [row["ok"] for row in output["ir_stage"]["trace"]] == [False, True]
    assert (wrong, valid) == before
    assert len(model.calls) == 5
    for spy in forbidden:
        spy.assert_not_called()


async def test_from_ir_schema_failure_never_reaches_model_codegen(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    forbidden = _forbid_compiler(monkeypatch, codegen_module)
    model = ScriptedModel([{"scenario_id": "missing_required_mission"}])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    output = json.loads(await NLToAfsimTool().execute(
        request=REQUEST, generation_mode="llm_from_ir", output_path=str(tmp_path),
        max_repair_rounds=1, max_codegen_steps=3, runtime_validate=False,
    ))
    assert output["success"] is False, output
    assert not list(tmp_path.rglob("version_*/scenario.txt"))
    assert len(model.calls) == 1
    for spy in forbidden:
        spy.assert_not_called()


async def test_default_direct_tool_writes_under_cwd_without_context_restrictions(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    model = ScriptedModel([_write(), _action("validate_static"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    output = json.loads(await NLToAfsimTool().execute(
        request=REQUEST, generation_mode="llm_direct", duration_s=10, max_codegen_steps=3,
        runtime_validate=False, acceptance_json=json.dumps(_acceptance()),
    ))
    assert output["success"] is True, output
    _artifact(output, AFSIM_CODE, tmp_path)


async def test_missing_api_key_returns_failure_and_persists_diagnostic_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    output = json.loads(await NLToAfsimTool().execute(
        request=REQUEST, generation_mode="llm_direct", output_path=str(tmp_path),
        api_key="", max_codegen_steps=3,
    ))
    assert output["success"] is False, output
    assert output["runtime_verified"] is False
    assert not list(tmp_path.rglob("version_*/scenario.txt"))
    logs = [path for path in tmp_path.rglob("*") if path.is_file() and path.suffix in {".json", ".jsonl", ".log"}]
    assert logs, "API client construction failures must still leave an inspectable run log"
    diagnostics = "\n".join(path.read_text(encoding="utf-8") for path in logs)
    assert "api" in diagnostics.lower() and "key" in diagnostics.lower()


def test_runtime_uses_existing_exec_guard_without_bypass(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    _blocked_mission(tmp_path, monkeypatch)
    spawns = _no_subprocess(monkeypatch)
    exec_tool = ExecTool(working_dir=str(tmp_path), restrict_to_workspace=True, deny_patterns=[r".*"])
    guard = Mock(wraps=exec_tool._guard_command)
    monkeypatch.setattr(exec_tool, "_guard_command", guard)
    result, _ = _run(codegen_module, tmp_path, [
        _write(), _action("validate_static"), _action("run_runtime"), _action("finish"),
    ], runtime_validate=True, exec_tool=exec_tool)
    _failed(result)
    assert guard.call_count >= 1, "Never invoke mission with a raw subprocess outside ExecTool"
    assert not spawns.mock_calls, "A guard refusal must stop all host process creation"
    assert result["runtime_verified"] is False and not result["runtime_artifact_hash"]
    _artifact(result, AFSIM_CODE, tmp_path)


async def test_tool_create_enforces_workspace_on_output_before_writing(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "outside"
    config = Config().tools
    config.restrict_to_workspace = True
    ctx = ToolContext(config=config, workspace=str(workspace))
    model = ScriptedModel([_write(), _action("validate_static"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    tool = NLToAfsimTool.create(ctx)
    raw = await tool.execute(
        request=REQUEST, generation_mode="llm_direct", output_path=str(outside),
        duration_s=10, max_codegen_steps=3,
    )
    # Workspace refusal may use the established Tool error string or JSON.
    if raw.startswith("Error"):
        assert any(word in raw.lower() for word in ("workspace", "outside", "allowed", "工作区"))
    else:
        assert json.loads(raw)["success"] is False
    assert not outside.exists()


async def test_tool_create_passes_context_exec_restrictions_to_runtime(
    codegen_module: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Config().tools
    config.restrict_to_workspace = True
    config.exec.deny_patterns = [r".*"]
    _blocked_mission(tmp_path, monkeypatch)
    spawns = _no_subprocess(monkeypatch)
    ctx = ToolContext(config=config, workspace=str(tmp_path))
    real_guard = ExecTool._guard_command
    guards: list[tuple[ExecTool, str, str]] = []

    def guard(instance: ExecTool, command: str, cwd: str, **kwargs: Any) -> str | None:
        guards.append((instance, command, cwd))
        return real_guard(instance, command, cwd, **kwargs)

    monkeypatch.setattr(ExecTool, "_guard_command", guard)
    model = ScriptedModel([_write(), _action("validate_static"), _action("run_runtime"), _action("finish")])
    monkeypatch.setattr(planner_module, "_make_llm", lambda _: model)
    output = json.loads(await NLToAfsimTool.create(ctx).execute(
        request=REQUEST, generation_mode="llm_direct", output_path=str(tmp_path / "run"),
        duration_s=10, runtime_validate=True, max_codegen_steps=4, runtime_timeout_s=7,
    ))
    _failed(output)
    assert guards, "The context-configured ExecTool must perform the runtime guard"
    assert not spawns.mock_calls
    assert all(tool.restrict_to_workspace and r".*" in tool.deny_patterns for tool, _, _ in guards)
    assert all(Path(cwd).is_relative_to(tmp_path) for _, _, cwd in guards)
    assert output["runtime_verified"] is False


def test_real_mission_smoke_verifies_contract_and_source_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mission = _mission()
    module = importlib.import_module("nanobot.afsim.code_react")
    commands: list[str] = []
    real_guard = ExecTool._guard_command

    def guard(instance: ExecTool, command: str, cwd: str, **kwargs: Any) -> str | None:
        commands.append(command)
        return real_guard(instance, command, cwd, **kwargs)

    monkeypatch.setattr(ExecTool, "_guard_command", guard)
    result, model = _run(module, tmp_path, [
        _write(), _action("validate_static"), _action("run_runtime"), _action("finish"),
    ], runtime_validate=True, runtime_timeout_s=30)
    assert result["success"] is True and result["runtime_verified"] is True, result
    entry = _artifact(result, AFSIM_CODE, tmp_path)
    assert result["runtime_artifact_hash"] == result["artifact_hash"]
    assert commands and any(str(mission).replace("\\", "/") in command.replace("\\", "/") for command in commands)
    events = entry.parent / "output" / "events.evt"
    text = events.read_text(encoding="utf-8")
    assert "PLATFORM_ADDED" in text
    assert "SENSOR_TRACK_INITIATED" in text and "blue_probe" in text and "red_probe" in text
    assert len(model.calls) == 4


def test_real_mission_acceptance_cannot_be_weakened_by_model(tmp_path: Path) -> None:
    _mission()
    module = importlib.import_module("nanobot.afsim.code_react")
    acceptance = _acceptance()
    acceptance["event_assertions"][0]["minimum_count"] = 1_000_000
    before = copy.deepcopy(acceptance)
    model = ScriptedModel([
        _write(), _action("validate_static"), _action("run_runtime"),
        _action("finish", acceptance={"event_assertions": []}),
    ])
    result = module.AfsimCodeReAct(model, tmp_path / "run", runtime_validate=True, max_steps=4).run(
        REQUEST, hints={"duration_s": 10}, acceptance=acceptance,
    )
    _failed(result)
    assert acceptance == before
    _artifact(result, AFSIM_CODE, tmp_path)


@pytest.mark.parametrize("violation", [
    "missing-platform", "wrong-side", "observer-count", "event-count", "event-source", "event-target",
])
def test_real_mission_checks_every_caller_acceptance_constraint(tmp_path: Path, violation: str) -> None:
    _mission()
    module = importlib.import_module("nanobot.afsim.code_react")
    acceptance = _acceptance()
    if violation == "missing-platform":
        acceptance["expected_platforms"]["not_in_scenario"] = "blue"
    elif violation == "wrong-side":
        acceptance["expected_platforms"]["red_probe"] = "blue"
    elif violation == "observer-count":
        acceptance["minimum_observers"] = 99
    elif violation == "event-count":
        acceptance["event_assertions"][0]["minimum_count"] = 1_000_000
    elif violation == "event-source":
        acceptance["event_assertions"][0]["source_platform"] = "red_probe"
    else:
        acceptance["event_assertions"][0]["target_platform"] = "blue_probe"
    before = copy.deepcopy(acceptance)
    model = ScriptedModel([_write(), _action("validate_static"), _action("run_runtime"), _action("finish")])
    result = module.AfsimCodeReAct(model, tmp_path / "run", runtime_validate=True, max_steps=4).run(
        REQUEST, hints={"duration_s": 10}, acceptance=acceptance,
    )
    _failed(result)
    assert acceptance == before
    _artifact(result, AFSIM_CODE, tmp_path, verified=False)


def test_real_runtime_acceptance_is_invalidated_by_a_new_version(tmp_path: Path) -> None:
    _mission()
    module = importlib.import_module("nanobot.afsim.code_react")
    result, _ = _run(module, tmp_path, [
        _write(), _action("validate_static"), _action("run_runtime"),
        _patch("heading 90 deg", "heading 91 deg"), _action("validate_static"), _action("finish"),
    ], runtime_validate=True)
    _failed(result)
    assert result["runtime_verified"] is False
    assert not result["runtime_artifact_hash"], "A previous successful mission cannot accept a new source hash"
    _artifact(result, AFSIM_CODE.replace("heading 90 deg", "heading 91 deg"), tmp_path)
    events = tmp_path / "run" / "version_001" / "output" / "events.evt"
    assert "SENSOR_TRACK_INITIATED" in events.read_text(encoding="utf-8")
    assert (tmp_path / "run" / "version_001" / "scenario.txt").read_bytes() == AFSIM_CODE.encode()
