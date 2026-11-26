"""The model-authoring backend consumes portable Skill knowledge, not local paths."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.resources import files
from pathlib import Path

import pytest
import yaml

from nanobot.afsim import code_react
from nanobot.agent.skills import SkillsLoader
from tests.tools.test_afsim_codegen import AFSIM_CODE, REQUEST, ScriptedModel, _acceptance


def _reference() -> str:
    return files("nanobot").joinpath(
        "skills", "afsim-scenario", "references", "code-authoring.md",
    ).read_text(encoding="utf-8")


def test_reference_reaches_every_model_call_and_is_audited(tmp_path):
    model = ScriptedModel([
        {"action": "write_code", "code": AFSIM_CODE},
        {"action": "validate_static"},
        {"action": "finish"},
    ])
    result = code_react.AfsimCodeReAct(model, tmp_path / "run", max_steps=3).run(
        REQUEST, {"duration_s": 10}, acceptance=_acceptance(),
    )
    assert result["success"]
    reference = _reference()
    assert all(reference in call["messages"][0]["content"] for call in model.calls)
    assert result["skill_context"] == {
        "name": "afsim-scenario", "reference": "references/code-authoring.md",
        "sha256": hashlib.sha256(reference.encode("utf-8")).hexdigest(),
    }
    assert Path(result["project"]["entry"]).read_bytes() == AFSIM_CODE.encode("utf-8")
    assert "event_pipe" in reference
    assert "end_if" in reference
    assert "weapon_effects TEST_EFFECT" not in code_react._SYSTEM


def test_reference_is_package_relative_not_current_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = code_react.AfsimCodeReAct(ScriptedModel([]), tmp_path / "run")
    assert runner.authoring_guidance == _reference()
    assert not (tmp_path / "skills").exists()


def test_changed_packaged_reference_is_loaded_without_editing_backend(tmp_path, monkeypatch):
    package = tmp_path / "relocated package"
    reference = package / "skills" / "afsim-scenario" / "references" / "code-authoring.md"
    reference.parent.mkdir(parents=True)
    reference.write_text("Version-specific portable manual note.", encoding="utf-8")
    monkeypatch.setattr(code_react, "files", lambda _name: package)
    runner = code_react.AfsimCodeReAct(ScriptedModel([]), tmp_path / "run")
    assert runner.authoring_guidance == "Version-specific portable manual note."


@pytest.mark.parametrize("content", ["", "  \n\t"])
def test_empty_packaged_reference_fails_clearly(tmp_path, monkeypatch, content):
    reference = tmp_path / "skills" / "afsim-scenario" / "references" / "code-authoring.md"
    reference.parent.mkdir(parents=True)
    reference.write_text(content, encoding="utf-8")
    monkeypatch.setattr(code_react, "files", lambda _name: tmp_path)
    with pytest.raises(ValueError, match="Skill reference is empty"):
        code_react.AfsimCodeReAct(ScriptedModel([]), tmp_path / "run")


def test_scenario_skill_metadata_and_progressive_loading(tmp_path):
    loader = SkillsLoader(tmp_path)
    metadata = loader.get_skill_metadata("afsim-scenario")
    assert metadata and metadata["name"] == "afsim-scenario"
    assert "llm_direct" in loader.load_skill("afsim-scenario")
    assert "afsim-scenario" in loader.build_skills_summary()
    assert "afsim-scenario" not in loader.get_always_skills()
    content = loader.load_skill("afsim-scenario")
    frontmatter, body = content.split("---", 2)[1:]
    assert yaml.safe_load(frontmatter)["description"]
    assert len(body.splitlines()) < 500
    assert "修复发生在 IR 层，不在文本层" not in content


@pytest.mark.skipif(not os.environ.get("AFSIM_MISSION_EXE"), reason="mission is not configured")
def test_real_mission_records_fresh_aer_without_source_edits(tmp_path):
    code = AFSIM_CODE + "\nevent_pipe\n   file output/recording.aer\n   use_preset default\nend_event_pipe\n"
    model = ScriptedModel([
        {"action": "write_code", "code": code},
        {"action": "validate_static"},
        {"action": "run_runtime"},
        {"action": "finish"},
    ])
    result = code_react.AfsimCodeReAct(
        model, tmp_path / "run", max_steps=4, runtime_validate=True,
    ).run(REQUEST, {"duration_s": 10}, acceptance=_acceptance())
    assert result["success"], result
    assert result["runtime_verified"]
    entry = Path(result["project"]["entry"])
    assert entry.read_bytes() == code.encode("utf-8")
    assert (entry.parent / "output" / "recording.aer").stat().st_size > 0
    assert result["artifact_hash"] == result["runtime_artifact_hash"]


def test_runtime_milestones_survive_recent_observation_window(tmp_path, monkeypatch):
    # Offline state-machine test; this is not a real runtime-success claim.
    model = ScriptedModel([
        {"action": "write_code", "code": AFSIM_CODE},
        {"action": "validate_static"},
        {"action": "run_runtime"},
        *[{"action": "validate_static"} for _ in range(7)],
        {"action": "finish"},
    ])
    runner = code_react.AfsimCodeReAct(
        model, tmp_path / "run", max_steps=11, runtime_validate=True,
    )
    monkeypatch.setattr(runner, "_runtime", lambda *_args: {
        "ok": False, "exit_code": 1, "simulation_complete": False,
        "faults": ["observed parser failure"], "acceptance_errors": [],
    })
    result = runner.run(REQUEST, {"duration_s": 10}, acceptance=_acceptance())
    assert not result["success"]
    state = json.loads(model.calls[-1]["messages"][1]["content"])["state"]
    assert all(row["action"] != "run_runtime" for row in state["recent_observations"])
    assert state["runtime_attempts"] == [{
        "step": 3, "version": 1, "exit_code": 1, "simulation_complete": False,
        "faults": ["observed parser failure"],
    }]


def test_current_validation_status_is_explicit_after_patch(tmp_path):
    model = ScriptedModel([
        {"action": "write_code", "code": AFSIM_CODE},
        {"action": "validate_static"},
        {"action": "patch_code", "replacements": [{
            "old": "# Handwritten codegen geometry probe; never emitted by AfsimCompiler.",
            "new": "# Changed annotation; unchanged requested scenario.",
        }]},
        {"action": "validate_static"},
        {"action": "finish"},
    ])
    result = code_react.AfsimCodeReAct(model, tmp_path / "run", max_steps=5).run(
        REQUEST, {"duration_s": 10}, acceptance=_acceptance(),
    )
    assert result["success"]
    states = [json.loads(call["messages"][1]["content"])["state"] for call in model.calls]
    assert [state["static_validation_required"] for state in states] == [True, True, False, True, False]
    assert all(state["runtime_attempts"] == [] for state in states)
