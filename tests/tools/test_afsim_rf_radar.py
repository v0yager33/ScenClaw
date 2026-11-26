"""RF radar is explicit typed data, never a renamed geometric sensor."""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from nanobot.afsim import (
    AfsimCompiler,
    ScenarioIR,
    emit_project,
    lint_afsim,
    lint_project,
    write_project,
)
from nanobot.afsim.schemas import SensorIR
from nanobot.agent.tools.nl_scenario_planner import ScenarioIRPlanner


def radar_config() -> dict:
    # Arbitrary synthetic software-test values, not real equipment performance.
    return {"frequency_hz": 3e9, "power_w": 1000, "tx_antenna_gain_db": 10,
            "rx_antenna_gain_db": 10, "noise_power_w": 1e-13}


def scenario_payload() -> dict:
    platforms = [
        {"platform_id": pid, "side": side,
         "position": {"latitude_deg": 0, "longitude_deg": lon, "altitude_m": 1000},
         "sensors": [{"instance_name": "radar", "sensor_type_id": "TEST_RF"}],
         "weapons": [{"instance_name": "test_weapon", "quantity": 2}]}
        for pid, side, lon in (("blue_probe", "blue", -30), ("red_probe", "red", -30.005))
    ]
    return {
        "scenario_id": "rf_component_probe",
        "mission": {"mission_id": "rf_probe", "name": "Synthetic RF component probe",
                    "objective": "Check real RF radar and stocked weapon interfaces",
                    "duration_s": 10,
                    "platforms": [{"platform_id": p["platform_id"], "side": p["side"],
                                   "domain": "air", "type_hint": "TEST_PROBE",
                                   "initial_position": p["position"]} for p in platforms]},
        "selected_coa": {"coa_id": "probe", "mission_id": "rf_probe", "summary": "Component test"},
        "sensors": [{"sensor_type_id": "TEST_RF", "base_type": "WSF_RADAR_SENSOR",
                     "frame_time_s": 1, "maximum_range_m": 5000, "ignore_same_side": False,
                     "radar": radar_config()}],
        "platforms": platforms,
        "engagements": [{"engagement_id": "weapon_probe", "shooter_platform": "blue_probe",
                         "target_platform": "red_probe", "weapon_name": "test_weapon",
                         "fire_time_s": 5}],
    }


def test_real_radar_requires_explicit_rf_config() -> None:
    with pytest.raises(ValidationError, match="radar"):
        SensorIR(sensor_type_id="RF", base_type="WSF_RADAR_SENSOR", maximum_range_m=5000)
    with pytest.raises(ValidationError, match="radar"):
        SensorIR(sensor_type_id="GEO", maximum_range_m=5000, radar=radar_config())


@pytest.mark.parametrize("field", ["frequency_hz", "power_w", "noise_power_w"])
def test_rf_config_rejects_nonpositive_values(field: str) -> None:
    rf = radar_config()
    rf[field] = 0
    with pytest.raises(ValidationError):
        SensorIR(sensor_type_id="RF", base_type="WSF_RADAR_SENSOR", maximum_range_m=5000, radar=rf)


def test_single_file_and_project_keep_actual_rf_blocks() -> None:
    scenario = ScenarioIR.model_validate(scenario_payload())
    code = AfsimCompiler().compile(scenario)
    files = emit_project(scenario)
    sensor = files["sensors/TEST_RF.txt"]
    assert "WSF_GEOMETRIC_SENSOR" not in code
    for text in (code, sensor):
        for line in ("transmitter", "frequency 3000000000 hz", "power 1000 watts",
                     "peak_gain 10 dB", "antenna_pattern TEST_RF_TX_GAIN", "receiver",
                     "noise_power -130 dbw", "end_transmitter", "end_receiver"):
            assert line in text
    assert "quantity 2" in code
    assert lint_afsim(code).is_valid
    assert lint_project(files).is_valid


def test_planner_repairs_missing_rf_instead_of_substituting_geometry() -> None:
    valid = scenario_payload()
    broken = json.loads(json.dumps(valid))
    del broken["sensors"][0]["radar"]

    class Model:
        def __init__(self) -> None:
            self.responses = [json.dumps(broken), json.dumps(valid)]
            self.messages: list = []

        def chat(self, messages: list, **kwargs: object) -> str:
            self.messages.append(messages)
            return self.responses.pop(0)

    model = Model()
    result = ScenarioIRPlanner(llm=model, max_repair_rounds=2).plan("Check WSF_RADAR_SENSOR and stocked weapon")
    assert result.success
    assert len(result.attempts) == 2
    assert not result.attempts[0].ok
    assert result.attempts[1].stage == "repair"
    assert "radar" in " ".join(result.attempts[0].errors)
    assert result.scenario_ir["sensors"][0]["base_type"] == "WSF_RADAR_SENSOR"


def test_rf_radar_and_stocked_weapon_run_unchanged(tmp_path: Path) -> None:
    executable = os.environ.get("AFSIM_MISSION_EXE")
    if not executable:
        pytest.skip("Set AFSIM_MISSION_EXE for the real RF component test")
    scenario = ScenarioIR.model_validate(scenario_payload())
    files = write_project(scenario, tmp_path)
    before = {rel: path.read_bytes() for rel, path in files.items()}
    process = subprocess.run([executable, "main.txt"], cwd=tmp_path, capture_output=True,
                             encoding="utf-8", errors="replace", timeout=30)
    log = process.stdout + process.stderr
    assert process.returncode == 0, log
    assert "Simulation complete" in log
    assert not re.search(r"\*{5}\s+(?:ERROR|FATAL)\b", log)
    assert before == {rel: path.read_bytes() for rel, path in files.items()}
    events = (tmp_path / "output/events.evt").read_text(encoding="utf-8")
    assert "SENSOR_TRACK_INITIATED" in events
    assert "WEAPON_FIRED" in events
    assert "WEAPON_HIT" in events
