"""经典 COA→AFSIM 生成器 (ScenarioGenerator) 的真机可运行性回归。

以下写法都曾由生成器输出, 静态校验 100 分, 但 mission.exe 2.9.0 解析/初始化即失败
或行为错误:

- ``thread_count 4``                         -> FATAL Unknown command
- ``sensor link16_comm WSF_COMM_TRANSCEIVER``  -> Unknown sensor; frequency /
  maximum_range 也不是 comm 命令
- ``receive_only`` / ``transmit_only``        -> Unknown command
- ESM 无频段                                  -> No frequency bands defined
- ``script_variables ROUTE.Append("r")``      -> 不是 AFSIM 接口, 平台原地不动
- 航路不从初始位置开始                         -> 平台直接出现在第一航路点
- 没有 event_output                           -> 跑通也无法核对行为

设置 AFSIM_MISSION_EXE 为 mission.exe 的绝对路径可启用组件初始化实机测试；
未设置时仍运行静态回归。
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from nanobot.agent.tools.afsim_generator_tool import AFSIMGenerateTool, ScenarioGenerator
from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator

BASE = "<BASE:B-Main>"
WP = "<WAYPOINT:WP-1>"
TGT = "<TARGET:T-1>"


def _generator() -> ScenarioGenerator:
    coa = {
        "entities": [
            {"unit_id": "B_AWACS", "platform_code": "KJ-500", "quantity": "1",
             "callsign": "eye", "side": "BLUE", "base": BASE},
            {"unit_id": "B_EW", "platform_code": "J-16D", "quantity": "1",
             "callsign": "ghost", "side": "BLUE", "base": BASE},
            {"unit_id": "R_EW", "platform_code": "LR_RADAR", "quantity": "1",
             "callsign": "red-ew", "side": "RED", "base": TGT},
        ],
        "matrix": [
            {"unit_id": "B_AWACS", "phase_id": "P1", "actions": [f"MOVE_TO {WP}"]},
            {"unit_id": "B_EW", "phase_id": "P1", "actions": [f"INGRESS {WP}"]},
        ],
        "geo_refs": [],
    }
    coords = {"resolved": [
        {"ref_id": BASE, "afsim_coord": "26:00:00n 119:30:00e"},
        {"ref_id": WP, "afsim_coord": "27:00:00n 120:30:00e"},
        {"ref_id": TGT, "afsim_coord": "27:30:00n 122:30:00e"},
    ]}
    matches = {"platform_groups": [
        {"platform_code": "KJ-500", "afsim_type_name": "KJ_500_TYPE",
         "mover": "WSF_AIR_MOVER", "category": "awacs", "entities": ["B_AWACS"]},
        {"platform_code": "J-16D", "afsim_type_name": "J_16D_TYPE",
         "mover": "WSF_AIR_MOVER", "category": "ew", "entities": ["B_EW"]},
        {"platform_code": "LR_RADAR", "afsim_type_name": "LR_RADAR_TYPE",
         "mover": "WSF_GROUND_MOVER", "category": "early_warning", "entities": ["R_EW"]},
    ]}
    return ScenarioGenerator(coa, coords, matches)


def _code() -> str:
    return _generator().generate("probe", 600)


def test_no_invalid_global_commands() -> None:
    code = _code()
    assert "thread_count" not in code


def test_comm_device_is_comm_block_with_valid_commands_only() -> None:
    code = _code()
    assert "sensor link16_comm" not in code
    assert "comm link16_comm WSF_COMM_TRANSCEIVER" in code
    comm = code.split("comm link16_comm WSF_COMM_TRANSCEIVER", 1)[1].split("end_comm", 1)[0]
    assert "network_name link16" in comm
    assert "frequency" not in comm
    assert "maximum_range" not in comm


def test_sensor_params_are_afsim_commands() -> None:
    code = _code()
    assert "receive_only" not in code
    assert "transmit_only" not in code


def test_esm_sensor_declares_frequency_band_in_mode() -> None:
    code = _code()
    esm = code.split("sensor esm_sensor WSF_ESM_SENSOR", 1)[1].split("end_sensor", 1)[0]
    assert "mode_template" in esm
    assert "frequency_band" in esm
    # mode_template 之前不能有隐式 mode 命令
    before_template = esm.split("mode_template", 1)[0]
    assert "frame_time" not in before_template
    assert "maximum_range" not in before_template


def test_routes_are_inline_and_start_at_initial_position() -> None:
    code = _code()
    assert "ROUTE.Append" not in code
    assert "script_variables" not in code
    platform = code.split("platform ghost J_16D_TYPE", 1)[1].split("end_platform", 1)[0]
    route = platform.split("   route\n", 1)[1].split("end_route", 1)[0]
    waypoints = [line.strip() for line in route.splitlines() if line.strip()]
    assert waypoints[0].startswith("position 26:00:00n 119:30:00e")
    assert waypoints[1].startswith("position 27:00:00n 120:30:00e")


@pytest.mark.parametrize(("declared", "matrix_ids", "expected"), [
    pytest.param(["sample", "finish"], ["finish", "sample"], [1, 0],
                 id="declared-names-override-matrix-order"),
    pytest.param(["Phase_10", "Phase_2", "Phase_1"],
                 ["Phase_1", "Phase_2", "Phase_10"], [2, 1, 0],
                 id="declared-order-overrides-numeric-order"),
    pytest.param(None, ["sample", "finish"], [0, 1],
                 id="legacy-names-keep-source-order"),
    pytest.param(None, ["P10", "P2", "P1", "P11", "P3"], [2, 1, 4, 0, 3],
                 id="legacy-numbered-phases-use-numeric-order"),
    pytest.param(None, ["Phase_10", "Phase_2", "Phase_1"], [2, 1, 0],
                 id="legacy-parser-ids-use-numeric-order"),
    pytest.param(["sample", "finish"], ["finish", "sample", "sample"], [1, 2, 0],
                 id="same-phase-action-order-is-stable"),
    pytest.param(None, ["P01_SAMPLE", "P02_FINISH"], [0, 1],
                 id="legacy-padded-named-phases-remain-compatible"),
])
def test_route_phase_order_preserves_source_contract(
    declared: list[str] | None, matrix_ids: list[str], expected: list[int],
) -> None:
    generator = _generator()
    generator.coa_data["entities"] = generator.coa_data["entities"][:1]
    if declared is not None:
        generator.coa_data["phases"] = [{"phase_id": pid} for pid in declared]
    generator.coa_data["matrix"] = [
        {"unit_id": "B_AWACS", "phase_id": pid,
         "actions": [f"MOVE_TO <WAYPOINT:order_{idx}>"]}
        for idx, pid in enumerate(matrix_ids)
    ]
    coords = [f"0:00:{idx + 1:02d}n 30:00:00w" for idx in range(len(matrix_ids))]
    generator.coord_map.update({f"<WAYPOINT:order_{idx}>": coord
                                for idx, coord in enumerate(coords)})
    before = json.dumps(generator.coa_data, sort_keys=True)
    generator.generate("phase_order", 60)
    assert [point["coord"] for point in generator._route_points_by_unit["B_AWACS"]] == [
        "26:00:00n 119:30:00e", *(coords[idx] for idx in expected),
    ]
    assert json.dumps(generator.coa_data, sort_keys=True) == before
    if declared is None and len(set(matrix_ids)) > 1 and not all(
        re.fullmatch(r"(?:P|Phase_)\d+", pid) for pid in matrix_ids
    ):
        assert any("首次出现顺序" in warning for warning in generator.warnings)


def test_legacy_named_phase_order_is_global_across_entities() -> None:
    generator = _generator()
    generator.coa_data["matrix"] = [
        {"unit_id": "B_AWACS", "phase_id": "sample", "actions": [f"MOVE_TO {WP}"]},
        {"unit_id": "B_AWACS", "phase_id": "finish", "actions": [f"MOVE_TO {TGT}"]},
        {"unit_id": "B_EW", "phase_id": "finish", "actions": [f"MOVE_TO {TGT}"]},
        {"unit_id": "B_EW", "phase_id": "sample", "actions": [f"MOVE_TO {WP}"]},
    ]
    generator.generate("global_order", 60)
    for unit_id in ("B_AWACS", "B_EW"):
        assert [point["coord"] for point in generator._route_points_by_unit[unit_id]] == [
            "26:00:00n 119:30:00e", "27:00:00n 120:30:00e", "27:30:00n 122:30:00e",
        ]


@pytest.mark.parametrize("phases", [
    [{"phase_id": "sample"}, {"phase_id": "sample"}],
    [{"phase_id": ""}],
    [{"name": "sample"}],
    [{"phase_id": "finish"}],
])
def test_declared_phase_order_rejects_ambiguous_or_unknown_ids(phases: list[dict]) -> None:
    generator = _generator()
    generator.coa_data["phases"] = phases
    generator.coa_data["matrix"] = [
        {"unit_id": "B_AWACS", "phase_id": "sample", "actions": [f"MOVE_TO {WP}"]},
    ]
    with pytest.raises(ValueError, match="phase_id"):
        generator.generate("invalid_phases", 60)


def test_event_output_enabled() -> None:
    code = _code()
    assert "event_output" in code
    for event in ("SENSOR_TRACK_INITIATED", "WEAPON_FIRED", "WEAPON_HIT", "PLATFORM_BROKEN"):
        assert f"enable {event}" in code


def test_generated_code_passes_validator() -> None:
    result = ScenarioValidator(_code()).validate_all()
    assert result.errors == 0, [(i.rule_id, i.line_number, i.description) for i in result.issues]


@pytest.mark.parametrize("base_type", ["WSF_EXPLICIT_WEAPON", "WSF_IMPLICIT_WEAPON"])
def test_validator_recognizes_declared_weapon_bases(base_type: str) -> None:
    code = (
        f"weapon EMPTY_MOUNT {base_type} # component definition\nend_weapon\n"
        "platform_type PROBE WSF_PLATFORM\n"
        "   weapon empty_mount EMPTY_MOUNT\n      quantity 0\n   end_weapon\n"
        "end_platform_type\nend_time 60 sec\n"
    )
    assert not [i for i in ScenarioValidator(code).validate_all().issues if i.rule_id == "SEM_002"]
    missing = code.replace(f"weapon EMPTY_MOUNT {base_type} # component definition\nend_weapon\n", "")
    hits = [i for i in ScenarioValidator(missing).validate_all().issues if i.rule_id == "SEM_002"]
    assert len(hits) == 1
    assert "EMPTY_MOUNT" in hits[0].description


def test_validator_flags_known_runtime_failures() -> None:
    bad = (
        "platform_type X WSF_PLATFORM\n"
        "   sensor c WSF_COMM_TRANSCEIVER\n   end_sensor\n"
        "end_platform_type\nthread_count 4\nend_time 10 sec\n"
    )
    hits = [i for i in ScenarioValidator(bad).validate_all().issues if i.rule_id == "SYN_010"]
    assert len(hits) == 2


@pytest.mark.parametrize(("radar_type", "initializes"), [
    pytest.param("WSF_GEOMETRIC_SENSOR", True, id="geometric-radar-and-empty-mount"),
    pytest.param("WSF_RADAR_SENSOR", False, id="rf-radar-without-required-config"),
])
async def test_generated_components_initialize_in_mission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, radar_type: str, initializes: bool,
) -> None:
    executable = os.environ.get("AFSIM_MISSION_EXE")
    if not executable:
        pytest.skip("设置 AFSIM_MISSION_EXE 以启用 AFSIM 实机测试")
    mission = Path(executable)
    if not mission.is_absolute() or not mission.is_file():
        pytest.fail(f"AFSIM_MISSION_EXE 必须是存在的可执行文件绝对路径：{mission}")

    # 只替换组件数据源：实际挂载、雷达块、平台和航路仍由生产生成器渲染。
    # 零库存占位不含目标、效果模型或开火脚本，不覆盖真实型号的定义生成。
    monkeypatch.setattr(ScenarioGenerator, "_get_mapping_for_code", lambda self, code: {
        "default_sensors": [{
            "name": "test_radar", "type": radar_type,
            "params": {"frame_time": "1 sec", "reports_location": True},
        }],
    })
    monkeypatch.setattr(ScenarioGenerator, "_generate_weapon_types", lambda self: (
        "weapon EMPTY_MOUNT WSF_IMPLICIT_WEAPON\nend_weapon\n"
    ))
    monkeypatch.setattr(
        ScenarioGenerator, "_collect_group_weapons", lambda self, group: {"empty_mount": 0},
    )

    dep = "<BASE:Start>"
    wp = "<WAYPOINT:Middle>"
    end = "<WAYPOINT:End>"
    departure = "10:00:00n 140:00:00w"
    waypoint = "10:03:00n 140:00:00w"
    final_waypoint = "10:06:00n 140:00:00w"
    data = await AFSIMGenerateTool().execute(
        coa_data_json=json.dumps({
            "entities": [{
                "unit_id": "probe", "platform_code": "SYNTHETIC_AIR",
                "callsign": "component_probe", "base": dep,
            }],
            "phases": [{"phase_id": "sample"}, {"phase_id": "finish"}],
            # 故意打乱 matrix，并使用原来会被字母排序颠倒的名称。
            "matrix": [
                {"unit_id": "probe", "phase_id": "finish", "actions": [f"MOVE_TO {end}"]},
                {"unit_id": "probe", "phase_id": "sample", "actions": [f"MOVE_TO {wp}"]},
            ],
            "geo_refs": [],
        }),
        coords_json=json.dumps({"resolved": [
            {"ref_id": dep, "afsim_coord": departure},
            {"ref_id": wp, "afsim_coord": waypoint},
            {"ref_id": end, "afsim_coord": final_waypoint},
        ]}),
        matches_json=json.dumps({"platform_groups": [{
            "platform_code": "SYNTHETIC_AIR", "afsim_type_name": "COMPONENT_PROBE",
            "mover": "WSF_AIR_MOVER", "entities": ["probe"],
        }]}),
        scenario_name="component_init",
        end_time_sec=60,
    )
    try:
        generated = json.loads(data)
    except json.JSONDecodeError:
        pytest.fail(f"生成工具未返回 JSON：{data}")
    assert generated["stats"]["platform_instances"] == 1
    assert generated["stats"]["sensors"] == 1
    text = generated["scenario_code"]
    assert f"   sensor test_radar {radar_type}\n" in text
    assert "   weapon empty_mount EMPTY_MOUNT\n      quantity 0\n   end_weapon\n" in text
    route = re.search(r"^ +route\n(.*?)^ +end_route$", text, re.M | re.S)
    assert route is not None
    assert [line.strip().split(" altitude ", 1)[0] for line in route[1].splitlines()] == [
        f"position {departure}", f"position {waypoint}", f"position {final_waypoint}",
    ]

    output = tmp_path / "output"
    output.mkdir()
    scenario = tmp_path / "component_init.txt"
    scenario.write_text(text, encoding="utf-8")
    run = subprocess.run(
        [str(mission), scenario.name],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    log_lines = {line.strip() for line in run.stdout.splitlines()}
    assert "Loading simulation input complete." in log_lines, run.stdout
    if not initializes:
        # 保留真实雷达类型的负例：输入能解析，不代表组件能初始化。
        assert run.returncode != 0, run.stdout
        assert "Component: test_radar" in log_lines, run.stdout
        assert "Simulation complete" not in log_lines, run.stdout
        return

    assert run.returncode == 0, run.stdout
    assert "Initializing simulation complete." in log_lines, run.stdout
    assert "Simulation complete" in log_lines, run.stdout
    assert not re.search(r"\*{5}\s+(?:ERROR|FATAL)\b", run.stdout), run.stdout
    assert (output / "component_init.log").is_file()
