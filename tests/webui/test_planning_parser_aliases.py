"""Real shared parser and embedded prepare; synthetic civilian plans, no provider calls."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from nanobot.config.schema import PlanningConfig
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_embedded import EmbeddedPlanningClient, planner_modules
from nanobot.webui.planning_store import digest

NAMES = ("信息亭A (kiosk_a)", "信息亭B (kiosk_b)")
HEADERS = (
    "阶段1: 准备 *(就绪后→)* *(完成准备)*",
    "阶段2: 展示 *(展示完成后→)* *(展示信息)*",
)


def plan(*, names=NAMES, headers=HEADERS, achieved_by=None, decision="阶段2"):
    references = names if achieved_by is None else achieved_by
    return f"""# COA方案：普通双neutral信息亭

## 一、方案概述
仅有两个neutral信息亭，完成准备和展示；每个单元格仅一个行动，不扩充任务范围。

## 二、COA矩阵
| 单元 / 职能 | {headers[0]} | {headers[1]} |
| --- | --- | --- |
| {names[0]} *(展示)* | 1. 确认A就绪 | 1. 展示A信息 |
| {names[1]}<br>*(展示)* | 1. 确认B就绪 | 1. 展示B信息 |

## 三、效果链
| 效果ID | 效果描述 | 衡量指标 | 达成单元 |
| --- | --- | --- | --- |
| E1 | A信息可见 | 展示完成 | {references[0]} |
| E2 | B信息可见 | 展示完成 | {references[1]} |

## 四、决策点
| 决策点ID | 所属阶段 | 触发条件 | 选项 |
| --- | --- | --- | --- |
| DP1 | {decision} | 信息可见 | 若 完成 则 结束 |

## 五、关键风险
| 风险类别 | 风险描述 | 缓解措施 |
| --- | --- | --- |
| 展示 | 信息缺失 | 核对信息 |
"""


@pytest.fixture
async def service(tmp_path, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("prepare must not load configuration or construct a provider")

    monkeypatch.setattr("nanobot.config.loader.load_config", forbidden)
    monkeypatch.setattr("nanobot.webui.planning_embedded.load_config", forbidden)
    monkeypatch.setattr("nanobot.providers.factory.make_provider", forbidden)
    client = EmbeddedPlanningClient(
        PlanningConfig(), workspace_path=tmp_path,
        config_loader=forbidden, provider_factory=forbidden,
    )
    try:
        yield client
    finally:
        await client.close()


@pytest.mark.parametrize("references", [
    NAMES,
    ("kiosk_a", "kiosk_b"),
    ("(kiosk_a)", "(kiosk_b)"),
    ("信息亭A", "信息亭B"),
    ("信息亭A (kiosk_a); kiosk_b", "Unit_2"),
])
async def test_template_stage_and_unique_unit_aliases_keep_original_ids(service, references):
    markdown = plan(achieved_by=references)
    prepared = await service.prepare(markdown)
    coa = prepared["coa"]
    assert prepared["markdown"] == prepared["snapshot_markdown"] == markdown
    assert prepared["content_hash"] == prepared["snapshot_hash"] == digest(markdown)
    assert [unit["unit_id"] for unit in coa["units"]] == ["Unit_1", "Unit_2"]
    assert [unit["name"] for unit in coa["units"]] == list(NAMES)
    assert [unit["role"] for unit in coa["units"]] == ["展示", "展示"]
    assert [phase["name"] for phase in coa["phases"]] == ["准备", "展示"]
    first_refs = ["Unit_1", "Unit_2"] if ";" in references[0] else ["Unit_1"]
    assert [effect["achieved_by"] for effect in coa["effects_chain"]] == [
        first_refs, ["Unit_2"],
    ]
    assert coa["decision_points"][0]["phase_id"] == "Phase_2"
    assert [task["id"] for task in prepared["tasks"]] == [
        "Phase_1:Unit_1:0", "Phase_2:Unit_1:0",
        "Phase_1:Unit_2:0", "Phase_2:Unit_2:0",
    ]
    assert len(coa["phases"]) == len(coa["units"]) == 2
    assert all(len(cell["actions"]) == 1 for cell in coa["matrix"])


async def test_canonical_references_and_selected_snapshot_are_unchanged(service):
    alias_text = plan()
    canonical_text = plan(achieved_by=("Unit_1", "Unit_2"), decision="Phase_2")
    alias = await service.prepare(alias_text)
    canonical = await service.prepare(canonical_text)
    assert alias["tasks"] == canonical["tasks"]
    for field in ("phases", "units", "matrix", "effects_chain", "decision_points"):
        assert alias["coa"][field] == canonical["coa"][field]
    assert canonical["markdown"] == canonical["snapshot_markdown"] == canonical_text
    selected_id = "Phase_2:Unit_1:0"
    selected = await service.prepare(alias_text, [selected_id])
    assert selected["markdown"] == alias_text
    assert selected["coa"] == alias["coa"] and selected["tasks"] == alias["tasks"]
    assert selected["selected_task_ids"] == [selected_id]
    assert selected["snapshot_hash"] == digest(selected["snapshot_markdown"])
    snapshot = await service.prepare(selected["snapshot_markdown"])
    assert [task["id"] for task in snapshot["tasks"]] == [selected_id]
    assert snapshot["coa"]["units"] == alias["coa"]["units"]
    assert snapshot["coa"]["phases"] == alias["coa"]["phases"]


async def test_canonical_ids_take_precedence_over_colliding_name_aliases(service):
    names = ("Unit_2", NAMES[1])
    headers = ("阶段1: Phase_2", HEADERS[1])
    prepared = await service.prepare(plan(
        names=names, headers=headers, achieved_by=("Unit_2", "kiosk_b"), decision="Phase_2",
    ))
    assert [unit["name"] for unit in prepared["coa"]["units"]] == list(names)
    assert [unit["unit_id"] for unit in prepared["coa"]["units"]] == ["Unit_1", "Unit_2"]
    assert prepared["coa"]["effects_chain"][0]["achieved_by"] == ["Unit_2"]
    assert prepared["coa"]["decision_points"][0]["phase_id"] == "Phase_2"
    assert prepared["coa"]["phases"][0]["name"] == "Phase_2"


@pytest.mark.parametrize("names,references,ids", [
    (("信息亭A（kiosk_a）", "信息亭B（kiosk_b）"), ("（kiosk_a）", "kiosk_b"),
     ("Unit_1", "Unit_2")),
    (("信息亭A (Kiosk-A)", "信息亭B (Kiosk-B)"), ("Kiosk-A", "(Kiosk-B)"),
     ("Kiosk_A", "Kiosk_B")),
    (("信息亭A (Kiosk/A)", "信息亭B (Kiosk/B)"), ("(Kiosk/A)", "Kiosk/B"),
     ("Kiosk_A", "Kiosk_B")),
    (("kiosk_a", "kiosk_b"), ("kiosk_a", "kiosk_b"), ("Unit_1", "Unit_2")),
    (("信息亭A (kiosk_a) *（展示）*", "信息亭B (kiosk_b) *（展示）*"),
     ("信息亭A (kiosk_a)", "kiosk_b"), ("Unit_1", "Unit_2")),
])
async def test_bracket_aliases_do_not_change_legacy_unit_id_generation(
    service, names, references, ids,
):
    prepared = await service.prepare(plan(names=names, achieved_by=references))
    assert [unit["unit_id"] for unit in prepared["coa"]["units"]] == list(ids)
    assert [unit["name"] for unit in prepared["coa"]["units"]] == list(names)
    assert [effect["achieved_by"] for effect in prepared["coa"]["effects_chain"]] == [
        [ids[0]], [ids[1]],
    ]
    canonical = await service.prepare(plan(names=names, achieved_by=ids, decision="Phase_2"))
    assert prepared["tasks"] == canonical["tasks"]


@pytest.mark.parametrize("reference,expected", [
    ("阶段2", "Phase_1"), ("阶段9", "Phase_2"), ("阶段  9", "Phase_2"),
    ("准备", "Phase_1"), ("展示", "Phase_2"), ("Phase_2", "Phase_2"),
])
@pytest.mark.parametrize("bold", [False, True])
async def test_nonconsecutive_stage_labels_follow_actual_columns(service, reference, expected, bold):
    headers = (HEADERS[0].replace("阶段1", "阶段 2"), HEADERS[1].replace("阶段2", "阶段9"))
    if bold:
        headers = tuple("**" + header.replace(" *(", "** *(", 1) for header in headers)
    prepared = await service.prepare(plan(headers=headers, decision=reference))
    assert [phase["phase_id"] for phase in prepared["coa"]["phases"]] == ["Phase_1", "Phase_2"]
    assert prepared["coa"]["decision_points"][0]["phase_id"] == expected
    assert prepared["tasks"][0]["id"] == "Phase_1:Unit_1:0"


@pytest.mark.parametrize("overrides", [
    {"names": ("PRIVATE_ALIAS", "PRIVATE_ALIAS"), "achieved_by": ("PRIVATE_ALIAS", "Unit_2")},
    {"names": ("PRIVATE_ALIAS (kiosk_a)", "PRIVATE_ALIAS (kiosk_b)"),
     "achieved_by": ("PRIVATE_ALIAS", "Unit_2")},
    {"names": ("信息亭A (PRIVATE_ALIAS)", "信息亭B (PRIVATE_ALIAS)"),
     "achieved_by": ("PRIVATE_ALIAS", "Unit_2")},
    {"names": ("信息亭A (PRIVATE_ALIAS)", "信息亭B (PRIVATE_ALIAS)"),
     "achieved_by": ("(PRIVATE_ALIAS)", "Unit_2")},
    {"names": ("PRIVATE_ALIAS (Kiosk-A)", "PRIVATE_ALIAS (Kiosk-A)"),
     "achieved_by": ("PRIVATE_ALIAS (Kiosk-A)", "Kiosk_A")},
    {"headers": ("阶段7: 准备", "阶段7: 展示"), "decision": "阶段7"},
    {"headers": ("阶段1: PRIVATE_ALIAS", "阶段2: PRIVATE_ALIAS"), "decision": "PRIVATE_ALIAS"},
])
async def test_ambiguous_referenced_aliases_raise_static_value_error(service, overrides):
    markdown = plan(**overrides)
    parser = planner_modules().COATableParser()
    with pytest.raises(ValueError) as direct:
        parser.parse(markdown)
    assert str(direct.value) == "Ambiguous COA reference alias"
    assert "PRIVATE_ALIAS" not in str(direct.value)
    with pytest.raises(PlanningClientError) as embedded:
        await service.prepare(markdown)
    assert embedded.value.code == "unparseable_plan"
    assert "PRIVATE_ALIAS" not in str(embedded.value)
    # A failed parse must not poison the next call on the same parser.
    assert parser.parse(plan()).decision_points[0].phase_id == "Phase_2"
    assert vars(parser) == {}


async def test_unused_shared_label_is_not_renamed_or_expanded(service):
    names = ("信息亭 (kiosk_a)", "信息亭 (kiosk_b)")
    prepared = await service.prepare(plan(names=names, achieved_by=("kiosk_a", "kiosk_b")))
    assert [unit["name"] for unit in prepared["coa"]["units"]] == list(names)
    assert [unit["unit_id"] for unit in prepared["coa"]["units"]] == ["Unit_1", "Unit_2"]
    assert len(prepared["tasks"]) == 4


async def test_duplicate_model_ids_remain_for_existing_strict_rejection(service):
    names = ("信息亭A (Kiosk-A)", "信息亭B (Kiosk-A)")
    markdown = plan(names=names, achieved_by=("Kiosk_A", "Kiosk_A"))
    parsed = planner_modules().COATableParser().parse(markdown)
    assert [unit.unit_id for unit in parsed.units] == ["Kiosk_A", "Kiosk_A"]
    assert [unit.name for unit in parsed.units] == list(names)
    with pytest.raises(PlanningClientError) as error:
        await service.prepare(markdown)
    assert error.value.code == "invalid_references"


@pytest.mark.parametrize("overrides,unknown,kind", [
    ({"achieved_by": ("UNKNOWN_UNIT", "Unit_2")}, "UNKNOWN_UNIT", "unit"),
    ({"decision": "UNKNOWN_PHASE"}, "UNKNOWN_PHASE", "phase"),
    ({"decision": "阶段  99"}, "阶段  99", "phase"),
    ({"headers": ("阶段2: 准备", "阶段9: 展示"), "decision": "阶段1"}, "阶段1", "phase"),
])
async def test_unknown_references_are_preserved_and_strictly_rejected(
    service, overrides, unknown, kind,
):
    markdown = plan(**overrides)
    parsed = planner_modules().COATableParser().parse(markdown)
    if kind == "unit":
        assert parsed.effects_chain[0].achieved_by == [unknown]
    else:
        assert parsed.decision_points[0].phase_id == unknown
    with pytest.raises(PlanningClientError) as error:
        await service.prepare(markdown)
    assert error.value.code == "invalid_references"
    assert unknown not in str(error.value)


async def test_same_parser_has_no_alias_leakage_between_prepare_calls_or_threads(service, monkeypatch):
    module = planner_modules()
    parser = module.COATableParser()
    monkeypatch.setattr(module, "COATableParser", lambda: parser)
    north = plan(names=("信息亭A (north_a)", "信息亭B (north_b)"),
                 achieved_by=("north_a", "north_b"))
    south_args = {"names": ("信息亭A (south_a)", "信息亭B (south_b)"),
                  "headers": ("阶段7: 准备", "阶段9: 展示"),
                  "achieved_by": ("south_a", "south_b"), "decision": "阶段7"}
    south = plan(**south_args)
    foreign_unit = plan(**{**south_args, "achieved_by": ("north_a", "south_b")})
    foreign_phase = plan(**{**south_args, "decision": "阶段2"})
    first = await service.prepare(north)
    second = await service.prepare(south)
    assert first["coa"]["decision_points"][0]["phase_id"] == "Phase_2"
    assert second["coa"]["decision_points"][0]["phase_id"] == "Phase_1"
    for markdown in (foreign_unit, foreign_phase):
        with pytest.raises(PlanningClientError) as error:
            await service.prepare(markdown)
        assert error.value.code == "invalid_references"

    def prepare_in_thread(markdown):
        return asyncio.run(service.prepare(markdown))

    texts = [north, south, foreign_unit, foreign_phase] * 8
    results = await asyncio.gather(
        *(asyncio.to_thread(prepare_in_thread, text) for text in texts), return_exceptions=True,
    )
    for index, result in enumerate(results):
        if index % 4 >= 2:
            assert isinstance(result, PlanningClientError) and result.code == "invalid_references"
        else:
            assert result["coa"]["decision_points"][0]["phase_id"] == (
                "Phase_2" if index % 4 == 0 else "Phase_1"
            )
            assert result["coa"]["effects_chain"][0]["achieved_by"] == ["Unit_1"]
    assert vars(parser) == {}


async def test_planner_prompts_prioritize_explicit_counts_and_scope(service):
    from task_planning.src.missionorch.core.agent_impl import PlannerAgent

    class Model:
        async def chat(self, messages, temperature=None):
            self.messages = messages
            return plan()

    model = Model()
    root = Path(__file__).resolve().parents[2] / "task_planning"
    config = {"agents": {"planner": {
        "model_id": "test-only", "use_rag": False,
        "prompt_file": "src/missionorch/prompts/planner.txt",
    }}}
    agent = PlannerAgent(str(root / "config/agents.yaml"), config=config, model=model)
    mission = "普通双neutral信息亭，仅kiosk_a和kiosk_b、两个阶段，每格一个行动，不扩充范围。"
    markdown = await agent.generate_coa(mission)
    system, user = [message["content"] for message in model.messages]
    assert mission in user
    assert "用户显式数量与任务范围优先" in user
    assert "用户显式指定的单元、阶段、行动数量及任务范围优先" in system
    for prompt in (system, user):
        assert "未指定数量时才默认至少3个作战单元" in prompt
        assert "未指定数量时才默认每个单元格至少2个行动描述" in prompt
        assert "不得为" in prompt and "扩充任务范围" in prompt
    prepared = await service.prepare(markdown)
    assert len(prepared["coa"]["units"]) == len(prepared["coa"]["phases"]) == 2
    assert len(prepared["tasks"]) == 4
