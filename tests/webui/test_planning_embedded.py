"""Real parser/orchestrator with fake provider; no external credentials or model calls."""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from nanobot.config.schema import Config, PlanningConfig
from nanobot.providers.base import LLMResponse
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_embedded import (
    EmbeddedPlanningClient,
    check_embedded,
    planner_modules,
    resolved_provider_config,
)
from nanobot.webui.planning_store import PlanningStore, digest
from nanobot.webui.planning_ws import PlanningGateway
from nanobot.webui.settings_api import (
    WebUISettingsError,
    check_planning_settings,
    planning_settings_payload,
    update_planning_settings,
)

TABLE = """# COA方案：社区图书馆搬迁

## 一、方案概述
普通民用任务：根据物资到位、验收完成等事件组织图书馆搬迁。

## 二、COA矩阵
| 单元 / 职能 | 阶段1: 准备 *(清点完成→)* *(清点图书)* | 阶段2: 搬迁 *(到货完成→)* *(搬运图书)* | 阶段3: 验收 *(验收完成→)* *(开放阅览)* |
| --- | --- | --- | --- |
| 清点组 (Inventory) *(清点)* | 1. 登记图书<br>2. 核对清单 | 1. 跟踪清单<br>2. 更新登记 | 1. 确认数量<br>2. 提交记录 |
| 搬运组 (Transport) *(搬运)* | 1. 准备纸箱<br>2. 检查车辆 | 1. 装箱运输<br>2. 签收纸箱 | 1. 回收纸箱<br>2. 清理通道 |
| 验收组 (Review) *(验收)* | 1. 准备检查表<br>2. 确认场地 | 1. 接收清单<br>2. 检查场地 | 1. 验收图书<br>2. 开放阅览 |

## 三、效果链
| 效果ID | 效果描述 | 衡量指标 | 达成单元 |
| --- | --- | --- | --- |
| E1 | 清单准确 | 数量一致 | Inventory |
| E2 | 搬迁完成 | 纸箱签收 | Transport, Review |

## 四、决策点
| 决策点ID | 所属阶段 | 触发条件 | 选项 |
| --- | --- | --- | --- |
| DP1 | Phase_2 | 图书到货 | 若 数量一致 则 验收; 若 数量不一致 则 复核 |

## 五、关键风险
| 风险类别 | 风险描述 | 缓解措施 |
| --- | --- | --- |
| 物资 | 图书遗漏 | 核对清单 |
"""


def cfg():
    config = Config()
    config.agents.defaults.provider = "openai"
    config.agents.defaults.model = "test-library-model"
    config.trajectory.enabled = False
    return config


class FakeProvider:
    def __init__(self, outputs=None, *, hang=False, fail=False):
        self.outputs = list(outputs or [])
        self.calls = []
        self.hang, self.fail = hang, fail
        self.started = asyncio.Event()
        self.stopped = asyncio.Event()

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        self.started.set()
        if self.hang:
            try:
                await asyncio.Event().wait()
            finally:
                self.stopped.set()
        if self.fail:
            raise RuntimeError("private provider exception must not escape")
        return LLMResponse(content=self.outputs.pop(0))


def client(tmp_path, provider=None, **kwargs):
    return EmbeddedPlanningClient(
        PlanningConfig(), workspace_path=tmp_path, config_loader=cfg,
        provider_factory=lambda _: provider or FakeProvider(), **kwargs,
    )


async def submit(service, request_id=None, mission="搬迁社区图书馆"):
    return await service.request("POST", "/v1/plans", {
        "request_id": request_id or str(uuid4()), "mission": mission,
    })


async def finished(service, job):
    task = service.tasks[job["job_id"]]
    await task
    return await service.request("GET", f"/v1/plans/{job['job_id']}")


def test_schema_embedded_default_and_http_opt_in():
    assert PlanningConfig().enabled is True
    assert PlanningConfig().backend == "embedded"
    assert PlanningConfig(backend="http").backend == "http"
    with pytest.raises(ValidationError):
        PlanningConfig(backend="invalid")


async def test_real_parser_full_selected_hash_and_store(tmp_path):
    service = client(tmp_path)
    full = await service.prepare(TABLE)
    assert full["markdown"] == full["snapshot_markdown"] == TABLE
    assert full["content_hash"] == full["snapshot_hash"] == digest(TABLE)
    assert len(full["tasks"]) == 18
    selected_id = full["tasks"][1]["id"]
    selected = await service.prepare(TABLE, [selected_id])
    assert selected["markdown"] == TABLE
    assert selected["content_hash"] == digest(TABLE)
    assert selected["coa"] == full["coa"]
    assert selected["tasks"] == full["tasks"]
    assert selected["selected_task_ids"] == [selected_id]
    assert selected["snapshot_hash"] == digest(selected["snapshot_markdown"])
    parsed = planner_modules().COATableParser().parse(selected["snapshot_markdown"])
    assert [text for cell in parsed.matrix for text in cell.actions] == ["核对清单"]
    assert len(parsed.phases) == 3 and len(parsed.units) == 3
    assert "不得恢复未选行动" in selected["selection_note"]
    store = PlanningStore()
    store._check_prepared(TABLE, selected)
    with pytest.raises(PlanningClientError, match="不一致"):
        store._check_prepared(TABLE + "\n", selected)
    broken = {**selected, "snapshot_hash": digest("wrong")}
    with pytest.raises(PlanningClientError):
        store._check_prepared(TABLE, broken)
    await service.close()


@pytest.mark.parametrize("selection", [[], ["missing"], [1], "not-a-list",
                                       ["Phase_1:Inventory:0", "Phase_1:Inventory:0"]])
async def test_selection_rejected(tmp_path, selection):
    with pytest.raises(PlanningClientError) as error:
        await client(tmp_path).prepare(TABLE, selection)
    assert error.value.code == "invalid_selection"


@pytest.mark.parametrize("text,code", [
    ("抱歉，无法完成该任务。" * 10, "unparseable_plan"),
    (TABLE.replace("Transport)", "Inventory)"), "unparseable_plan"),
    (TABLE.replace("| DP1 | Phase_2 |", "| DP1 | Missing |"), "invalid_references"),
    (TABLE.replace("| E1 | 清单准确 | 数量一致 | Inventory |", "| E1 | 清单准确 | 数量一致 | Missing |"), "invalid_references"),
    (TABLE.replace("| E2 |", "| E1 |"), "invalid_references"),
])
async def test_real_parser_rejects_empty_duplicates_and_references(tmp_path, text, code):
    with pytest.raises(PlanningClientError) as error:
        await client(tmp_path).prepare(text)
    assert error.value.code == code


async def test_task_ids_url_encode_and_duplicate_matrix(tmp_path):
    module = planner_modules()
    coa = module.COATableParser().parse(TABLE)
    from nanobot.webui.planning_embedded import _validate_coa

    old = coa.units[0].unit_id
    coa.units[0].unit_id = "图书组:一"
    for cell in coa.matrix:
        if cell.unit_id == old:
            cell.unit_id = coa.units[0].unit_id
    for effect in coa.effects_chain:
        effect.achieved_by = [coa.units[0].unit_id if name == old else name for name in effect.achieved_by]
    tasks = _validate_coa(coa)
    assert tasks[0]["id"] == "Phase_1:%E5%9B%BE%E4%B9%A6%E7%BB%84%3A%E4%B8%80:0"
    coa.matrix.append(coa.matrix[0])
    with pytest.raises(PlanningClientError) as error:
        _validate_coa(coa)
    assert error.value.code == "invalid_references"


async def test_fake_provider_runs_real_planner_judge_reflector_loop(tmp_path):
    revised = TABLE.replace("登记图书", "登记并复核图书")
    provider = FakeProvider([
        TABLE,
        json.dumps({"overall_score": 6, "feedback": "补充复核", "verdict": "REVISE"}),
        "请在清点阶段复核图书登记。",
        revised,
        json.dumps({"overall_score": 9, "feedback": "验收充分", "verdict": "ACCEPT"}),
    ])
    service = client(tmp_path, provider)
    job = await submit(service)
    assert job["status"] == "queued"
    result = await finished(service, job)
    assert result["status"] == "completed"
    generation = result["result"]["generation"]
    assert generation["iterations"] == 2
    assert [row["score"] for row in generation["history"]] == [6, 9]
    assert generation["final_score"] == 9 and generation["parse_success"] is True
    assert result["result"]["markdown"] == revised
    assert len(provider.calls) == 5
    assert "上一版COA表格" in provider.calls[3]["messages"][1]["content"]
    assert TABLE in provider.calls[3]["messages"][1]["content"]
    assert all(call["model"] == "test-library-model" and call["tools"] is None for call in provider.calls)
    assert all(call["messages"][0]["content"] for call in provider.calls)
    assert generation["config"]["rag_enabled"] is False
    store = PlanningStore()
    index = store.create(tmp_path, job["mission"], job["request_id"])
    saved = store.update_job(tmp_path, index["plan_id"], result)
    assert saved["document"]["markdown"] == revised
    assert saved["document"]["generation"]["iterations"] == 2
    await service.close()


async def test_status_does_not_construct_or_call_model(tmp_path, monkeypatch):
    config = cfg()
    config.providers.openai.api_key = "test-only-placeholder"
    calls = []
    service = EmbeddedPlanningClient(config.planning, workspace_path=tmp_path,
                                     config_loader=lambda: config)
    monkeypatch.setattr("nanobot.providers.factory.make_provider", lambda *_args, **_kwargs: calls.append(1))
    assert check_embedded(config)["available"] is True
    gateway = PlanningGateway(config.planning, client=service)
    status = await gateway.handle(None, None, None, SimpleNamespace(project_path=tmp_path), {"action": "status"})
    assert status["available"] is True and not calls and not service.jobs
    assert not (tmp_path / ".nanobot/planning_jobs").exists()
    await gateway.close()
    assert service.closed


async def test_idempotency_cancel_queue_and_restart(tmp_path):
    provider = FakeProvider(hang=True)
    service = client(tmp_path, provider, max_pending=1)
    request_id = str(uuid4())
    job = await submit(service, request_id)
    assert (await submit(service, request_id))["job_id"] == job["job_id"]
    with pytest.raises(PlanningClientError) as conflict:
        await submit(service, request_id, "different mission")
    assert conflict.value.code == "idempotency_conflict"
    with pytest.raises(PlanningClientError) as full:
        await submit(service)
    assert full.value.code == "queue_full"
    await provider.started.wait()
    task = service.tasks[job["job_id"]]
    cancelled = await service.request("POST", f"/v1/plans/{job['job_id']}/cancel", {})
    assert cancelled["status"] == "cancelled"
    await task
    assert provider.stopped.is_set()
    assert len(provider.calls) == 1
    assert (await service.request("POST", f"/v1/plans/{job['job_id']}/cancel", {}))["status"] == "cancelled"
    await service.close()
    restarted = client(tmp_path, provider)
    restored = await submit(restarted, request_id)
    assert restored["job_id"] == job["job_id"] and restored["status"] == "cancelled"
    assert not restarted.tasks and len(provider.calls) == 1
    await restarted.close()


async def test_close_and_crash_recovery_interrupt_without_replay(tmp_path):
    provider = FakeProvider(hang=True)
    service = client(tmp_path, provider)
    job = await submit(service)
    await provider.started.wait()
    await service.close()
    assert provider.stopped.is_set()
    assert service.jobs[job["job_id"]]["status"] == "interrupted"
    # Simulate a process dying with the last durable status still running.
    raw = dict(service.jobs[job["job_id"]], status="running")
    service._persist(raw)
    restarted = client(tmp_path, provider)
    restored = await submit(restarted, job["request_id"])
    assert restored["status"] == "interrupted" and not restarted.tasks
    assert len(provider.calls) == 1
    await restarted.close()


async def test_timeout_and_exception_redaction(tmp_path):
    provider = FakeProvider(hang=True)
    service = client(tmp_path, provider)
    service.config.job_timeout_s = 0.01
    job = await submit(service)
    result = await finished(service, job)
    assert result["status"] == "timed_out" and provider.stopped.is_set()
    await service.close()
    failure_dir = tmp_path / "failure"
    failure_dir.mkdir()
    failure = client(failure_dir, FakeProvider(fail=True))
    result = await finished(failure, await submit(failure))
    assert result["status"] == "failed" and result["result"] is None
    assert result["error"]["code"] == "generation_failed"
    assert "private provider" not in json.dumps(result)
    await failure.close()


async def test_judge_error_cannot_be_forged_as_completed(tmp_path):
    class JudgeFailure(FakeProvider):
        async def chat(self, **kwargs):
            if len(self.calls) == 1:
                self.calls.append(kwargs)
                return LLMResponse(content="private error", finish_reason="error")
            return await super().chat(**kwargs)

    provider = JudgeFailure([TABLE, "建议复核", TABLE, json.dumps({"overall_score": 9})])
    service = client(tmp_path, provider)
    result = await finished(service, await submit(service))
    assert result["status"] == "failed" and result["error"]["code"] == "generation_failed"
    assert result["result"] is None
    await service.close()


async def test_refusal_has_no_fabricated_plan(tmp_path):
    provider = FakeProvider(["抱歉，无法完成该普通任务。" * 10, json.dumps({"overall_score": 9})])
    service = client(tmp_path, provider)
    result = await finished(service, await submit(service))
    assert result["status"] == "failed"
    assert result["error"]["code"] == "unparseable_plan"
    assert result["result"] is None
    await service.close()


def test_injected_agents_do_not_mutate_config_or_load_defaults():
    from task_planning.src.missionorch.core.agent_impl import PlannerAgent

    config = {"agents": {"planner": {"model_id": "fake", "use_rag": True,
                                      "prompt_file": "src/missionorch/prompts/planner.txt"}}}
    config_path = Path(__file__).resolve().parents[2] / "task_planning/config/agents.yaml"
    agent = PlannerAgent(str(config_path), config=config, model=object())
    assert agent.use_rag is False and agent.rag_manager is None
    assert config["agents"]["planner"]["use_rag"] is True
    assert Path(agent.prompt_path).is_absolute() and agent.system_prompt
    assert not any(key.endswith(".model_router") for key in sys.modules)


def test_import_has_no_credential_side_effects():
    root = Path(__file__).resolve().parents[2]
    script = """
import os, sys
# Import common dependencies before capturing environment to exclude library bootstrap.
import openai, yaml
try:
    import numpy
except ImportError:
    pass
before = dict(os.environ)
def guard(event, args):
    if event == 'open' and str(args[0]).endswith('.accesskey'):
        raise AssertionError('Credential file accessed during import')
sys.addaudithook(guard)
from task_planning.src.missionorch import COAOrchestrator
assert not any(k.endswith('.model_router') or k.endswith('.rag_manager') or k.endswith('.env_loader') for k in sys.modules)
from task_planning.src.missionorch.core import model_router, rag_manager
assert 'google.generativeai' not in sys.modules
assert 'raganything' not in sys.modules
assert dict(os.environ) == before
print('import isolation passed')
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "import isolation passed" in result.stdout


async def test_settings_backend_check_is_read_only_preserves_refs(monkeypatch):
    config = cfg()
    config.providers.openai.api_key = "${TEST_EMBEDDED_PROVIDER}"
    config.providers.anthropic.api_key = "${UNRELATED_MISSING_PROVIDER}"
    config.planning.api_token = "${UNUSED_HTTP_TOKEN}"
    saves = []
    monkeypatch.setenv("TEST_EMBEDDED_PROVIDER", "test-only-runtime-value")
    monkeypatch.setattr("nanobot.webui.settings_api.load_config", lambda: config)
    monkeypatch.setattr("nanobot.webui.settings_api.save_config", lambda value: saves.append(value))
    result = await check_planning_settings()
    assert result == {"backend": "embedded", "enabled": True, "available": True, "error": None}
    assert not saves
    assert "test-only-runtime-value" not in json.dumps(result)
    current, preset = resolved_provider_config(config)
    assert current.providers.openai.api_key == "test-only-runtime-value"
    assert config.providers.openai.api_key == "${TEST_EMBEDDED_PROVIDER}"
    assert current.providers.anthropic.api_key == "${UNRELATED_MISSING_PROVIDER}"
    update = update_planning_settings({"backend": ["http"]})
    assert update["planning"]["backend"] == "http" and update["requires_restart"]
    assert config.planning.api_token == "${UNUSED_HTTP_TOKEN}"
    assert planning_settings_payload(config.planning)["backend"] == "http"
    for query in ({"backend": ["bad"]}, {"backend": ["embedded", "http"]}, {"api_token": ["secret"]}):
        with pytest.raises(WebUISettingsError):
            update_planning_settings(query)


async def test_settings_missing_provider_dependency_and_disabled(monkeypatch):
    config = cfg()
    monkeypatch.setattr("nanobot.webui.settings_api.load_config", lambda: config)
    assert (await check_planning_settings())["error"] == "not_configured"
    config.providers.openai.api_key = "${MISSING_EMBEDDED_PROVIDER_FOR_TEST}"
    monkeypatch.delenv("MISSING_EMBEDDED_PROVIDER_FOR_TEST", raising=False)
    assert (await check_planning_settings())["error"] == "not_configured"
    config.providers.openai.api_key = "test-only"
    monkeypatch.setattr("nanobot.webui.planning_embedded._PLANNER_ROOT", Path("missing-submodule"))
    assert (await check_planning_settings())["error"] == "dependency_missing"
    config.planning.enabled = False
    assert (await check_planning_settings())["error"] == "disabled"


async def test_queued_cancel_never_calls_provider_and_storage_is_bounded(tmp_path):
    provider = FakeProvider(hang=True)
    service = client(tmp_path, provider, workers=1, max_jobs=2)
    first = await submit(service)
    await provider.started.wait()
    second = await submit(service)
    second_task = service.tasks[second["job_id"]]
    result = await service.request("POST", f"/v1/plans/{second['job_id']}/cancel", {})
    assert result["status"] == "cancelled"
    await asyncio.gather(second_task, return_exceptions=True)
    assert len(provider.calls) == 1
    with pytest.raises(PlanningClientError) as full:
        await submit(service)
    assert full.value.code == "queue_full"
    assert len(list((tmp_path / ".nanobot/planning_jobs").glob("*.json"))) == 2
    await service.close()
    assert service.jobs[first["job_id"]]["status"] == "interrupted"


async def test_concurrent_idempotency_has_one_job_and_model_call(tmp_path):
    provider = FakeProvider(hang=True)
    service = client(tmp_path, provider)
    request_id = str(uuid4())
    responses = await asyncio.gather(*(submit(service, request_id) for _ in range(10)))
    assert len({item["job_id"] for item in responses}) == 1
    await provider.started.wait()
    assert len(provider.calls) == 1 and len(service.jobs) == 1
    await service.close()


async def test_disabled_prepare_and_workspace_escape_are_rejected(tmp_path, monkeypatch):
    service = client(tmp_path)
    service.config.enabled = False
    with pytest.raises(PlanningClientError) as disabled:
        await service.prepare(TABLE)
    assert disabled.value.code == "not_configured"
    service.config.enabled = True
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == tmp_path / ".nanobot" or original(path))
    with pytest.raises(PlanningClientError) as rejected:
        await submit(service)
    assert rejected.value.code == "path_rejected"
    assert not service.tasks
    await service.close()


async def test_gateway_composition_uses_total_config_not_transport(tmp_path, monkeypatch):
    from nanobot.webui.gateway_services import build_gateway_services
    from nanobot.webui.planning_client import PlanningClient

    config = cfg()
    transport = SimpleNamespace()
    services = build_gateway_services(
        config=transport, root_config=config, bus=None, session_manager=None,
        static_dist_path=None, workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    embedded = services.planning.client
    assert isinstance(embedded, EmbeddedPlanningClient)
    assert embedded.config_loader() is config
    assert services.http.config is transport
    await services.planning.close()
    config.planning.backend = "http"
    http = build_gateway_services(
        config=transport, root_config=config, bus=None, session_manager=None,
        static_dist_path=None, workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    assert isinstance(http.planning.client, PlanningClient)
    await http.planning.close()


async def failed_reference_job(service):
    job = await submit(service)
    result = await finished(service, job)
    store = PlanningStore()
    index = store.create(service.workspace, job["mission"], job["request_id"],
                         name="图书馆检查", task_id="LIBRARY-CHECK")
    saved = store.update_job(service.workspace, index["plan_id"], result)
    return store, saved, result


async def test_failed_source_is_draft_with_safe_diagnostics_not_a_revision(tmp_path):
    invalid = TABLE.replace("| DP1 | Phase_2 |", "| DP1 | PRIVATE_MISSING_PHASE |")
    provider = FakeProvider([invalid, json.dumps({"overall_score": 9})])
    service = client(tmp_path, provider)
    store, saved, job = await failed_reference_job(service)
    assert len(provider.calls) == 2  # No automatic model replay or fabricated repair.
    assert job["status"] == "failed" and job["result"] is None
    draft = saved["plan"]["failed_draft"]
    assert draft["markdown"] == invalid and draft["content_hash"] == digest(invalid)
    assert draft["validation"] == {
        "valid": False, "errors": [{"code": "unknown_decision_phase", "count": 1}],
        "warnings": [], "scope": "structure_only",
    }
    assert "PRIVATE_MISSING_PHASE" not in json.dumps(draft["validation"])
    assert saved["document"] is None and saved["plan"]["revision"] == 0
    assert not (tmp_path / f".nanobot/plans/{saved['plan']['plan_id']}/revisions").exists()
    assert store.get(tmp_path, saved["plan"]["plan_id"])["plan"]["failed_draft"] == draft
    before = list(provider.calls)
    await service.request("GET", f"/v1/plans/{job['job_id']}")
    assert provider.calls == before
    await service.close()


async def test_validate_and_save_failed_draft_creates_manual_first_revision(tmp_path):
    invalid = TABLE.replace("| DP1 | Phase_2 |", "| DP1 | Missing |")
    service = client(tmp_path, FakeProvider([invalid, json.dumps({"overall_score": 9})]))
    store, saved, job = await failed_reference_job(service)
    gateway = PlanningGateway(service.config, client=service, store=store)
    scope = SimpleNamespace(project_path=tmp_path)
    request = {"action": "save", "plan_id": saved["plan"]["plan_id"],
               "base_revision": 0, "markdown": TABLE}
    with pytest.raises(PlanningClientError) as invalid_save:
        await gateway.handle(None, None, None, scope, {**request, "markdown": invalid})
    assert invalid_save.value.code == "invalid_references"
    assert store.get(tmp_path, request["plan_id"])["document"] is None
    recovered = await gateway.handle(None, None, None, scope, request)
    index, document = recovered["plan"], recovered["document"]
    assert index["revision"] == 1 and index["status"] == "completed" and index["error"] is None
    assert index["name"] == "图书馆检查" and index["task_id"] == "LIBRARY-CHECK"
    assert index["mission"] == saved["plan"]["mission"]
    assert "failed_draft" not in index
    assert document["markdown"] == TABLE and document["validation"]["valid"] is True
    assert document["recovered_from_draft_hash"] == digest(invalid)
    assert "generation" not in document and "original_result" not in document
    assert "source_revision" not in document
    second = await gateway.handle(None, None, None, scope,
                                  {**request, "base_revision": 1, "markdown": TABLE + "\n"})
    assert second["document"]["revision"] == 2 and second["document"]["source_revision"] == 1
    assert store.get(tmp_path, request["plan_id"], 1)["document"] == document
    assert service.jobs[job["job_id"]]["failed_draft"]["markdown"] == invalid
    await gateway.close()


async def test_retry_same_identity_is_explicit_idempotent_and_old_job_stays_failed(tmp_path):
    invalid = TABLE.replace("| DP1 | Phase_2 |", "| DP1 | Missing |")
    provider = FakeProvider([invalid, json.dumps({"overall_score": 9}),
                             TABLE, json.dumps({"overall_score": 9})])
    service = client(tmp_path, provider)
    store, saved, failed = await failed_reference_job(service)
    gateway = PlanningGateway(service.config, client=service, store=store)
    scope = SimpleNamespace(project_path=tmp_path)
    request = {"action": "retry", "plan_id": saved["plan"]["plan_id"],
               "generation_request_id": str(uuid4())}
    responses = await asyncio.gather(*(gateway.handle(None, None, None, scope, request) for _ in range(5)))
    ids = {response["plan"]["job_id"] for response in responses}
    assert len(ids) == 1 and failed["job_id"] not in ids
    retry_job = service.jobs[ids.pop()]
    if task := service.tasks.get(retry_job["job_id"]):
        await task
    result = await gateway.handle(None, None, None, scope, {"action": "get", "plan_id": request["plan_id"]})
    assert result["plan"]["status"] == "completed" and result["plan"]["revision"] == 1
    for key in ("plan_id", "name", "task_id", "mission", "input_hash", "request_id"):
        assert result["plan"][key] == saved["plan"][key]
    assert len(provider.calls) == 4
    assert service.jobs[failed["job_id"]]["status"] == "failed"
    assert service.jobs[failed["job_id"]]["failed_draft"]["markdown"] == invalid
    assert len(result["plan"]["generation_attempts"]) == 1
    assert result["plan"]["generation_attempts"][0]["job_id"] == failed["job_id"]
    again = await gateway.handle(None, None, None, scope, request)
    assert again == result and len(provider.calls) == 4
    with pytest.raises(PlanningClientError) as conflict:
        await gateway.handle(None, None, None, scope, {**request, "generation_request_id": str(uuid4())})
    assert conflict.value.code == "retry_conflict"
    assert store.create(tmp_path, saved["plan"]["mission"], saved["plan"]["request_id"],
                        name="图书馆检查", task_id="LIBRARY-CHECK")["plan_id"] == request["plan_id"]
    await gateway.close()


async def test_retry_active_rejected_and_network_recovery_uses_same_job_id(tmp_path):
    service = client(tmp_path, FakeProvider(hang=True))
    store = PlanningStore()
    index = store.create(tmp_path, "搬迁图书", str(uuid4()))
    request_id = str(uuid4())
    pending = store.begin_retry(tmp_path, index["plan_id"], request_id)
    assert pending["job_id"] is None
    assert store.begin_retry(tmp_path, index["plan_id"], request_id) == pending
    gateway = PlanningGateway(service.config, client=service, store=store)
    scope = SimpleNamespace(project_path=tmp_path)
    request = {"action": "retry", "plan_id": index["plan_id"], "generation_request_id": request_id}
    active = await gateway.handle(None, None, None, scope, request)
    assert (await gateway.handle(None, None, None, scope, request))["plan"]["job_id"] == active["plan"]["job_id"]
    with pytest.raises(PlanningClientError) as conflict:
        await gateway.handle(None, None, None, scope, {**request, "generation_request_id": str(uuid4())})
    assert conflict.value.code == "retry_conflict"
    await gateway.close()


async def test_retry_bounds_request_conflicts_and_stale_jobs_cannot_rebind(tmp_path):
    store = PlanningStore()
    index = store.create(tmp_path, "社区图书检查", str(uuid4()))
    other = store.create(tmp_path, "其它图书检查", str(uuid4()))
    with pytest.raises(PlanningClientError) as conflict:
        store.begin_retry(tmp_path, index["plan_id"], other["request_id"])
    assert conflict.value.code == "idempotency_conflict"
    first = store.begin_retry(tmp_path, index["plan_id"], str(uuid4()))
    wrong_job = {"job_id": str(uuid4()), "request_id": index["request_id"],
                 "input_hash": index["input_hash"], "mission": index["mission"],
                 "status": "failed", "logs": []}
    with pytest.raises(PlanningClientError) as stale:
        store.update_job(tmp_path, index["plan_id"], wrong_job)
    assert stale.value.code == "content_mismatch"
    assert store.get(tmp_path, index["plan_id"])["plan"] == first
    for _ in range(7):
        store.begin_retry(tmp_path, index["plan_id"], str(uuid4()))
    with pytest.raises(PlanningClientError) as limit:
        store.begin_retry(tmp_path, index["plan_id"], str(uuid4()))
    assert limit.value.code == "retry_limit"
    assert len(store.get(tmp_path, index["plan_id"])["plan"]["generation_attempts"]) == 8


async def test_failed_draft_hash_validation_redaction_and_recovery_without_draft_rejected(tmp_path):
    service = client(tmp_path)
    prepared = await service.prepare(TABLE)
    store = PlanningStore()
    index = store.create(tmp_path, "图书馆搬迁", str(uuid4()))
    with pytest.raises(PlanningClientError):
        store.save(tmp_path, index["plan_id"], 0, TABLE, prepared)
    validation = {"valid": False, "scope": "structure_only", "errors": [
        {"code": "unknown_effect_unit", "count": 1, "private_label": "must-not-leak"}], "warnings": []}
    draft = {"markdown": TABLE, "content_hash": digest(TABLE), "validation": validation}
    safe = store._check_failed_draft(draft)
    assert "must-not-leak" not in json.dumps(safe)
    for bad in ({**draft, "content_hash": "wrong"},
                {**draft, "validation": {**validation, "valid": True}},
                {**draft, "validation": {**validation, "errors": [{"code": "private-secret", "count": 1}]}},
                {**draft, "validation": {**validation, "errors": [{"code": "unknown_effect_unit", "count": True}]}}):
        with pytest.raises(PlanningClientError) as error:
            store._check_failed_draft(bad)
        assert "private-secret" not in str(error.value)
    await service.close()
