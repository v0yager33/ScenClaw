"""Real planning-to-message contracts, with an in-memory provider and temporary storage."""
from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import quote
from uuid import uuid4

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from nanobot.bus.queue import MessageBus
from nanobot.channels.websocket import WebSocketChannel, WebSocketConfig
from nanobot.config.schema import Config
from nanobot.providers.base import LLMResponse
from nanobot.security.workspace_access import default_workspace_scope
from nanobot.session.manager import SessionManager
from nanobot.webui.gateway_services import build_gateway_services
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_embedded import EmbeddedPlanningClient, planner_modules
from nanobot.webui.planning_store import PlanningStore, digest
from nanobot.webui.planning_ws import PlanningGateway
from nanobot.webui.scenario_options import (
    CODEGEN_STRATEGIES,
    validate_scenario_options,
)
from nanobot.webui.scenario_options import (
    SCENARIO_OPTIONS_METADATA_KEY as OPTIONS_KEY,
)
from nanobot.webui.session_artifacts import session_artifacts_payload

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


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.outputs = [TABLE, json.dumps({"overall_score": 9, "feedback": "可执行", "verdict": "ACCEPT"})]

    async def chat(self, **kwargs):
        self.calls.append(kwargs)
        assert self.outputs, "handoff/message/artifact reads must not call the provider again"
        return LLMResponse(content=self.outputs.pop(0))


@pytest.fixture
async def env(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("nanobot.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")
    # All configuration is constructed here; accidental default/credential loading fails closed.
    load_config = MagicMock(side_effect=AssertionError("must not load real configuration"))
    for target in ("nanobot.config.loader.load_config", "nanobot.webui.gateway_services.load_config",
                   "nanobot.webui.planning_embedded.load_config"):
        monkeypatch.setattr(target, load_config)
    make_provider = MagicMock(side_effect=AssertionError("must not construct a real provider"))
    monkeypatch.setattr("nanobot.providers.factory.make_provider", make_provider)
    config = Config()
    config.agents.defaults.provider = "openai"
    config.agents.defaults.model = "test-library-model"
    config.trajectory.enabled = False
    provider = FakeProvider()
    client = EmbeddedPlanningClient(
        config.planning, workspace_path=tmp_path, config_loader=lambda: config,
        provider_factory=lambda _: provider,
    )
    planning = PlanningGateway(config.planning, client=client)
    sessions = SessionManager(tmp_path)
    bus = MessageBus()
    transport = WebSocketConfig(allow_from=["u1"], websocket_requires_token=False)
    services = build_gateway_services(
        config=transport, root_config=config, bus=bus, session_manager=sessions,
        static_dist_path=None, workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    channel = WebSocketChannel(transport, bus, gateway=replace(services, planning=planning))
    connection = MagicMock()
    connection.send = AsyncMock()
    connection.remote_address = ("127.0.0.1", 12345)
    channel._hydrate_after_subscribe = AsyncMock()
    current_chat = str(uuid4())
    channel._attach(connection, current_chat)
    channel._conn_default[connection] = current_chat
    channel._attach = MagicMock(wraps=channel._attach)
    channel._transcripts.append_user_message = MagicMock(wraps=channel._transcripts.append_user_message)
    scope = default_workspace_scope(tmp_path, restrict_to_workspace=True)
    environment = SimpleNamespace(
        ch=channel, connection=connection, planning=planning, client=client, provider=provider,
        sessions=sessions, root=tmp_path, scope=scope,
    )
    try:
        created = await planning.handle(channel, connection, "u1", scope, {
            "action": "create", "mission": "搬迁社区图书馆", "generation_request_id": str(uuid4()),
            "name": "图书馆搬迁验收", "task_id": "SIM-LIBRARY-001",
        })
        await asyncio.gather(*list(client.tasks.values()))
        current = await planning.handle(channel, connection, "u1", scope, {
            "action": "get", "plan_id": created["plan"]["plan_id"],
        })
        assert current["plan"]["status"] == "completed"
        assert current["document"]["markdown"] == TABLE
        assert len(current["document"]["tasks"]) == 18 and len(provider.calls) == 2
        environment.document = current["document"]
        yield environment
    finally:
        await planning.close()
        await services.planning.close()
        load_config.assert_not_called()
        make_provider.assert_not_called()
        assert len(provider.calls) == 2


def handoff_request(env, **fields):
    doc = env.document
    return {
        "action": "handoff", "plan_id": doc["plan_id"], "revision": doc["revision"],
        "content_hash": doc["content_hash"], "handoff_id": str(uuid4()),
        "selected_task_ids": [doc["tasks"][1]["id"]], **fields,
    }


async def handoff(env, req):
    return await env.planning.handle(env.ch, env.connection, "u1", env.scope, req)


def subscription_state(env):
    return (
        {key: set(value) for key, value in env.ch._subs.items()},
        {key: set(value) for key, value in env.ch._conn_chats.items()},
        dict(env.ch._conn_default),
    )


def assert_no_background_attach(env, before):
    assert subscription_state(env) == before
    env.ch._attach.assert_not_called()
    env.ch._hydrate_after_subscribe.assert_not_awaited()
    assert not any(json.loads(call.args[0])["event"] == "attached"
                   for call in env.connection.send.await_args_list)


@pytest.mark.parametrize("mode,strategy,runtime", [
    ("ir_compile", "react", False),
    ("llm_from_ir", "react", False),
    ("llm_from_ir", "react", True),
    *(("llm_direct", strategy, runtime)
      for strategy in CODEGEN_STRATEGIES for runtime in (False, True)),
])
async def test_real_handoff_dispatches_selected_snapshot_options_and_preserves_attach_state(
    env, mode, strategy, runtime,
):
    options = {"generation_mode": mode, "codegen_strategy": strategy, "runtime_validate": runtime}
    req = handoff_request(env, scenario_options=options)
    before = subscription_state(env)
    source = await handoff(env, req)
    assert source["status"] == "dispatched"
    assert source["scenario_options"] == options
    assert source["selected_task_ids"] == req["selected_task_ids"]
    on_disk = json.loads((env.root / source["output_dir"] / "source.json").read_text(encoding="utf-8"))
    assert on_disk == source
    markdown = (env.root / source["coa_path"]).read_text(encoding="utf-8")
    assert digest(markdown) == source["snapshot_hash"]
    parsed = planner_modules().COATableParser().parse(markdown)
    assert [text for cell in parsed.matrix for text in cell.actions] == ["核对清单"]
    message = await env.ch.bus.consume_inbound()
    assert message.channel == "websocket" and message.chat_id == source["chat_id"]
    assert message.metadata[OPTIONS_KEY] == options
    assert message.metadata["workspace_scope"] == env.scope.metadata()
    assert message.metadata["webui"] is True
    assert req["handoff_id"] in json.dumps(message.metadata)
    assert source["coa_path"] in message.content and "不恢复未选行动" in message.content
    transcript = env.ch._transcripts.append_user_message.call_args
    assert transcript.args == (source["chat_id"], message.content)
    assert transcript.kwargs["metadata"][OPTIONS_KEY] == options
    key = f'websocket:{source["chat_id"]}'
    saved = env.sessions.read_session_file(key)["metadata"]
    assert saved[OPTIONS_KEY] == {**options, "runtime_validate": False}
    assert saved["planning_source"]["handoff_id"] == req["handoff_id"]
    assert saved["session_artifacts"]["output_dir"] == source["output_dir"]
    assert_no_background_attach(env, before)
    message.metadata[OPTIONS_KEY]["codegen_strategy"] = "changed-by-consumer"
    assert env.sessions.get_or_create(key).metadata[OPTIONS_KEY] == {**options, "runtime_validate": False}
    assert source["scenario_options"] == options


async def test_same_handoff_normalizes_options_and_restores_session_without_replay(env):
    req = handoff_request(env, scenario_options={"generation_mode": "llm_direct", "codegen_strategy": "verify",
                                                 "runtime_validate": True})
    first = await handoff(env, req)
    key = f'websocket:{first["chat_id"]}'
    before = subscription_state(env)
    source_path = env.root / first["output_dir"] / "source.json"
    snapshot_path = env.root / first["coa_path"]
    source_bytes, snapshot_bytes = source_path.read_bytes(), snapshot_path.read_bytes()
    assert await handoff(env, copy.deepcopy(req)) == first
    assert env.ch.bus.inbound_size == 1
    # Simulate a lost session after the immutable handoff source was committed.
    env.sessions._get_session_path(key).unlink()
    env.sessions.invalidate(key)
    env.planning = PlanningGateway(env.planning.config, client=env.client)
    restored = await handoff(env, copy.deepcopy(req))
    assert restored == first
    saved = env.sessions.read_session_file(key)["metadata"]
    assert saved[OPTIONS_KEY] == {**req["scenario_options"], "runtime_validate": False}
    assert saved["planning_source"]["handoff_id"] == req["handoff_id"]
    assert env.ch.bus.inbound_size == 1
    assert source_path.read_bytes() == source_bytes and snapshot_path.read_bytes() == snapshot_bytes
    assert_no_background_attach(env, before)


async def test_partial_and_complete_options_share_the_same_handoff_binding(env):
    req = handoff_request(env, scenario_options={"generation_mode": "llm_direct"})
    first = await handoff(env, req)
    assert await handoff(env, {**req, "scenario_options": validate_scenario_options(req["scenario_options"])}) == first
    assert env.ch.bus.inbound_size == 1


@pytest.mark.parametrize("strategy", CODEGEN_STRATEGIES[1:])
async def test_same_handoff_id_different_strategy_conflicts_without_mutating_source_or_session(env, strategy):
    req = handoff_request(env, scenario_options={"generation_mode": "llm_direct", "codegen_strategy": "react"})
    first = await handoff(env, req)
    key = f'websocket:{first["chat_id"]}'
    source_path = env.root / first["output_dir"] / "source.json"
    source_before = source_path.read_bytes()
    session_before = env.sessions._get_session_path(key).read_bytes()
    before = subscription_state(env)
    env.sessions.invalidate(key)
    env.planning = PlanningGateway(env.planning.config, client=env.client)
    with pytest.raises(PlanningClientError) as error:
        await handoff(env, {**req, "scenario_options": {"generation_mode": "llm_direct", "codegen_strategy": strategy}})
    assert error.value.code == "idempotency_conflict" and error.value.status == 409
    assert env.ch.bus.inbound_size == 1
    assert source_path.read_bytes() == source_before
    assert env.sessions._get_session_path(key).read_bytes() == session_before
    assert_no_background_attach(env, before)


@pytest.mark.parametrize("changed", [
    {"generation_mode": "llm_from_ir"},
    {"generation_mode": "llm_direct", "runtime_validate": True},
    None,
])
async def test_handoff_id_is_also_bound_to_mode_runtime_and_option_presence(env, changed):
    req = handoff_request(env, scenario_options={"generation_mode": "llm_direct"})
    await handoff(env, req)
    retry = {**req, "scenario_options": changed}
    if changed is None:
        retry.pop("scenario_options")
    with pytest.raises(PlanningClientError) as error:
        await handoff(env, retry)
    assert error.value.code == "idempotency_conflict"
    assert env.ch.bus.inbound_size == 1


async def test_legacy_handoff_keeps_options_absent_and_cannot_be_rebound(env):
    req = handoff_request(env)
    first = await handoff(env, req)
    assert "scenario_options" not in first
    message = await env.ch.bus.consume_inbound()
    assert OPTIONS_KEY not in message.metadata
    assert OPTIONS_KEY not in env.sessions.read_session_file(f'websocket:{first["chat_id"]}')["metadata"]
    assert await handoff(env, req) == first
    with pytest.raises(PlanningClientError) as error:
        await handoff(env, {**req, "scenario_options": {}})
    assert error.value.code == "idempotency_conflict" and env.ch.bus.inbound_size == 0


@pytest.mark.parametrize("options", [
    None, [], "not-an-object", {"generation_mode": "unknown"}, {"codegen_strategy": "unknown"},
    {"runtime_validate": 1}, {"runtime_validate": "true"},
    {"generation_mode": "ir_compile", "runtime_validate": True},
    {"instructions": "UNTRUSTED-OPTION-CONTENT"},
    *(({"generation_mode": mode, "codegen_strategy": strategy})
      for mode in ("ir_compile", "llm_from_ir") for strategy in CODEGEN_STRATEGIES[1:]),
])
async def test_invalid_handoff_options_fail_rpc_before_snapshot_session_or_dispatch(env, options):
    req = handoff_request(env, scenario_options=options)
    before_files = set(env.root.rglob("*"))
    before = subscription_state(env)
    await env.ch._dispatch_envelope(env.connection, "u1", {
        "type": "planning", "request_id": "options-rpc", **req,
    })
    await asyncio.gather(*list(env.planning.tasks))
    responses = [json.loads(call.args[0]) for call in env.connection.send.await_args_list]
    response = next(event for event in responses if event["event"] == "planning_response")
    assert response["ok"] is False and response["error"]["code"] == "invalid_scenario_options"
    assert "UNTRUSTED-OPTION-CONTENT" not in json.dumps(response)
    assert env.ch.bus.inbound_size == 0
    assert set(env.root.rglob("*")) == before_files
    assert not (env.root / "scenarios" / req["handoff_id"]).exists()
    env.ch._transcripts.append_user_message.assert_not_called()
    assert_no_background_attach(env, before)


@pytest.mark.parametrize("mode,strategy", [("llm_from_ir", "react"), ("llm_direct", "breadth")])
async def test_runtime_permission_is_per_turn_after_real_handoff_and_session_reload(env, mode, strategy):
    options = {"generation_mode": mode, "codegen_strategy": strategy, "runtime_validate": True}
    source = await handoff(env, handoff_request(env, scenario_options=options))
    first = await env.ch.bus.consume_inbound()
    assert first.metadata[OPTIONS_KEY] == options
    key = f'websocket:{source["chat_id"]}'
    env.sessions.invalidate(key)
    expected = {**options, "runtime_validate": False}
    assert env.sessions.read_session_file(key)["metadata"][OPTIONS_KEY] == expected

    async def send(**fields):
        assert await env.ch._dispatch_envelope(env.connection, "u1", {
            "type": "message", "chat_id": source["chat_id"], "content": "继续核对图书", "webui": True,
            "turn_id": str(uuid4()), **fields,
        }) is True
        message = await env.ch.bus.consume_inbound()
        assert message.content == "继续核对图书"
        return message.metadata[OPTIONS_KEY]

    assert await send() == expected
    assert await send(scenario_options=options) == options  # A new explicit permission is allowed.
    assert env.sessions.read_session_file(key)["metadata"][OPTIONS_KEY] == expected
    assert await send() == expected
    assert await send(scenario_options={}) == validate_scenario_options({})
    assert await send() == validate_scenario_options({})
    # Later session preference changes must not rewrite the historical source binding.
    assert json.loads((env.root / source["output_dir"] / "source.json").read_text(encoding="utf-8"))["scenario_options"] == options


async def test_artifact_http_returns_only_finite_saved_options_and_is_read_only(env):
    options = {"generation_mode": "llm_direct", "codegen_strategy": "step-back", "runtime_validate": True}
    source = await handoff(env, handoff_request(env, scenario_options=options))
    key = f'websocket:{source["chat_id"]}'
    session = env.sessions.get_or_create(key)
    session.metadata["untrusted_metadata"] = "DO-NOT-EXPOSE-METADATA"
    env.sessions.save(session)
    before = {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()}
    before_attach = subscription_state(env)
    token = env.ch.gateway.tokens.issue_token(600, api_token=True)
    response = await env.ch.gateway.http.dispatch(env.connection, Request(
        f"/api/sessions/{quote(key, safe='')}/artifacts",
        Headers({"Authorization": f"Bearer {token}"}),
    ))
    assert response.status_code == 200
    payload = json.loads(response.body)
    expected = {**options, "runtime_validate": False}
    assert payload["scenario_options"] == expected
    assert set(payload["scenario_options"]) == {"generation_mode", "codegen_strategy", "runtime_validate"}
    assert "metadata" not in payload and b"DO-NOT-EXPOSE-METADATA" not in response.body
    assert payload["planning"]["bound_revision"] == env.document["revision"]
    assert payload["output_dir"] == source["output_dir"]
    assert payload["scenario_paths"] == [f'{source["output_dir"]}/scenario.txt']
    assert "verification_status" not in payload
    assert {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()} == before
    assert env.ch.bus.inbound_size == 1
    assert_no_background_attach(env, before_attach)


@pytest.mark.parametrize("saved", [
    None, {"instructions": "DO-NOT-EXPOSE-METADATA"},
    {"generation_mode": "DO-NOT-EXPOSE-METADATA"},
    {"generation_mode": "llm_from_ir", "codegen_strategy": "verify"},
    {"generation_mode": "llm_direct", "runtime_validate": "true"},
])
async def test_artifact_reader_omits_invalid_preferences_without_leaking_arbitrary_fields(env, saved):
    source = await handoff(env, handoff_request(env, scenario_options={"generation_mode": "llm_direct"}))
    key = f'websocket:{source["chat_id"]}'
    metadata = copy.deepcopy(env.sessions.read_session_file(key)["metadata"])
    metadata[OPTIONS_KEY] = saved
    payload = session_artifacts_payload(key, metadata, env.root)
    assert "scenario_options" not in payload
    assert "DO-NOT-EXPOSE-METADATA" not in json.dumps(payload)
    assert metadata[OPTIONS_KEY] == saved
    assert env.ch.bus.inbound_size == 1


async def test_artifact_reader_never_exposes_stale_saved_runtime_as_authorization(env):
    source = await handoff(env, handoff_request(env, scenario_options={"generation_mode": "llm_direct"}))
    key = f'websocket:{source["chat_id"]}'
    metadata = copy.deepcopy(env.sessions.read_session_file(key)["metadata"])
    metadata[OPTIONS_KEY]["runtime_validate"] = True  # Simulate pre-migration persisted permission.
    payload = session_artifacts_payload(key, metadata, env.root)
    assert payload["scenario_options"]["runtime_validate"] is False
    assert metadata[OPTIONS_KEY]["runtime_validate"] is True  # GET must not rewrite storage.


def test_task_identity_is_persistent_and_separate_from_mission(tmp_path):
    store = PlanningStore()
    mission = "  原始任务正文\n保持全部约束，不把名称拼进需求。  "
    request_id = str(uuid4())
    created = store.create(tmp_path, mission, request_id, name="  双平台验收  ", task_id="  SIM-CHECK-01  ")
    assert created["name"] == "双平台验收" and created["task_id"] == "SIM-CHECK-01"
    assert created["plan_id"] != created["task_id"]
    assert created["mission"] == mission and created["input_hash"] == digest(mission)
    reloaded = PlanningStore().get(tmp_path, created["plan_id"])["plan"]
    assert reloaded == created
    assert store.list(tmp_path) == [created]
    assert store.create(tmp_path, mission, request_id, name="双平台验收", task_id="SIM-CHECK-01") == created


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_task_identity_auto_assignment_is_stable_and_unique(tmp_path, empty):
    store = PlanningStore()
    request_id = str(uuid4())
    first = store.create(tmp_path, "中立平台启用检查", request_id, name=empty, task_id=empty)
    second = store.create(tmp_path, "中立平台启用检查", str(uuid4()))
    assert first["name"] == f'仿真任务 {first["plan_id"][:8].upper()}'
    assert first["task_id"] == "SIM-" + first["plan_id"].replace("-", "").upper()
    assert first["name"] != second["name"] and first["task_id"] != second["task_id"]
    assert store.create(tmp_path, "中立平台启用检查", request_id) == first


def test_legacy_identity_reads_do_not_rewrite_or_change_source(tmp_path):
    store = PlanningStore()
    original = store.create(tmp_path, "很长的原始任务正文" * 30, str(uuid4()))
    legacy = {key: value for key, value in original.items() if key not in {"name", "task_id", "identity_hash"}}
    relative = f'.nanobot/plans/{original["plan_id"]}/plan.json'
    store._write(tmp_path, relative, legacy)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    for _ in range(2):
        current = store.get(tmp_path, original["plan_id"])["plan"]
        assert current["name"] == original["name"] and current["task_id"] == original["task_id"]
        assert current["mission"] == legacy["mission"] and current["input_hash"] == legacy["input_hash"]
        assert store.list(tmp_path) == [current]
    assert store.create(tmp_path, legacy["mission"], legacy["request_id"])["plan_id"] == original["plan_id"]
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("fields", [
    {"name": 123}, {"name": ["private-secret"]}, {"name": "n" * 81},
    {"name": "private-secret\nname"}, {"name": "private-secret\x00"}, {"name": "\ud800"},
    {"task_id": False}, {"task_id": "private-secret/../"}, {"task_id": "id" * 33},
    {"task_id": "任务编号"}, {"task_id": "-private-secret"}, {"task_id": "private-secret id"},
])
def test_invalid_identity_is_rejected_without_writes_or_echo(tmp_path, fields):
    with pytest.raises(PlanningClientError) as caught:
        PlanningStore().create(tmp_path, "普通任务", str(uuid4()), **fields)
    assert caught.value.code in {"invalid_task_identity", "invalid_task_name", "invalid_task_id"}
    assert "private-secret" not in str(caught.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("changed", [{"name": "另一个名称"}, {"task_id": "SIM-OTHER-01"}])
def test_identity_participates_in_generation_idempotency(tmp_path, changed):
    store = PlanningStore()
    request_id = str(uuid4())
    fields = {"name": "验收任务", "task_id": "SIM-CHECK-01"}
    store.create(tmp_path, "相同任务正文", request_id, **fields)
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    with pytest.raises(PlanningClientError) as caught:
        store.create(tmp_path, "相同任务正文", request_id, **(fields | changed))
    assert caught.value.code == "idempotency_conflict"
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before


def test_business_task_ids_are_unique_per_workspace_not_file_paths(tmp_path):
    store = PlanningStore()
    original = store.create(tmp_path, "普通任务", str(uuid4()), name="同名任务", task_id="SIM-CHECK-01")
    with pytest.raises(PlanningClientError) as caught:
        store.create(tmp_path, "普通任务", str(uuid4()), name="同名任务", task_id="sim-check-01")
    assert caught.value.code == "task_id_conflict"
    other = tmp_path / "other"
    other.mkdir()
    assert store.create(other, "普通任务", str(uuid4()), task_id="SIM-CHECK-01")["plan_id"] != original["plan_id"]
    assert len(store.list(tmp_path)) == 1


async def test_named_planning_list_detail_and_handoff_preserve_identity(env):
    plan_id = env.document["plan_id"]
    detail = await env.planning.handle(env.ch, env.connection, "u1", env.scope, {"action": "get", "plan_id": plan_id})
    plans = await env.planning.handle(env.ch, env.connection, "u1", env.scope, {"action": "list"})
    assert detail["plan"]["name"] == "图书馆搬迁验收"
    assert detail["plan"]["task_id"] == "SIM-LIBRARY-001"
    assert plans["plans"][0]["name"] == detail["plan"]["name"]
    assert plans["plans"][0]["task_id"] == detail["plan"]["task_id"]
    source = await handoff(env, handoff_request(env))
    key = f'websocket:{source["chat_id"]}'
    session = env.sessions.get_or_create(key)
    assert source["name"] == session.metadata["title"] == "图书馆搬迁验收"
    assert session.metadata["planning_source"]["task_id"] == "SIM-LIBRARY-001"
    before = {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()}
    payload = session_artifacts_payload(key, session.metadata, env.root)
    assert payload["planning"]["name"] == source["name"]
    assert payload["planning"]["task_id"] == source["task_id"]
    assert payload["planning"]["document"]["content_hash"] == env.document["content_hash"]
    assert {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()} == before
    session.metadata.update(title="用户改过的聊天名", title_user_edited=True)
    env.sessions.save(session)
    env.planning.ensure_session(env.ch, source, env.scope)
    assert session.metadata["title"] == "用户改过的聊天名"


@pytest.mark.parametrize("identity", [{"task_id": "sim-library-001"}, {"name": "bad\nname"}])
async def test_gateway_rejects_invalid_or_duplicate_identity_before_model(env, identity):
    before = {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()}
    with pytest.raises(PlanningClientError):
        await env.planning.handle(env.ch, env.connection, "u1", env.scope, {
            "action": "create", "mission": "新任务", "generation_request_id": str(uuid4()), **identity,
        })
    assert len(env.provider.calls) == 2
    assert {path: path.read_bytes() for path in env.root.rglob("*") if path.is_file()} == before
