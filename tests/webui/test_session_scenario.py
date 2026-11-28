"""Offline session-scenario dispatch tests: no provider or simulator calls."""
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

from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.channels.websocket import WebSocketChannel, WebSocketConfig
from nanobot.config.schema import PlanningConfig
from nanobot.security.workspace_access import build_workspace_scope, default_workspace_scope
from nanobot.session.manager import SessionManager
from nanobot.webui.gateway_services import build_gateway_services
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_store import digest
from nanobot.webui.planning_ws import PlanningGateway
from nanobot.webui.scenario_options import (
    CODEGEN_STRATEGIES,
    validate_scenario_options,
)
from nanobot.webui.scenario_options import (
    SCENARIO_OPTIONS_METADATA_KEY as OPTIONS_KEY,
)
from nanobot.webui.session_artifacts import ensure_session_artifacts


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("nanobot.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")
    sessions = SessionManager(tmp_path)
    bus = MessageBus()
    config = WebSocketConfig(allow_from=["u1"], websocket_requires_token=False)
    gateway = build_gateway_services(
        config=config, bus=bus, session_manager=sessions, static_dist_path=None,
        workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    client = SimpleNamespace(
        prepare=AsyncMock(side_effect=AssertionError("no remote planning")),
        request=AsyncMock(side_effect=AssertionError("no model or remote calls")),
    )
    planning = PlanningGateway(PlanningConfig(enabled=True), client=client)
    channel = WebSocketChannel(config, bus, gateway=replace(gateway, planning=planning))
    connection = MagicMock()
    connection.send = AsyncMock()
    connection.remote_address = ("127.0.0.1", 12345)
    scope = default_workspace_scope(tmp_path, restrict_to_workspace=True)
    chat_id = str(uuid4())
    channel._workspaces.persist_scope(chat_id, scope)
    session = sessions.get_or_create(f"websocket:{chat_id}")
    ensure_session_artifacts(session, tmp_path)
    session.add_message("user", "已有任务对话：侦察后返航")
    sessions.save(session)
    channel._hydrate_after_subscribe = AsyncMock()
    return SimpleNamespace(ch=channel, connection=connection, planning=planning,
                           sessions=sessions, session=session, root=tmp_path,
                           scope=scope, client=client)


def request(env, generation_id=None, **extra):
    return {"action": "session_scenario", "session_key": env.session.key,
            "generation_request_id": generation_id or str(uuid4()), **extra}


async def generate(env, req=None, *, scope=None, client_id="u1"):
    return await env.planning.handle(env.ch, env.connection, client_id,
                                     scope or env.scope, req or request(env))


def records(env):
    return env.sessions.read_session_file(env.session.key)["metadata"].get("scenario_generations", [])


async def submit(env, req, *, client_id="u1"):
    await env.planning.submit(env.ch, env.connection, client_id,
                              {"type": "planning", "request_id": "rpc-test", **req})
    await asyncio.gather(*list(env.planning.tasks))
    return [json.loads(call.args[0]) for call in env.connection.send.await_args_list
            if json.loads(call.args[0])["event"] == "planning_response"][-1]


async def test_dispatch_uses_same_chat_history_scope_and_does_not_attach(env):
    other_chat = str(uuid4())
    env.ch._attach(env.connection, other_chat)
    env.ch._conn_default[env.connection] = other_chat
    before_subs = {key: set(value) for key, value in env.ch._subs.items()}
    before_connections = {key: set(value) for key, value in env.ch._conn_chats.items()}
    before_files = set(env.sessions.sessions_dir.glob("*.jsonl"))
    binding = copy.deepcopy(env.session.metadata["session_artifacts"])
    task = env.root / binding["task_path"]
    task.write_text("人工任务草稿", encoding="utf-8")
    placeholder = env.root / binding["output_dir"] / "scenario.txt"
    placeholder_bytes = placeholder.read_bytes()
    req = request(env, content="UNTRUSTED-REQUEST-CONTENT", output_dir="../private")
    result = await generate(env, req)
    assert result == {"session_key": env.session.key, "output_dir": binding["output_dir"],
                      "generation_request_id": req["generation_request_id"], "status": "dispatched"}
    message = await env.ch.bus.consume_inbound()
    assert message.channel == "websocket" and message.chat_id == env.session.key.split(":", 1)[1]
    assert message.metadata["workspace_scope"] == env.scope.metadata()
    assert message.metadata["webui"] is True
    assert req["generation_request_id"] in json.dumps(message.metadata)
    assert binding["task_path"] in message.content and "已有对话" in message.content
    assert "不覆盖 coa.md 或 source.json" in message.content
    assert "UNTRUSTED-REQUEST-CONTENT" not in message.content
    assert "../private" not in message.content
    assert env.ch._subs == before_subs and env.ch._conn_chats == before_connections
    assert env.ch._conn_default[env.connection] == other_chat
    env.ch._hydrate_after_subscribe.assert_not_awaited()
    assert set(env.sessions.sessions_dir.glob("*.jsonl")) == before_files
    assert env.session.metadata["session_artifacts"] == binding
    assert "planning_source" not in env.session.metadata
    assert task.read_text(encoding="utf-8") == "人工任务草稿"
    assert placeholder.read_bytes() == placeholder_bytes  # dispatched != generated
    assert env.session.messages[0]["content"] == "已有任务对话：侦察后返航"
    assert set(records(env)[0]) == {"generation_request_id", "status", "created_at"}
    assert "人工任务草稿" not in json.dumps(records(env))
    env.client.prepare.assert_not_awaited()
    env.client.request.assert_not_awaited()


@pytest.mark.parametrize("mode,strategy,runtime", [
    ("ir_compile", "react", False),
    ("llm_from_ir", "react", False),
    ("llm_from_ir", "react", True),
    *(("llm_direct", strategy, runtime)
      for strategy in CODEGEN_STRATEGIES for runtime in (False, True)),
])
async def test_explicit_options_dispatch_and_persist_without_saving_runtime_permission(
    env, mode, strategy, runtime,
):
    options = {"generation_mode": mode, "codegen_strategy": strategy, "runtime_validate": runtime}
    req = request(env, scenario_options=options)
    artifact_binding = copy.deepcopy(env.session.metadata["session_artifacts"])
    result = await generate(env, req)
    assert result["status"] == "dispatched"
    message = await env.ch.bus.consume_inbound()
    assert message.chat_id == env.session.key.split(":", 1)[1]
    assert message.metadata[OPTIONS_KEY] == options
    assert message.metadata["workspace_scope"] == env.scope.metadata()
    saved = env.sessions.read_session_file(env.session.key)["metadata"]
    assert saved[OPTIONS_KEY] == {**options, "runtime_validate": False}
    assert saved["session_artifacts"] == artifact_binding
    assert "planning_source" not in saved
    record = records(env)[0]
    assert set(record) == {"generation_request_id", "status", "created_at", "scenario_options"}
    assert record["scenario_options"] == options
    assert record["generation_request_id"] == req["generation_request_id"]
    assert record["status"] == "dispatched"
    # Transport metadata cannot change the durable preference or the idempotency binding.
    message.metadata[OPTIONS_KEY]["codegen_strategy"] = "changed-by-consumer"
    assert env.session.metadata[OPTIONS_KEY] == {**options, "runtime_validate": False}
    assert env.session.metadata["scenario_generations"][0]["scenario_options"] == options
    env.client.prepare.assert_not_awaited()
    env.client.request.assert_not_awaited()


@pytest.mark.parametrize("runtime", [False, True])
async def test_explicit_options_idempotency_survives_session_and_gateway_reload(env, runtime):
    req = request(env, scenario_options={
        "generation_mode": "llm_direct", "codegen_strategy": "verify", "runtime_validate": runtime,
    })
    first = await generate(env, req)
    before = env.sessions._get_session_path(env.session.key).read_bytes()
    assert await generate(env, copy.deepcopy(req)) == first
    env.sessions.invalidate(env.session.key)
    env.planning = PlanningGateway(PlanningConfig(enabled=True), client=env.client)
    assert await generate(env, copy.deepcopy(req)) == first
    assert env.ch.bus.inbound_size == 1 and len(records(env)) == 1
    assert env.sessions._get_session_path(env.session.key).read_bytes() == before


@pytest.mark.parametrize("changed", [
    {"generation_mode": "llm_direct", "codegen_strategy": "breadth", "runtime_validate": False},
    {"generation_mode": "llm_from_ir", "codegen_strategy": "react", "runtime_validate": False},
    {"generation_mode": "llm_direct", "codegen_strategy": "react", "runtime_validate": True},
])
async def test_same_generation_id_with_different_options_conflicts_before_dispatch(env, changed):
    req = request(env, scenario_options={"generation_mode": "llm_direct"})
    await generate(env, req)
    before = env.sessions._get_session_path(env.session.key).read_bytes()
    env.sessions.invalidate(env.session.key)
    env.planning = PlanningGateway(PlanningConfig(enabled=True), client=env.client)
    with pytest.raises(PlanningClientError) as error:
        await generate(env, {**req, "scenario_options": changed})
    assert error.value.code == "idempotency_conflict" and error.value.status == 409
    assert env.ch.bus.inbound_size == 1 and len(records(env)) == 1
    assert env.sessions._get_session_path(env.session.key).read_bytes() == before
    assert records(env)[0]["scenario_options"] == validate_scenario_options(req["scenario_options"])


async def test_legacy_generation_id_cannot_be_rebound_to_explicit_options(env):
    req = request(env)
    await generate(env, req)
    before = records(env)
    with pytest.raises(PlanningClientError) as error:
        await generate(env, {**req, "scenario_options": {"generation_mode": "llm_direct"}})
    assert error.value.code == "idempotency_conflict"
    assert records(env) == before and env.ch.bus.inbound_size == 1


async def test_next_generation_inherits_mode_strategy_but_not_runtime_permission(env):
    first_req = request(env, scenario_options={
        "generation_mode": "llm_direct", "codegen_strategy": "self-ask", "runtime_validate": True,
    })
    await generate(env, first_req)
    first = await env.ch.bus.consume_inbound()
    assert first.metadata[OPTIONS_KEY]["runtime_validate"] is True
    second_req = request(env)
    assert (await generate(env, second_req))["status"] == "dispatched"
    second = await env.ch.bus.consume_inbound()
    expected = {"generation_mode": "llm_direct", "codegen_strategy": "self-ask", "runtime_validate": False}
    assert second.metadata[OPTIONS_KEY] == expected
    assert records(env)[1]["scenario_options"] == expected
    assert env.sessions.read_session_file(env.session.key)["metadata"][OPTIONS_KEY] == expected
    assert (await generate(env, second_req))["status"] == "dispatched"
    assert env.ch.bus.inbound_size == 0


@pytest.mark.parametrize("options", [
    None, [], "not-an-object",
    {"generation_mode": "unknown"},
    {"codegen_strategy": "unknown"},
    {"runtime_validate": 1},
    {"runtime_validate": "true"},
    {"generation_mode": "ir_compile", "runtime_validate": True},
    {"instructions": "UNTRUSTED-OPTION-CONTENT"},
    *(({"generation_mode": mode, "codegen_strategy": strategy})
      for mode in ("ir_compile", "llm_from_ir") for strategy in CODEGEN_STRATEGIES[1:]),
])
async def test_invalid_options_are_rejected_by_rpc_without_dispatch_or_storage(env, options):
    before = env.sessions._get_session_path(env.session.key).read_bytes()
    before_files = set(env.root.rglob("*"))
    response = await submit(env, request(env, scenario_options=options))
    assert response["ok"] is False
    assert response["error"]["code"] == "invalid_scenario_options"
    assert "UNTRUSTED-OPTION-CONTENT" not in json.dumps(response)
    assert records(env) == [] and env.ch.bus.inbound_size == 0
    assert env.sessions._get_session_path(env.session.key).read_bytes() == before
    assert set(env.root.rglob("*")) == before_files
    env.client.prepare.assert_not_awaited()
    env.client.request.assert_not_awaited()


async def test_same_request_is_idempotent_even_after_gateway_restart(env):
    req = request(env)
    first = await generate(env, req)
    assert await generate(env, req) == first
    assert env.ch.bus.inbound_size == 1 and len(records(env)) == 1
    env.sessions.invalidate(env.session.key)
    env.planning = PlanningGateway(PlanningConfig(enabled=True), client=env.client)
    assert await generate(env, req) == first
    assert env.ch.bus.inbound_size == 1 and len(records(env)) == 1


async def test_same_id_can_dispatch_independently_in_another_session(env):
    generation_id = str(uuid4())
    await generate(env, request(env, generation_id))
    chat_id = str(uuid4())
    env.ch._workspaces.persist_scope(chat_id, env.scope)
    other = env.sessions.get_or_create(f"websocket:{chat_id}")
    ensure_session_artifacts(other, env.root)
    env.sessions.save(other)
    result = await generate(env, request(env, generation_id, session_key=other.key))
    assert result["status"] == "dispatched"
    assert env.ch.bus.inbound_size == 2


@pytest.mark.parametrize("failure", ["unconfirmed", "exception_after_publish"])
async def test_interrupted_publication_is_persisted_and_never_retried(env, failure):
    req = request(env)
    if failure == "unconfirmed":
        env.ch._dispatch_envelope = AsyncMock(return_value=None)
    else:
        original = env.ch._handle_message

        async def uncertain(**kwargs):
            await original(**kwargs)
            raise RuntimeError("uncertain publication; PRIVATE-ERROR")

        env.ch._handle_message = AsyncMock(side_effect=uncertain)
    first = await generate(env, req)
    assert first["status"] == "interrupted"
    assert records(env)[0]["status"] == "interrupted"
    assert await generate(env, req) == first
    assert "PRIVATE-ERROR" not in json.dumps(records(env))
    if failure == "unconfirmed":
        env.ch._dispatch_envelope.assert_awaited_once()
    else:
        env.ch._handle_message.assert_awaited_once()
        assert env.ch.bus.inbound_size == 1


async def test_final_status_save_failure_returns_durable_interrupted(env, monkeypatch):
    req = request(env)
    save = env.sessions.save

    def fail_final(session, **kwargs):
        if session.metadata.get("scenario_generations", [{}])[-1].get("status") == "dispatched":
            raise OSError("disk unavailable")
        return save(session, **kwargs)

    monkeypatch.setattr(env.sessions, "save", fail_final)
    result = await generate(env, req)
    assert result["status"] == "interrupted" and records(env)[0]["status"] == "interrupted"
    assert await generate(env, req) == result
    assert env.ch.bus.inbound_size == 1


async def test_failure_to_persist_before_dispatch_never_publishes(env, monkeypatch):
    monkeypatch.setattr(env.sessions, "save", MagicMock(side_effect=OSError("disk unavailable")))
    with pytest.raises(OSError):
        await generate(env)
    assert env.ch.bus.inbound_size == 0


async def test_cancelled_publication_remains_interrupted(env):
    entered = asyncio.Event()

    async def blocked(*_args):
        entered.set()
        await asyncio.Future()

    env.ch._dispatch_envelope = AsyncMock(side_effect=blocked)
    req = request(env)
    task = asyncio.create_task(generate(env, req))
    await entered.wait()
    assert records(env)[0]["status"] == "interrupted"
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert (await generate(env, req))["status"] == "interrupted"
    env.ch._dispatch_envelope.assert_awaited_once()


async def test_late_dispatch_result_does_not_replace_another_generation(env):
    entered, release = asyncio.Event(), asyncio.Event()

    async def blocked(*_args):
        entered.set()
        await release.wait()
        return True

    env.ch._dispatch_envelope = AsyncMock(side_effect=blocked)
    first = asyncio.create_task(generate(env))
    await entered.wait()
    replacement = {"generation_request_id": str(uuid4()), "status": "interrupted",
                   "created_at": "2026-11-26T00:00:00Z"}
    env.session.metadata["scenario_generations"] = [replacement.copy()]
    env.sessions.save(env.session)
    release.set()
    assert (await first)["status"] == "interrupted"
    assert records(env) == [replacement]


async def test_concurrent_duplicates_dispatch_only_once(env):
    req = request(env)
    first, second = await asyncio.gather(generate(env, req), generate(env, req))
    assert first == second
    assert env.ch.bus.inbound_size == 1 and len(records(env)) == 1


@pytest.mark.parametrize("busy", ["runtime", "pending", "queued"])
async def test_busy_session_rejects_new_request_without_record(env, monkeypatch, busy):
    if busy == "runtime":
        monkeypatch.setattr("nanobot.session.webui_turns.websocket_turn_wall_started_at", lambda _: 123.0)
    elif busy == "pending":
        env.session.metadata["pending_user_turn"] = {"user_message_index": 0}
        env.sessions.save(env.session)
    else:
        await env.ch.bus.publish_inbound(InboundMessage(
            channel="websocket", sender_id="u1", chat_id=env.session.key.split(":", 1)[1], content="queued"))
    with pytest.raises(PlanningClientError) as error:
        await generate(env)
    assert error.value.code == "busy" and records(env) == []


async def test_different_late_request_cannot_overwrite_pending_generation(env):
    first = request(env)
    await generate(env, first)
    with pytest.raises(PlanningClientError) as error:
        await generate(env)
    assert error.value.code == "busy"
    assert len(records(env)) == 1
    assert records(env)[0]["generation_request_id"] == first["generation_request_id"]
    assert (await generate(env, first))["status"] == "dispatched"


@pytest.mark.parametrize("mismatch", ["workspace", "mode", "missing_saved", "stale_saved"])
async def test_strict_saved_workspace_comparison(env, mismatch):
    scope = env.scope
    if mismatch == "workspace":
        other = env.root / "other"
        other.mkdir()
        scope = build_workspace_scope(other, "restricted", source_channel="websocket")
    elif mismatch == "mode":
        scope = build_workspace_scope(env.root, "full", source_channel="websocket")
    elif mismatch == "missing_saved":
        env.session.metadata.pop("workspace_scope")
        env.sessions.save(env.session)
    else:
        env.session.metadata["workspace_scope"]["project_path"] = str(env.root / "missing")
        env.sessions.save(env.session)
    before = set(env.root.rglob("*"))
    with pytest.raises(PlanningClientError) as error:
        await generate(env, scope=scope)
    assert error.value.code == "workspace_rejected"
    assert set(env.root.rglob("*")) == before
    assert env.ch.bus.inbound_size == 0 and records(env) == []


@pytest.mark.parametrize("invalid", ["missing", "non_websocket", "legacy", "cache_only"])
async def test_existing_bound_websocket_sessions_only(env, monkeypatch, invalid):
    req = request(env)
    if invalid == "missing":
        req["session_key"] = f"websocket:{uuid4()}"
    elif invalid == "non_websocket":
        req["session_key"] = "telegram:123"
    elif invalid == "legacy":
        env.session.metadata.pop("session_artifacts")
        env.sessions.save(env.session)
    else:
        env.sessions._get_session_path(env.session.key).unlink()
    monkeypatch.setattr(env.sessions, "get_or_create", lambda *_: pytest.fail("must not create a session"))
    before = set(env.root.rglob("*"))
    with pytest.raises(PlanningClientError) as error:
        await generate(env, req)
    assert error.value.code in {"not_found", "invalid_request", "legacy_session"}
    assert set(env.root.rglob("*")) == before and env.ch.bus.inbound_size == 0


@pytest.mark.parametrize("generation_id", ["bad", "../path", 123, None])
async def test_uuid_request_validation(env, generation_id):
    req = request(env)
    req["generation_request_id"] = generation_id
    response = await submit(env, req)
    assert response["ok"] is False and response["error"]["code"] == "invalid_id"
    assert records(env) == [] and env.ch.bus.inbound_size == 0


async def test_rpc_authorization_and_payload_limit_are_retained(env):
    response = await submit(env, request(env), client_id="denied")
    assert response["ok"] is False and response["error"]["code"] == "forbidden"
    response = await submit(env, request(env, excess="x" * (env.planning.config.max_payload_bytes + 256 * 1024)))
    assert response["ok"] is False and response["error"]["code"] == "payload_too_large"
    assert records(env) == [] and env.ch.bus.inbound_size == 0


async def test_rpc_cross_scope_and_local_workspace_controls_are_enforced(env, monkeypatch):
    other = env.root / "other-project"
    other.mkdir()
    other_scope = build_workspace_scope(other, "restricted", source_channel="websocket")
    req = request(env, workspace_scope=other_scope.metadata())
    response = await submit(env, req)
    assert response["ok"] is False and response["error"]["code"] == "workspace_rejected"
    monkeypatch.setattr(env.ch, "_workspace_controls_available", lambda _: False)
    response = await submit(env, req)
    assert response["ok"] is False and response["error"]["code"] == "workspace_rejected"
    assert response["error"]["status"] == 403
    assert records(env) == [] and env.ch.bus.inbound_size == 0


async def test_list_api_exposes_binding_without_raw_metadata_and_requires_auth(env):
    env.session.metadata["private_secret"] = "DO-NOT-LIST-THIS"
    env.sessions.save(env.session)
    url = "/api/sessions"
    response = await env.ch.gateway.http.dispatch(env.connection, Request(url, Headers()))
    assert response.status_code == 401
    token = env.ch.gateway.tokens.issue_token(600, api_token=True)
    response = await env.ch.gateway.http.dispatch(
        env.connection, Request(url, Headers({"Authorization": f"Bearer {token}"})))
    assert response.status_code == 200
    row = json.loads(response.body)["sessions"][0]
    assert row["task_binding"] == {"has_artifacts": True}
    assert "path" not in row and "metadata" not in row
    assert b"DO-NOT-LIST-THIS" not in response.body
    assert env.session.metadata["session_artifacts"]["output_dir"].encode() not in response.body


async def test_artifact_http_still_requires_authentication(env):
    url = f"/api/sessions/{quote(env.session.key, safe='')}/artifacts"
    response = await env.ch.gateway.http.dispatch(env.connection, Request(url, Headers()))
    assert response.status_code == 401
    token = env.ch.gateway.tokens.issue_token(600, api_token=True)
    response = await env.ch.gateway.http.dispatch(
        env.connection, Request(url, Headers({"Authorization": f"Bearer {token}"})))
    assert response.status_code == 200
    payload = json.loads(response.body)
    assert payload["planning"] is None  # GET never fabricates a plan binding.
    assert records(env) == [] and env.ch.bus.inbound_size == 0


async def test_generation_record_limit_never_evicts_idempotency_keys(env):
    env.session.metadata["scenario_generations"] = [
        {"generation_request_id": str(uuid4()), "status": "interrupted", "created_at": "2026-11-26"}
        for _ in range(64)
    ]
    env.sessions.save(env.session)
    old = records(env)
    with pytest.raises(PlanningClientError) as error:
        await generate(env)
    assert error.value.code == "generation_limit" and records(env) == old
    result = await generate(env, request(env, old[0]["generation_request_id"]))
    assert result["status"] == "interrupted" and env.ch.bus.inbound_size == 0


async def test_frozen_coa_is_used_and_never_overwritten_or_replanned(env):
    handoff_id, chat_id = str(uuid4()), str(uuid4())
    folder = f"scenarios/{handoff_id}"
    markdown = "# 固定 COA\n仅侦察和返航，不恢复未选行动。\n"
    source = {"plan_id": str(uuid4()), "revision": 2, "handoff_id": handoff_id,
              "chat_id": chat_id, "coa_path": f"{folder}/coa.md", "output_dir": folder,
              "content_hash": digest(markdown), "snapshot_hash": digest(markdown),
              "selected_task_ids": ["P:U:0"], "created_at": "2026-11-26", "status": "dispatched"}
    env.planning.store.create_handoff(env.root, source, markdown)
    env.planning.ensure_session(env.ch, source, env.scope)
    env.session = env.sessions.get_or_create(f"websocket:{chat_id}")
    before = {name: (env.root / folder / name).read_bytes() for name in ("coa.md", "source.json")}
    binding = copy.deepcopy(env.session.metadata["planning_source"])
    result = await generate(env)
    assert result["output_dir"] == folder and result["status"] == "dispatched"
    message = await env.ch.bus.consume_inbound()
    assert source["coa_path"] in message.content and "不恢复未选行动" in message.content
    assert message.chat_id == chat_id
    assert env.session.metadata["planning_source"] == binding
    assert all((env.root / folder / name).read_bytes() == value for name, value in before.items())
    env.client.prepare.assert_not_awaited()
    env.client.request.assert_not_awaited()


@pytest.mark.parametrize("corruption", ["path", "uuid", "revision", "snapshot"])
async def test_invalid_planning_binding_or_snapshot_is_rejected(env, corruption):
    handoff_id = str(uuid4())
    folder = f"scenarios/{handoff_id}"
    directory = env.root / folder
    directory.mkdir(parents=True)
    markdown = "# frozen COA\n"
    (directory / "coa.md").write_text(markdown, encoding="utf-8")
    env.session.metadata["planning_source"] = {
        "plan_id": str(uuid4()), "revision": 1, "handoff_id": handoff_id,
        "output_dir": folder, "coa_path": f"{folder}/coa.md", "snapshot_hash": digest(markdown),
    }
    env.session.metadata["session_artifacts"] = {
        "schema_version": 1, "output_dir": folder, "task_path": f"{folder}/task.md",
    }
    if corruption == "path":
        env.session.metadata["planning_source"]["coa_path"] = "../private.md"
    elif corruption == "uuid":
        env.session.metadata["planning_source"]["handoff_id"] = str(uuid4())
    elif corruption == "revision":
        env.session.metadata["planning_source"]["revision"] = True
    else:
        (directory / "coa.md").write_text("changed", encoding="utf-8")
    env.sessions.save(env.session)
    before = set(env.root.rglob("*"))
    with pytest.raises(PlanningClientError):
        await generate(env)
    assert records(env) == [] and env.ch.bus.inbound_size == 0
    assert set(env.root.rglob("*")) == before
