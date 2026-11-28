"""Offline contracts for finite preferences and WebSocket session propagation."""
from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from nanobot.bus.queue import MessageBus
from nanobot.channels.websocket import WebSocketChannel, WebSocketConfig
from nanobot.session.manager import SessionManager
from nanobot.webui.gateway_services import build_gateway_services
from nanobot.webui.scenario_options import (
    CODEGEN_STRATEGIES,
    GENERATION_MODES,
    ScenarioOptionsError,
    bind_scenario_options,
    get_scenario_options,
    validate_scenario_options,
)
from nanobot.webui.scenario_options import (
    SCENARIO_OPTIONS_METADATA_KEY as KEY,
)
from nanobot.webui.session_artifacts import session_artifact_runtime_lines


@pytest.mark.parametrize("mode", GENERATION_MODES)
def test_defaults_never_enable_runtime(mode):
    assert validate_scenario_options({"generation_mode": mode}) == {
        "generation_mode": mode, "codegen_strategy": "react", "runtime_validate": False,
    }
    assert validate_scenario_options({}) == {
        "generation_mode": "ir_compile", "codegen_strategy": "react", "runtime_validate": False,
    }


@pytest.mark.parametrize("strategy", CODEGEN_STRATEGIES)
@pytest.mark.parametrize("runtime", [False, True])
def test_all_direct_strategies_are_finite_and_runtime_explicit(strategy, runtime):
    options = {"generation_mode": "llm_direct", "codegen_strategy": strategy,
               "runtime_validate": runtime}
    assert validate_scenario_options(options) == options


@pytest.mark.parametrize("value,reason", [
    (None, "malformed"), ([], "malformed"), ("secret instructions", "malformed"),
    ({"generation_mode": "unknown-secret"}, "unknown_generation_mode"),
    ({"generation_mode": []}, "unknown_generation_mode"),
    ({"generation_mode": True}, "unknown_generation_mode"),
    ({"codegen_strategy": "unknown-secret"}, "unknown_codegen_strategy"),
    ({"codegen_strategy": {}}, "unknown_codegen_strategy"),
    ({"runtime_validate": 1}, "invalid_runtime_validate"),
    ({"runtime_validate": 0}, "invalid_runtime_validate"),
    ({"runtime_validate": "false"}, "invalid_runtime_validate"),
    ({"runtime_validate": None}, "invalid_runtime_validate"),
    ({"runtime_validate": True}, "runtime_requires_llm"),
    ({"maxbudget": 10}, "unknown_fields"),
    ({"output_path": "private-secret"}, "unknown_fields"),
    ({"api_key": "private-secret"}, "unknown_fields"),
    ({"keys": "private-secret"}, "unknown_fields"),
    ({"instructions": "private-secret"}, "unknown_fields"),
])
def test_invalid_options_never_echo_arbitrary_fields_or_values(value, reason):
    with pytest.raises(ScenarioOptionsError) as error:
        validate_scenario_options(value)
    assert error.value.reason == reason
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("mode", ["ir_compile", "llm_from_ir"])
@pytest.mark.parametrize("strategy", CODEGEN_STRATEGIES[1:])
def test_nonreact_requires_direct(mode, strategy):
    with pytest.raises(ScenarioOptionsError, match="requires llm_direct"):
        validate_scenario_options({"generation_mode": mode, "codegen_strategy": strategy})


def test_metadata_binding_preserves_legacy_and_copies_only_finite_options():
    message, session = {}, {"api_key": "private-secret", "instructions": "private-secret"}
    assert bind_scenario_options(message, session) is None
    assert message == {} and KEY not in session
    options = bind_scenario_options(message, session, scenario_options={"generation_mode": "llm_direct"})
    assert set(options) == {"generation_mode", "codegen_strategy", "runtime_validate"}
    assert "private-secret" not in json.dumps(message)
    message[KEY]["runtime_validate"] = True
    assert session[KEY]["runtime_validate"] is False
    inherited = {}
    assert bind_scenario_options(inherited, session) == options
    inherited[KEY]["codegen_strategy"] = "verify"
    assert session[KEY]["codegen_strategy"] == "react"
    bind_scenario_options({}, session, scenario_options={})
    assert get_scenario_options(session)["generation_mode"] == "ir_compile"
    assert get_scenario_options({"planning_source": {KEY: options}}) is None


def test_runtime_line_has_only_validated_options_even_without_draft(tmp_path):
    options = validate_scenario_options({"generation_mode": "llm_direct", "codegen_strategy": "verify"})
    metadata = {KEY: options, "api_key": "private-secret", "instructions": "private-secret"}
    lines = session_artifact_runtime_lines(f"websocket:{uuid4()}", metadata, tmp_path)
    assert len(lines) == 1 and "scenario generation must call nl_to_afsim" in lines[0]
    assert "not legacy afsim_generate/afsim_agent_loop/scenario_compile" in lines[0]
    assert json.loads(lines[0].split(": ", 1)[1]) == options
    assert "private-secret" not in lines[0]
    assert "runtime_verified" not in lines[0]
    metadata[KEY] = {**options, "instructions": "private-secret"}
    assert session_artifact_runtime_lines(f"websocket:{uuid4()}", metadata, tmp_path) == []
    metadata[KEY] = {"generation_mode": "private-secret"}
    assert session_artifact_runtime_lines(f"websocket:{uuid4()}", metadata, tmp_path) == []


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("nanobot.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")
    sessions = SessionManager(tmp_path)
    bus = MessageBus()
    config = WebSocketConfig(allow_from=["allowed"], websocket_requires_token=False)
    gateway = build_gateway_services(
        config=config, bus=bus, session_manager=sessions, static_dist_path=None,
        workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    channel = WebSocketChannel(config, bus, gateway=gateway)
    connection = MagicMock()
    connection.send = AsyncMock()
    connection.remote_address = ("127.0.0.1", 12345)
    channel._hydrate_after_subscribe = AsyncMock()
    channel._transcripts.append_user_message = MagicMock()
    return SimpleNamespace(channel=channel, bus=bus, sessions=sessions, connection=connection, root=tmp_path)


async def send(env, chat_id, *, client="allowed", **fields):
    return await env.channel._dispatch_envelope(env.connection, client, {
        "type": "message", "chat_id": chat_id, "content": "用户原文", "webui": True, **fields,
    })


async def test_websocket_saves_inherits_and_resets_options_without_changing_content(environment):
    env = environment
    chat_id = str(uuid4())
    selected = {"generation_mode": "llm_direct", "codegen_strategy": "self-ask"}
    assert await send(env, chat_id, scenario_options=selected) is True
    first = await env.bus.consume_inbound()
    expected = validate_scenario_options(selected)
    assert first.content == "用户原文" and first.metadata[KEY] == expected
    disk = env.sessions.read_session_file(f"websocket:{chat_id}")
    assert disk["metadata"][KEY] == expected
    transcript = env.channel._transcripts.append_user_message.call_args
    assert transcript.args[1] == "用户原文" and transcript.kwargs["metadata"][KEY] == expected
    await send(env, chat_id)
    inherited = await env.bus.consume_inbound()
    assert inherited.metadata[KEY] == expected
    other_id = str(uuid4())
    await send(env, other_id)
    other = await env.bus.consume_inbound()
    assert KEY not in other.metadata
    assert KEY not in env.sessions.get_or_create(f"websocket:{other_id}").metadata
    await send(env, chat_id, scenario_options={})
    reset = await env.bus.consume_inbound()
    assert reset.metadata[KEY] == validate_scenario_options({})
    assert env.sessions.read_session_file(f"websocket:{chat_id}")["metadata"][KEY] == reset.metadata[KEY]


@pytest.mark.parametrize("options", [None, {"api_key": "private-secret"},
                                      {"generation_mode": "private-secret"},
                                      {"codegen_strategy": "verify"}, {"runtime_validate": True}])
async def test_invalid_websocket_options_do_not_dispatch_or_persist(environment, options):
    env = environment
    chat_id = str(uuid4())
    session = env.sessions.get_or_create(f"websocket:{chat_id}")
    bind_scenario_options({}, session.metadata, scenario_options={"generation_mode": "llm_from_ir"})
    env.sessions.save(session)
    before = env.sessions.read_session_file(session.key)
    env.channel._handle_message = AsyncMock()
    await send(env, chat_id, scenario_options=options)
    env.channel._handle_message.assert_not_awaited()
    env.channel._transcripts.append_user_message.assert_not_called()
    assert env.sessions.read_session_file(session.key) == before
    event = json.loads(env.connection.send.await_args.args[0])
    assert event["detail"] == "invalid_scenario_options"
    assert "private-secret" not in json.dumps(event)


async def test_runtime_permission_is_not_reused_by_the_next_turn(environment):
    env = environment
    chat_id = str(uuid4())
    await send(env, chat_id, scenario_options={"generation_mode": "llm_direct", "runtime_validate": True})
    first = await env.bus.consume_inbound()
    assert first.metadata[KEY]["runtime_validate"] is True
    assert env.sessions.read_session_file(f"websocket:{chat_id}")["metadata"][KEY]["runtime_validate"] is False
    await send(env, chat_id)
    second = await env.bus.consume_inbound()
    assert second.metadata[KEY]["generation_mode"] == "llm_direct"
    assert second.metadata[KEY]["runtime_validate"] is False


async def test_invalid_saved_preferences_are_rejected_without_leakage(environment):
    env = environment
    session = env.sessions.get_or_create(f"websocket:{uuid4()}")
    session.metadata[KEY] = {"api_key": "private-secret"}
    env.sessions.save(session)
    env.channel._handle_message = AsyncMock()
    await send(env, session.key.removeprefix("websocket:"))
    env.channel._handle_message.assert_not_awaited()
    event = json.loads(env.connection.send.await_args.args[0])
    assert event["detail"] == "invalid_scenario_options" and "private-secret" not in json.dumps(event)


async def test_denied_client_cannot_read_inherit_or_save_options(environment):
    env = environment
    session = env.sessions.get_or_create(f"websocket:{uuid4()}")
    session.metadata[KEY] = validate_scenario_options({"generation_mode": "llm_direct"})
    env.sessions.save(session)
    saved = dict(session.metadata[KEY])
    # Malformed saved metadata would emit an options error if a denied client read it.
    session.metadata[KEY] = {"api_key": "private-secret"}
    env.channel._handle_message = AsyncMock()
    await send(env, session.key.removeprefix("websocket:"), client="denied")
    assert KEY not in env.channel._handle_message.await_args.kwargs["metadata"]
    env.connection.send.assert_not_awaited()
    session.metadata[KEY] = saved
    await send(env, session.key.removeprefix("websocket:"), client="denied",
               scenario_options={"generation_mode": "llm_direct", "codegen_strategy": "verify"})
    assert session.metadata[KEY] == saved
    assert KEY not in env.channel._handle_message.await_args.kwargs["metadata"]
    env.channel._transcripts.append_user_message.assert_not_called()
