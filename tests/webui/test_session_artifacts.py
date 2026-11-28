"""Offline session artifact regression tests; no model or simulator is invoked."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import quote
from uuid import uuid4

import pytest
from websockets.datastructures import Headers
from websockets.http11 import Request

from nanobot.bus.queue import MessageBus
from nanobot.channels.websocket import WebSocketChannel, WebSocketConfig
from nanobot.config.schema import PlanningConfig
from nanobot.security.workspace_access import default_workspace_scope
from nanobot.session.manager import Session, SessionManager
from nanobot.webui.gateway_services import build_gateway_services
from nanobot.webui.planning_client import PlanningClientError
from nanobot.webui.planning_store import PlanningStore, digest
from nanobot.webui.planning_ws import PlanningGateway
from nanobot.webui.session_artifacts import ensure_session_artifacts, session_artifact_runtime_lines


def test_agent_context_contains_only_bound_paths(tmp_path):
    session = Session(key=f"websocket:{uuid4()}")
    artifacts = ensure_session_artifacts(session, tmp_path)
    lines = session_artifact_runtime_lines(session.key, session.metadata, tmp_path)
    assert len(lines) == 1
    assert artifacts["task_path"] in lines[0]
    assert "not_inferred_from_file_existence" in lines[0]
    assert "尚未填写任务" not in lines[0]
    session.metadata["session_artifacts"]["task_path"] = "../private.txt"
    assert session_artifact_runtime_lines(session.key, session.metadata, tmp_path) == []


MARKDOWN = "# 冻结 COA v1\n仅执行侦察并返航。\n"
TASKS = [{"id": "P:U:0", "phase_id": "P", "phase_name": "侦察", "unit_id": "U",
          "unit_name": "单元", "action_index": 0, "text": "侦察并返航"}]


def prepared(markdown=MARKDOWN, selected=None):
    return {"markdown": markdown, "content_hash": digest(markdown), "coa": {},
            "tasks": copy.deepcopy(TASKS), "validation": {"passed": False},
            "snapshot_markdown": markdown, "snapshot_hash": digest(markdown),
            "selected_task_ids": ["P:U:0"], "selection_note": "离线测试"}


def completed(store, root):
    index = store.create(root, "本会话任务", str(uuid4()))
    job = {"job_id": str(uuid4()), "request_id": index["request_id"],
           "mission": index["mission"], "input_hash": index["input_hash"],
           "status": "completed", "logs": [],
           "result": {"markdown": MARKDOWN, "prepared": prepared()}}
    return store.update_job(root, index["plan_id"], job)


@pytest.fixture
def environment(tmp_path, monkeypatch):
    monkeypatch.setattr("nanobot.config.paths.get_data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr("nanobot.webui.workspaces.get_webui_dir", lambda: tmp_path / "webui")
    sessions = SessionManager(tmp_path)
    bus = MessageBus()
    config = WebSocketConfig(allow_from=["*"], websocket_requires_token=False)
    gateway = build_gateway_services(
        config=config, bus=bus, session_manager=sessions, static_dist_path=None,
        workspace_path=tmp_path, default_restrict_to_workspace=True,
        runtime_model_name=None, runtime_surface="browser", runtime_capabilities_overrides=None,
    )
    client = SimpleNamespace(prepare=AsyncMock(side_effect=prepared),
                             request=AsyncMock(side_effect=AssertionError("No remote calls")))
    planning = PlanningGateway(PlanningConfig(enabled=True), client=client)
    ch = WebSocketChannel(config, bus, gateway=replace(gateway, planning=planning))
    connection = MagicMock()
    connection.send = AsyncMock()
    connection.remote_address = ("127.0.0.1", 12345)
    ch._hydrate_after_subscribe = AsyncMock()
    token = ch.gateway.tokens.issue_token(600, api_token=True)
    return SimpleNamespace(ch=ch, connection=connection, planning=planning,
                           sessions=sessions, root=tmp_path, token=token,
                           scope=default_workspace_scope(tmp_path, restrict_to_workspace=True))


async def api(env, key, query="", *, auth=True):
    headers = Headers({"Authorization": f"Bearer {env.token}"}) if auth else Headers()
    request = Request(f"/api/sessions/{quote(key, safe='')}/artifacts{query}", headers)
    return await env.ch.gateway.http.dispatch(env.connection, request)


def body(response):
    assert response.status_code == 200, response.body
    return json.loads(response.body)


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes()
            for p in root.rglob("*") if p.is_file() and not p.is_symlink()}


async def new_chat(env):
    await env.ch._dispatch_envelope(env.connection, "u1", {"type": "new_chat"})
    events = [json.loads(call.args[0]) for call in env.connection.send.await_args_list]
    chat_id = [event["chat_id"] for event in events if event["event"] == "attached"][-1]
    return env.sessions.get_or_create(f"websocket:{chat_id}")


async def handoff(env):
    detail = completed(env.planning.store, env.root)
    request = {"action": "handoff", "plan_id": detail["plan"]["plan_id"], "revision": 1,
               "content_hash": detail["document"]["content_hash"],
               "handoff_id": str(uuid4()), "selected_task_ids": ["P:U:0"]}
    source = await env.planning.handle(env.ch, env.connection, "u1", env.scope, request)
    return source, request


async def test_new_chats_have_independent_drafts_and_preserve_event_order(environment):
    env = environment
    first, second = await new_chat(env), await new_chat(env)
    assert first.key != second.key
    for session in (first, second):
        artifacts = session.metadata["session_artifacts"]
        expected = f"scenarios/sessions/{session.key.split(':', 1)[1]}"
        assert artifacts == {"schema_version": 1, "task_path": f"{expected}/task.md",
                             "output_dir": expected}
        assert session.metadata["workspace_scope"] == env.scope.metadata()
        assert "任务草稿" in (env.root / artifacts["task_path"]).read_text(encoding="utf-8")
        lines = (env.root / expected / "scenario.txt").read_text(encoding="utf-8").splitlines()
        assert lines and all(line.startswith("#") for line in lines)
        assert "待生成" in lines[0] and "尚未" in lines[1]
        payload = body(await api(env, session.key))
        assert payload["empty"] is False and payload["planning"] is None
        assert payload["scenario_paths"] == [f"{expected}/scenario.txt"]
        assert env.sessions.read_session_file(session.key)["metadata"] == session.metadata
    events = [json.loads(call.args[0])["event"] for call in env.connection.send.await_args_list]
    assert events == ["attached", "session_updated", "attached", "session_updated"]
    assert env.ch._hydrate_after_subscribe.await_count == 2
    assert env.ch.bus.inbound_size == 0


async def test_ensure_does_not_overwrite_existing_drafts_or_rebind(environment):
    env = environment
    session = await new_chat(env)
    binding = copy.deepcopy(session.metadata["session_artifacts"])
    task = env.root / binding["task_path"]
    scenario = env.root / binding["output_dir"] / "scenario.txt"
    task.write_text("人工任务修订", encoding="utf-8")
    scenario.write_text("人工想定修订", encoding="utf-8")
    before = snapshot(env.root)
    for _ in range(2):
        assert ensure_session_artifacts(session, env.root) == binding
    assert snapshot(env.root) == before
    scenario.unlink()
    ensure_session_artifacts(session, env.root)
    assert task.read_text(encoding="utf-8") == "人工任务修订"
    assert "待生成" in scenario.read_text(encoding="utf-8")


async def test_handoff_offline_history_defaults_to_bound_v1_and_can_read_v2(environment, monkeypatch):
    env = environment
    source, request = await handoff(env)
    key = f'websocket:{source["chat_id"]}'
    session = env.sessions.get_or_create(key)
    assert session.metadata["session_artifacts"]["output_dir"] == source["output_dir"]
    task = env.root / source["output_dir"] / "task.md"
    assert source["coa_path"] in task.read_text(encoding="utf-8")
    assert (env.root / source["coa_path"]).read_text(encoding="utf-8") == MARKDOWN
    changed = MARKDOWN.replace("v1", "v2") + "新版本修改。\n"
    env.planning.store.save(env.root, source["plan_id"], 1, changed, prepared(changed))
    unrelated = completed(env.planning.store, env.root)["plan"]["plan_id"]
    task.write_text("保留人工任务草稿", encoding="utf-8")
    before = snapshot(env.root)
    env.planning.client.prepare.side_effect = PlanningClientError("service_unavailable", "离线")
    assert await env.planning.handle(env.ch, env.connection, "u1", env.scope, request) == source
    assert env.ch.bus.inbound_size == 1  # Only the original handoff was dispatched.
    await env.planning.close()
    env.ch.gateway = replace(env.ch.gateway, planning=None)
    monkeypatch.setattr(PlanningStore, "list", MagicMock(side_effect=AssertionError("No workspace scan")))
    payload = body(await api(env, key))
    planning = payload["planning"]
    assert planning["plan_id"] == source["plan_id"]
    assert planning["bound_revision"] == 1 and planning["latest_revision"] == 2
    assert planning["mission"] == "本会话任务"
    assert planning["document"]["markdown"] == MARKDOWN
    assert [v["revision"] for v in planning["versions"]] == [1, 2]
    assert planning["versions"][1]["content_hash"] == digest(changed)
    assert all(set(version) == {"revision", "created_at", "content_hash"}
               for version in planning["versions"])
    assert payload["scenario_paths"] == [f'{source["output_dir"]}/scenario.txt']
    assert body(await api(env, key, "?revision=2"))["planning"]["document"]["markdown"] == changed
    assert body(await api(env, key, "?revision=1"))["planning"]["bound_revision"] == 1
    assert body(await api(env, key, f"?revision=2&plan_id={unrelated}"))["planning"]["plan_id"] == source["plan_id"]
    assert snapshot(env.root) == before
    assert session.metadata["planning_source"]["revision"] == 1
    env.planning.client.request.assert_not_awaited()


async def test_interrupted_handoff_artifacts_are_idempotent_without_replay(environment, monkeypatch):
    env = environment
    dispatch = AsyncMock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(env.ch, "_dispatch_envelope", dispatch)
    source, request = await handoff(env)
    assert source["status"] == "interrupted"
    before = snapshot(env.root)
    repeated = await env.planning.handle(env.ch, env.connection, "u1", env.scope, request)
    assert repeated == source and dispatch.await_count == 1
    assert snapshot(env.root) == before
    assert env.ch.bus.inbound_size == 0
    with pytest.raises(PlanningClientError, match="绑定"):
        await env.planning.handle(env.ch, env.connection, "u1", env.scope,
                                  {**request, "selected_task_ids": None})


async def test_legacy_unbound_session_returns_empty_without_writes(environment):
    env = environment
    key = "websocket:legacy"
    env.sessions.save(Session(key=key))
    completed(env.planning.store, env.root)
    before = snapshot(env.root)
    assert body(await api(env, key)) == {
        "schema_version": 1, "session_key": key, "empty": True, "task_path": None,
        "output_dir": None, "scenario_paths": [], "planning": None,
    }
    assert snapshot(env.root) == before
    assert not (env.root / "scenarios").exists()


@pytest.mark.parametrize("key,status", [
    ("websocket:missing", 404), ("telegram:other", 404), ("websocket:", 400),
    ("websocket:../escape", 400), ("websocket:bad\\path", 400), ("websocket:bad\n", 400),
])
async def test_api_rejects_invalid_or_missing_sessions(environment, key, status):
    env = environment
    before = snapshot(env.root)
    assert (await api(env, key)).status_code == status
    assert snapshot(env.root) == before


async def test_api_checks_auth_before_session_or_files(environment, monkeypatch):
    env = environment
    monkeypatch.setattr(env.sessions, "read_session_file",
                        MagicMock(side_effect=AssertionError("Unauthenticated read")))
    assert (await api(env, "websocket:missing", auth=False)).status_code == 401


async def test_api_does_not_accept_safe_filename_collision(environment):
    env = environment
    env.sessions.save(Session(key="websocket:a_b"))
    assert (await api(env, "websocket:a:b")).status_code == 404


@pytest.mark.parametrize("revision,status", [
    ("0", 400), ("-1", 400), ("true", 400), ("1.5", 400), ("", 400),
    ("%2B1", 400), ("1&revision=2", 400), ("3", 404), ("999999999", 404),
])
async def test_api_rejects_bad_or_nonexistent_revisions(environment, revision, status):
    env = environment
    source, _ = await handoff(env)
    key = f'websocket:{source["chat_id"]}'
    before = snapshot(env.root)
    assert (await api(env, key, f"?revision={revision}")).status_code == status
    assert snapshot(env.root) == before


@pytest.mark.parametrize("path", ["../outside", "/outside", "D:/outside", "scenarios/../other",
                                  "scenarios\\other", "scenarios//other"])
async def test_api_and_ensure_reject_path_escape(environment, path):
    env = environment
    session = await new_chat(env)
    session.metadata["session_artifacts"]["output_dir"] = path
    env.sessions.save(session)
    before = snapshot(env.root)
    assert (await api(env, session.key)).status_code == 403
    with pytest.raises(PlanningClientError):
        ensure_session_artifacts(session, env.root)
    assert snapshot(env.root) == before


async def test_cross_session_directory_and_task_path_are_rejected(environment):
    env = environment
    first, second = await new_chat(env), await new_chat(env)
    binding = copy.deepcopy(first.metadata["session_artifacts"])
    first.metadata["session_artifacts"] = copy.deepcopy(second.metadata["session_artifacts"])
    env.sessions.save(first)
    assert (await api(env, first.key)).status_code == 403
    first.metadata["session_artifacts"] = binding
    first.metadata["session_artifacts"]["task_path"] = "source.json"
    env.sessions.save(first)
    assert (await api(env, first.key)).status_code == 403


def symlink(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows account lacks symlink privilege; no permissions are changed")
        raise


async def test_bound_symlink_directory_rejected_on_get_and_creation(environment):
    env = environment
    key = f"websocket:{uuid4()}"
    folder = f"scenarios/sessions/{key.split(':', 1)[1]}"
    parent = env.root / "scenarios/sessions"
    parent.mkdir(parents=True)
    target = env.root / "outside"
    target.mkdir()
    symlink(env.root / folder, target, directory=True)
    session = Session(key=key)
    with pytest.raises(PlanningClientError):
        ensure_session_artifacts(session, env.root)
    session.metadata["session_artifacts"] = {"schema_version": 1, "output_dir": folder,
                                             "task_path": f"{folder}/task.md"}
    env.sessions.save(session)
    assert (await api(env, key)).status_code == 403
    assert list(target.iterdir()) == []


async def test_symlinked_task_and_planning_history_are_rejected(environment):
    env = environment
    session = await new_chat(env)
    task = env.root / session.metadata["session_artifacts"]["task_path"]
    target = env.root / "private.txt"
    target.write_text("protected", encoding="utf-8")
    task.unlink()
    symlink(task, target)
    assert (await api(env, session.key)).status_code == 403
    with pytest.raises(PlanningClientError):
        ensure_session_artifacts(session, env.root)
    source, _ = await handoff(env)
    revision = env.root / f'.nanobot/plans/{source["plan_id"]}/revisions/1.json'
    saved = env.root / "private.json"
    revision.replace(saved)
    symlink(revision, saved)
    assert (await api(env, f'websocket:{source["chat_id"]}')).status_code == 403


async def test_scenario_listing_is_bound_limited_and_excludes_metadata_and_links(environment, monkeypatch):
    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    monkeypatch.setattr("nanobot.webui.session_artifacts.MAX_FILE_BYTES", 1024)
    (folder / "large.txt").write_bytes(b"x" * 1025)
    (folder / "source.json").write_text("protected", encoding="utf-8")
    (folder / "coa.md").write_text("protected", encoding="utf-8")
    (folder / ".hidden.txt").write_text("hidden", encoding="utf-8")
    deep = folder / "a/b/c/d"
    deep.mkdir(parents=True)
    (deep / "too-deep.txt").write_text("deep", encoding="utf-8")
    (deep.parent / "allowed.afsim").write_text("allowed", encoding="utf-8")
    other = env.root / "other.txt"
    other.write_text("unrelated", encoding="utf-8")
    initial = body(await api(env, session.key))["scenario_paths"]
    assert f'{session.metadata["session_artifacts"]["output_dir"]}/a/b/c/allowed.afsim' in initial
    assert not any("large" in p or "too-deep" in p or ".hidden" in p for p in initial)
    for number in range(70):
        (folder / f"file-{number}.txt").write_text("safe", encoding="utf-8")
    payload = body(await api(env, session.key))
    assert len(payload["scenario_paths"]) <= 64
    assert all(p.startswith(session.metadata["session_artifacts"]["output_dir"] + "/")
               and Path(p).suffix in {".txt", ".afsim"} for p in payload["scenario_paths"])
    assert not any("large" in p or "too-deep" in p or ".hidden" in p
                   for p in payload["scenario_paths"])


async def test_discovered_symlinks_are_omitted(environment):
    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    other = env.root / "private.txt"
    other.write_text("protected", encoding="utf-8")
    symlink(folder / "escape.txt", other)
    symlink(folder / "linked", env.root, directory=True)
    assert not any("escape" in p or "/linked/" in p
                   for p in body(await api(env, session.key))["scenario_paths"])


async def test_hardlinked_scenario_is_not_exposed(environment):
    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    protected = folder / "source.json"
    protected.write_text("secret metadata", encoding="utf-8")
    os.link(protected, folder / "alias.txt")
    assert not any("alias.txt" in p for p in body(await api(env, session.key))["scenario_paths"])


async def test_selected_workspace_is_used_without_changing_scope_or_session_manager(environment):
    env = environment
    project = env.root / "selected-project"
    project.mkdir()
    scope = default_workspace_scope(project, restrict_to_workspace=True)
    await env.ch._dispatch_envelope(env.connection, "u1", {
        "type": "new_chat", "workspace_scope": scope.metadata(),
    })
    event = json.loads(env.connection.send.await_args_list[0].args[0])
    session = env.sessions.get_or_create(f'websocket:{event["chat_id"]}')
    binding = session.metadata["session_artifacts"]
    assert session.metadata["workspace_scope"] == scope.metadata()
    assert (project / binding["task_path"]).is_file()
    assert not (env.root / binding["task_path"]).exists()
    assert body(await api(env, session.key))["task_path"] == binding["task_path"]
    assert env.sessions.workspace == env.root


async def test_recent_entry_is_preferred_to_initial_placeholder_without_inferring_success(environment):
    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    draft = folder / "scenario.txt"
    version = folder / "version_002"
    version.mkdir()
    entry = version / "scenario.txt"
    entry.write_text("# Generated draft; no runtime verification\n", encoding="utf-8")
    auxiliary = version / "platforms.txt"
    auxiliary.write_text("# Definitions\n", encoding="utf-8")
    os.utime(draft, ns=(1_000_000_000, 1_000_000_000))
    os.utime(entry, ns=(2_000_000_000, 2_000_000_000))
    os.utime(auxiliary, ns=(3_000_000_000, 3_000_000_000))
    paths = body(await api(env, session.key))["scenario_paths"]
    assert paths == [path.relative_to(env.root).as_posix()
                     for path in (entry, draft, auxiliary)]


async def test_scan_entry_and_aggregate_size_limits(environment, monkeypatch):
    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    (folder / "scenario.txt").write_text("xxxx", encoding="utf-8")
    for number in range(10):
        (folder / f"small-{number}.txt").write_text("xxxx", encoding="utf-8")
    monkeypatch.setattr("nanobot.webui.session_artifacts.MAX_SCENARIO_BYTES", 8)
    paths = body(await api(env, session.key))["scenario_paths"]
    assert len(paths) == 2
    monkeypatch.setattr("nanobot.webui.session_artifacts.MAX_SCENARIO_BYTES", 100)
    monkeypatch.setattr("nanobot.webui.session_artifacts.MAX_SCAN_ENTRIES", 3)
    assert len(body(await api(env, session.key))["scenario_paths"]) <= 3


@pytest.mark.parametrize("target", ["output_dir", "task_path", "revision"])
async def test_link_guard_rejects_bound_paths_even_without_os_symlink_privilege(environment, monkeypatch, target):
    env = environment
    if target == "revision":
        source, _ = await handoff(env)
        key = f'websocket:{source["chat_id"]}'
        linked = env.root / f'.nanobot/plans/{source["plan_id"]}/revisions/1.json'
    else:
        session = await new_chat(env)
        key = session.key
        linked = env.root / session.metadata["session_artifacts"][target]
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == linked or original(path))
    before = snapshot(env.root)
    assert (await api(env, key)).status_code == 403
    assert snapshot(env.root) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows junction regression")
async def test_windows_junctions_rejected_without_permission_changes(environment):
    import _winapi

    env = environment
    session = await new_chat(env)
    folder = env.root / session.metadata["session_artifacts"]["output_dir"]
    target = env.root / "junction-target"
    target.mkdir()
    (target / "secret.txt").write_text("protected", encoding="utf-8")
    junction = folder / "linked"
    _winapi.CreateJunction(str(target), str(junction))
    try:
        assert not any("/linked/" in path
                       for path in body(await api(env, session.key))["scenario_paths"])
        # Exercise a bound junction through a parent of the canonical directory.
        other_key = f"websocket:{uuid4()}"
        other_folder = f"scenarios/sessions/{other_key.split(':', 1)[1]}"
        bound = env.root / other_folder
        _winapi.CreateJunction(str(target), str(bound))
        try:
            other = Session(key=other_key, metadata={"session_artifacts": {
                "schema_version": 1, "output_dir": other_folder, "task_path": f"{other_folder}/task.md",
            }})
            env.sessions.save(other)
            assert (await api(env, other_key)).status_code == 403
            with pytest.raises(PlanningClientError):
                ensure_session_artifacts(other, env.root)
        finally:
            bound.rmdir()
    finally:
        junction.rmdir()
    assert (target / "secret.txt").read_text(encoding="utf-8") == "protected"


async def test_get_recovers_orphan_revision_in_memory_without_writing(environment, monkeypatch):
    env = environment
    source, _ = await handoff(env)
    store = env.planning.store
    write = store._write

    def fail_index(root, relative, data, **kwargs):
        if relative.endswith("plan.json"):
            raise OSError("interrupted index update")
        return write(root, relative, data, **kwargs)

    monkeypatch.setattr(store, "_write", fail_index)
    changed = MARKDOWN + "orphan v2\n"
    with pytest.raises(OSError):
        store.save(env.root, source["plan_id"], 1, changed, prepared(changed))
    before = snapshot(env.root)
    monkeypatch.setattr(PlanningStore, "_write", MagicMock(side_effect=AssertionError("GET wrote a file")))
    payload = body(await api(env, f'websocket:{source["chat_id"]}', "?revision=2"))
    assert payload["planning"]["latest_revision"] == 2
    assert payload["planning"]["document"]["markdown"] == changed
    assert snapshot(env.root) == before
