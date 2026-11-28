"""Settings-only backend regression tests; no models or actual mission processes."""
from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
import pytest
from pydantic import ValidationError
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from nanobot.afsim.code_react import AfsimCodeReAct
from nanobot.config.loader import load_config, save_config
from nanobot.config.schema import AfsimConfig, Config
from nanobot.webui import afsim_settings, planning_client
from nanobot.webui.afsim_settings import (
    SMOKE_SHA256,
    SMOKE_SOURCE,
    AfsimSmokeRuns,
    afsim_payload,
    check_afsim_settings,
    resolve_mission_exe,
    update_afsim_settings,
)
from nanobot.webui.settings_api import (
    WebUISettingsError,
    check_planning_settings,
    settings_payload,
    update_planning_settings,
)
from nanobot.webui.settings_routes import WebUISettingsRouter


@pytest.fixture(autouse=True)
def isolated_config(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    config = Config()
    config.agents.defaults.workspace = str(tmp_path / "workspace")
    save_config(config, path)
    monkeypatch.setattr("nanobot.config.loader._current_config_path", path)
    monkeypatch.setattr("nanobot.webui.settings_api.token_usage_payload", lambda **_: {})
    monkeypatch.setattr("nanobot.webui.settings_api.read_webui_default_access_mode", lambda: "default")
    monkeypatch.setattr("nanobot.webui.settings_api._oauth_provider_status", lambda _: {
        "configured": False, "account": None, "expires_at": None, "login_supported": False,
    })
    monkeypatch.delenv("AFSIM_MISSION_EXE", raising=False)

    async def never_launch(*args, **kwargs):
        raise AssertionError("Tests must explicitly mock mission launch")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", never_launch)
    yield path
    from nanobot.security.network import configure_ssrf_whitelist

    configure_ssrf_whitelist([])


@pytest.fixture
def mission(tmp_path):
    path = tmp_path / "installation" / "bin" / "mission.exe"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"MZtest-only-not-an-executable")
    return path


def configured(mission, timeout=15):
    config = load_config()
    config.afsim = AfsimConfig(mission_exe=str(mission), timeout_s=timeout)
    save_config(config)
    return config


def test_schema_payload_and_static_check(mission):
    assert AfsimConfig().model_dump() == {"mission_exe": "", "timeout_s": 15}
    for value in (0, 61):
        with pytest.raises(ValidationError):
            AfsimConfig(timeout_s=value)
    empty = settings_payload()
    assert empty["afsim"]["configured"] is False
    assert empty["planning"] == {"backend": "embedded", "enabled": True,
                                 "api_base": "http://127.0.0.1:8502",
                                 "token_configured": False, "poll_interval_s": 2}
    result = update_afsim_settings({"mission_exe": [str(mission.parent.parent)], "timeout_s": ["60"]})
    assert result["requires_restart"] is False
    assert result["afsim"] == check_afsim_settings()["afsim"]
    assert result["afsim"]["mission_exe"] == str(mission.resolve())
    assert result["afsim"]["configured"] and result["afsim"]["path_exists"]
    assert result["afsim"]["path_valid"] and result["afsim"]["timeout_s"] == 60
    assert "smoke run not yet verified" in result["afsim"]["message"]


@pytest.mark.parametrize("path", ["mission.exe", "wizard.exe", "//server/share/mission.exe",
                                 "\\\\server\\share\\mission.exe", "C:mission.exe", ""])
def test_reject_relative_network_and_empty_paths(path):
    with pytest.raises(ValueError):
        resolve_mission_exe(path)


@pytest.mark.parametrize("name,content", [("wizard.exe", b"MZ"), ("mission", b"MZ"),
                                          ("mission.exe", b"#!not-pe")])
def test_wrong_executable_rejected(tmp_path, name, content):
    path = tmp_path / name
    path.write_bytes(content)
    payload = afsim_payload(AfsimConfig(mission_exe=str(path)))
    assert payload["configured"] and payload["path_exists"] and not payload["path_valid"]
    with pytest.raises(WebUISettingsError):
        update_afsim_settings({"mission_exe": [str(path)]})
    assert load_config().afsim.mission_exe == ""


def test_missing_path_directory_and_symlink_rejected(tmp_path, mission, monkeypatch):
    with pytest.raises(ValueError):
        resolve_mission_exe(str(tmp_path / "missing" / "mission.exe"))
    with pytest.raises(ValueError):
        resolve_mission_exe(str(tmp_path))
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == mission.parent or original(path))
    with pytest.raises(ValueError, match="links"):
        resolve_mission_exe(str(mission))


@pytest.mark.parametrize("query", [{"timeout_s": ["0"]}, {"timeout_s": ["61"]},
                                    {"timeout_s": ["1.5"]}, {"args": ["evil"]},
                                    {"mission_exe": ["a", "b"]}])
def test_bad_update_arguments_do_not_save(query):
    with pytest.raises(WebUISettingsError):
        update_afsim_settings(query)
    assert load_config().afsim == AfsimConfig()


def test_updates_preserve_other_settings_and_secret_env_references(isolated_config, mission):
    config = load_config()
    config.providers.openai.api_key = "${TEST_UNRESOLVED_PROVIDER}"
    config.planning.api_token = "${TEST_UNRESOLVED_PLANNING}"
    config.tools.restrict_to_workspace = True
    config.tools.exec.enable = False
    config.tools.mcp_servers = {}
    config.tools.ssrf_whitelist = ["192.0.2.1/32"]
    config.trajectory.enabled = False
    config.agents.defaults.model = "keep-this-model"
    save_config(config)
    before = json.loads(isolated_config.read_text(encoding="utf-8"))
    update_afsim_settings({"mission_exe": [str(mission)], "timeout_s": ["9"]})
    result = update_planning_settings({"enabled": ["true"], "api_base": ["https://planner.example"]}, token_header="")
    after = json.loads(isolated_config.read_text(encoding="utf-8"))
    for key in before.keys() - {"afsim", "planning"}:
        assert before[key] == after[key]
    for key in before["planning"].keys() - {"enabled", "apiBase"}:
        assert after["planning"][key] == before["planning"][key]
    assert result["planning"]["token_configured"] and result["requires_restart"]
    assert "TEST_UNRESOLVED_PLANNING" not in json.dumps(result)
    assert "api_token" not in result["planning"] and "apiToken" not in result["planning"]


def test_token_only_header_and_empty_header_preserves_token():
    result = update_planning_settings({}, token_header="test-only-header-token")
    assert result["planning"]["token_configured"]
    assert "test-only-header-token" not in json.dumps(result)
    update_planning_settings({"enabled": ["true"]}, token_header="   ")
    assert load_config().planning.api_token == "test-only-header-token"
    for query in ({"api_token": ["not-allowed"]}, {"token": ["not-allowed"]},
                  {"api_base": ["https://user:password@example.test"]},
                  {"api_base": ["https://example.test?token=secret"]},
                  {"api_base": ["file:///example"]}, {"api_base": ["http://example.test:bad"]},
                  {"enabled": ["invalid"]}):
        with pytest.raises(WebUISettingsError):
            update_planning_settings(query)


class ProcessDouble:
    def __init__(self, code=0, hang=False):
        self.returncode = None
        self.code = code
        self.hang = hang
        self.stop = asyncio.Event()
        self.killed = False

    async def wait(self):
        if self.hang:
            await self.stop.wait()
        if self.returncode is None:
            self.returncode = self.code
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        self.stop.set()


async def finished(service, receipt):
    run_id = receipt["run_id"]
    await service.runtimes[run_id].runs[run_id].task
    return service.status(run_id)


@pytest.mark.parametrize("code,stdout,error,passed", [
    (0, b"Simulation complete\n", None, True),
    (1, b"Simulation complete\n", "nonzero_exit", False),
    (0, b"ERROR bad input\nSimulation complete\n", "stdout_errors", False),
    (0, b"fatal parser failure\nSimulation complete\n", "stdout_errors", False),
    (0, b"started only\n", "completion_marker_missing", False),
    (0, b"", "evidence_unavailable", False),
])
async def test_run_pass_criteria_and_fixed_argv(mission, monkeypatch, code, stdout, error, passed):
    config = configured(mission)
    service = AfsimSmokeRuns()

    async def spawn(executable, entry, *, cwd, stdout: object, stderr, stdin):
        assert Path(executable) == mission.resolve() and entry == "scenario.txt"
        assert cwd.is_relative_to(config.workspace_path / ".scenclaw" / "afsim-checks")
        assert (cwd / entry).read_bytes() == SMOKE_SOURCE
        assert (cwd / "output").is_dir()
        assert stderr == asyncio.subprocess.STDOUT and stdin == asyncio.subprocess.DEVNULL
        stdout.write(output_bytes)
        return ProcessDouble(code)

    output_bytes = stdout
    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    receipt = await service.start()
    assert receipt["state"] == "queued" and not receipt["passed"]
    status = await finished(service, receipt)
    assert status["state"] == "exited" and status["exit_code"] == code
    assert status["passed"] is passed and status.get("error") == error
    assert status["source_sha256"] == hashlib.sha256(SMOKE_SOURCE).hexdigest() == SMOKE_SHA256
    assert status["elapsed_wall_s"] >= 0
    assert "Simulation complete" not in json.dumps(status)
    if stdout:
        assert Path(status["evidence_path"]).read_bytes() == stdout


async def test_timeout_and_launch_failure_never_pass(mission, monkeypatch):
    configured(mission, timeout=1)
    process = ProcessDouble(hang=True)

    async def spawn(*_, stdout, **kwargs):
        stdout.write(b"Simulation complete\n")
        return process

    wait_for = asyncio.wait_for

    async def short_wait(awaitable, timeout):
        assert timeout == 1
        return await wait_for(awaitable, 0.01)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr(asyncio, "wait_for", short_wait)
    service = AfsimSmokeRuns()
    status = await finished(service, await service.start())
    assert process.killed and status["state"] == "timed_out" and not status["passed"]
    assert status["simulation_complete_marker"] and status["error"] == "timed_out"

    async def fail(*args, **kwargs):
        raise OSError("test-only-private-error")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fail)
    status = await finished(service, await service.start())
    assert status["state"] == "launch_failed" and not status["passed"]
    assert status["error"] == "launch_failed" and "private" not in json.dumps(status)


async def test_single_active_run_fresh_runtime_path_and_bounded_statuses(mission, tmp_path, monkeypatch):
    configured(mission)
    launches = []

    async def spawn(executable, entry, *, stdout, **kwargs):
        launches.append(executable)
        stdout.write(b"Simulation complete\n")
        return ProcessDouble()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    service = AfsimSmokeRuns()
    first = await service.start()
    with pytest.raises(WebUISettingsError) as active:
        await service.start()
    assert active.value.status == 409
    await finished(service, first)
    another = tmp_path / "new-installation" / "bin" / "mission.exe"
    another.parent.mkdir(parents=True)
    another.write_bytes(b"MZanother-test-only-file")
    update_afsim_settings({"mission_exe": [str(another)]})
    second = await service.start()
    assert second["run_id"] != first["run_id"]
    await finished(service, second)
    assert launches == [str(mission.resolve()), str(another.resolve())]
    for _ in range(service.MAX_RUNS):
        await finished(service, await service.start())
    assert len(service.runtimes) == service.MAX_RUNS
    with pytest.raises(WebUISettingsError) as expired:
        service.status(first["run_id"])
    assert expired.value.status == 404
    for invalid in ("../status", "A" * 32, "0" * 31):
        with pytest.raises(WebUISettingsError):
            service.status(invalid)


async def test_source_approval_and_workspace_links_block_start(mission, monkeypatch):
    config = configured(mission)
    service = AfsimSmokeRuns()
    with monkeypatch.context() as patch:
        patch.setattr(afsim_settings, "SMOKE_SOURCE", SMOKE_SOURCE + b"include_once other.txt\n")
        with pytest.raises(WebUISettingsError, match="approval"):
            await service.start()
    with monkeypatch.context() as patch:
        unsafe = SMOKE_SOURCE + b"weapon forbidden WSF_EXPLICIT_WEAPON\n"
        patch.setattr(afsim_settings, "SMOKE_SOURCE", unsafe)
        patch.setattr(afsim_settings, "SMOKE_SHA256", hashlib.sha256(unsafe).hexdigest())
        with pytest.raises(WebUISettingsError, match="approval"):
            await service.start()
    original = Path.is_symlink
    monkeypatch.setattr(Path, "is_symlink", lambda path: path == config.workspace_path / ".scenclaw" or original(path))
    with pytest.raises(WebUISettingsError, match="safe workspace"):
        await service.start()
    assert not service.runtimes


async def test_source_change_after_run_cannot_pass(mission, monkeypatch):
    configured(mission)

    async def spawn(*args, stdout, cwd, **kwargs):
        stdout.write(b"Simulation complete\n")
        (cwd / "scenario.txt").write_bytes(b"end_time 2 sec\n")
        return ProcessDouble()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    service = AfsimSmokeRuns()
    status = await finished(service, await service.start())
    assert not status["passed"] and status["error"] == "source_integrity_failed"


@pytest.mark.parametrize("fault", ["linked_stdout", "oversized_stdout"])
async def test_unsafe_or_oversized_evidence_cannot_pass(mission, monkeypatch, fault):
    configured(mission)

    async def spawn(*args, stdout, **kwargs):
        stdout.write(b"Simulation complete\n")
        return ProcessDouble()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    service = AfsimSmokeRuns()
    receipt = await service.start()
    await finished(service, receipt)
    run = service.runtimes[receipt["run_id"]].runs[receipt["run_id"]]
    if fault == "linked_stdout":
        original = Path.is_symlink
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == run.directory / "mission_stdout.txt" or original(path))
    else:
        monkeypatch.setattr(afsim_settings, "_MAX_STDOUT_BYTES", 5)
    status = service.status(receipt["run_id"])
    assert not status["passed"] and status["has_errors"]
    assert "evidence_path" not in status


@pytest.mark.parametrize("response,expected", [
    (httpx.Response(404, json={"error": {"code": "not_found"}}), (True, None)),
    (httpx.Response(200, json={}), (True, None)),
    (httpx.Response(401, json={"error": {"code": "unauthorized", "message": "private"}}), (False, "unauthorized")),
    (httpx.Response(503, json={"error": {"message": "private"}}), (False, "service_error")),
    (httpx.Response(302, headers={"Location": "http://elsewhere.test"}), (False, "redirect_rejected")),
    (httpx.Response(200, text="private invalid response"), (False, "invalid_response")),
])
async def test_planning_check_existing_client_and_redaction(monkeypatch, response, expected):
    config = load_config()
    config.planning.backend = "http"
    config.planning.enabled = True
    config.planning.api_token = "${TEST_PLANNING_TOKEN}"
    config.planning.api_base = "https://planner.example"
    save_config(config)
    monkeypatch.setenv("TEST_PLANNING_TOKEN", "test-only-runtime-token")
    calls = []

    def handler(request):
        calls.append(request)
        assert request.method == "GET" and request.url.path == "/v1/plans/" + "0" * 32
        assert request.headers["Authorization"] == "Bearer test-only-runtime-token"
        return response

    original = planning_client.PlanningClient
    monkeypatch.setattr(planning_client, "PlanningClient", lambda cfg: original(cfg, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(planning_client, "validate_url_target", lambda _: (True, None))
    result = await check_planning_settings()
    assert result == {"backend": "http", "enabled": True, "available": expected[0], "error": expected[1]}
    assert len(calls) == 1 and "private" not in json.dumps(result)
    assert "test-only-runtime-token" not in json.dumps(result)
    assert load_config().planning.api_token == "${TEST_PLANNING_TOKEN}"


async def test_planning_disabled_missing_token_blocked_and_transport_failure(monkeypatch):
    update_planning_settings({"backend": ["http"], "enabled": ["false"]})
    assert await check_planning_settings() == {"backend": "http", "enabled": False, "available": False, "error": "disabled"}
    update_planning_settings({"enabled": ["true"]})
    assert (await check_planning_settings())["error"] == "not_configured"
    update_planning_settings({}, token_header="test-only")
    monkeypatch.setattr(planning_client, "validate_url_target", lambda _: (False, "private"))
    assert await check_planning_settings() == {"backend": "http", "enabled": True, "available": False, "error": "target_blocked"}
    original = planning_client.PlanningClient

    def fail(request):
        raise httpx.ConnectError("private", request=request)

    monkeypatch.setattr(planning_client, "validate_url_target", lambda _: (True, None))
    monkeypatch.setattr(planning_client, "PlanningClient", lambda cfg: original(cfg, transport=httpx.MockTransport(fail)))
    assert (await check_planning_settings())["error"] == "service_unavailable"


@pytest.fixture
def router():
    def response(payload):
        return Response(200, "OK", Headers(), json.dumps(payload).encode())

    return WebUISettingsRouter(
        bus=MagicMock(), logger=MagicMock(),
        check_api_token=lambda request: request.headers.get("Authorization") == "Bearer test-only-gateway",
        parse_query=lambda path: parse_qs(urlsplit(path).query, keep_blank_values=True),
        json_response=response,
        error_response=lambda status, message: Response(status, "Error", Headers(), json.dumps({"error": message}).encode()),
        runtime_surface="browser", runtime_capabilities={},
    )


def request(path, **headers):
    return Request(path, Headers(headers))


@pytest.mark.parametrize("path", ["/api/settings", "/api/settings/afsim/update",
                                  "/api/settings/afsim/check", "/api/settings/afsim/smoke",
                                  "/api/settings/afsim/runs/" + "0" * 32,
                                  "/api/settings/planning/update", "/api/settings/planning/check"])
async def test_all_routes_require_auth(router, path):
    result = await router.dispatch(request(path), path)
    assert result.status_code == 401


async def test_smoke_requires_explicit_header_and_forbids_browser_source(router, monkeypatch):
    import nanobot.webui.settings_routes as routes

    service = MagicMock()
    monkeypatch.setattr(routes, "smoke_runs", service)
    path = "/api/settings/afsim/smoke"
    auth = {"Authorization": "Bearer test-only-gateway"}
    assert (await router.dispatch(request(path, **auth), path)).status_code == 403
    assert (await router.dispatch(request(path, **auth, **{"X-ScenClaw-Action": "wrong"}), path)).status_code == 403
    for param in ("source", "command", "mission_exe", "args"):
        result = await router.dispatch(request(path + "?" + urlencode({param: "not-allowed"}), **auth,
                                               **{"X-ScenClaw-Action": "afsim-smoke"}), path)
        assert result.status_code == 400
    service.start.assert_not_called()
    # Even a permissive transport adapter must not allow non-Bearer smoke starts.
    router._check_api_token = lambda _: True
    assert (await router.dispatch(request(path, **{"X-ScenClaw-Action": "afsim-smoke"}), path)).status_code == 401


async def test_route_smoke_status_update_and_restart(router, mission, monkeypatch):
    import nanobot.webui.settings_routes as routes

    configured(mission)
    service = AfsimSmokeRuns()
    monkeypatch.setattr(routes, "smoke_runs", service)

    async def spawn(*args, stdout, **kwargs):
        stdout.write(b"Simulation complete\n")
        return ProcessDouble()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    auth = {"Authorization": "Bearer test-only-gateway"}
    path = "/api/settings/afsim/smoke"
    response = await router.dispatch(request(path, **auth, **{"X-ScenClaw-Action": "afsim-smoke"}), path)
    receipt = json.loads(response.body)
    await finished(service, receipt)
    path = "/api/settings/afsim/runs/" + receipt["run_id"]
    assert json.loads((await router.dispatch(request(path, **auth), path)).body)["passed"]
    path = "/api/settings/planning/update"
    response = await router.dispatch(request(path + "?backend=embedded&enabled=true&api_base=https://planner.example", **auth,
                                             **{"X-ScenClaw-Planning-Token": "test-only-secret-header"}), path)
    result = json.loads(response.body)
    assert result["planning"]["enabled"] and result["planning"]["token_configured"]
    assert result["planning"]["backend"] == "embedded"
    check = json.loads((await router.dispatch(request("/api/settings/planning/check", **auth),
                                              "/api/settings/planning/check")).body)
    assert check["backend"] == "embedded" and check["error"] == "not_configured"
    assert result["requires_restart"] and result["restart_required_sections"] == ["planning"]
    assert "test-only-secret-header" not in json.dumps(result)
    settings = json.loads((await router.dispatch(request("/api/settings", **auth), "/api/settings")).body)
    assert settings["requires_restart"] and settings["restart_required_sections"] == ["planning"]
    router.logger.exception.assert_not_called()


async def test_planning_secret_header_failure_is_not_logged_or_echoed(router, monkeypatch):
    def fail(config):
        raise OSError("test-only-secret-header-must-not-leak")

    monkeypatch.setattr("nanobot.webui.settings_api.save_config", fail)
    path = "/api/settings/planning/update"
    response = await router.dispatch(request(path + "?enabled=true",
                                             **{"Authorization": "Bearer test-only-gateway",
                                                "X-ScenClaw-Planning-Token": "test-only-secret-header-must-not-leak"}), path)
    assert response.status_code == 500
    assert "test-only-secret" not in response.body.decode()
    router.logger.exception.assert_not_called()


def test_codegen_executable_lookup_precedence_without_model_or_execution(mission, tmp_path, monkeypatch):
    configured(mission)
    engine = AfsimCodeReAct.__new__(AfsimCodeReAct)
    engine.timeout = 15
    engine.exec_tool = MagicMock()
    engine.exec_tool._prepare_command.return_value = "existing policy denied"
    assert engine._runtime(tmp_path, "", {})["blocked"]
    assert str(mission.resolve()) in engine.exec_tool._prepare_command.call_args.args[0]
    env_exe = tmp_path / "env" / "mission.exe"
    env_exe.parent.mkdir()
    env_exe.write_bytes(b"MZtest-only")
    monkeypatch.setenv("AFSIM_MISSION_EXE", str(env_exe))
    engine._runtime(tmp_path, "", {})
    assert str(env_exe.resolve()) in engine.exec_tool._prepare_command.call_args.args[0]
    engine._runtime(tmp_path, "", {}, mission_exe=str(mission))
    assert str(mission.resolve()) in engine.exec_tool._prepare_command.call_args.args[0]
