"""Fixed local, non-combat AFSIM Settings checks; never model-authored input."""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
from pathlib import Path
from typing import Any

from nanobot.afsim.rsi_mcp import ApprovedScenario, Runtime
from nanobot.config.loader import load_config, save_config
from nanobot.config.schema import AfsimConfig
from nanobot.webui.settings_api import WebUISettingsError

# AFSIM 2.9 event_output accepts the uppercase STDOUT destination. No scripts,
# movers, sensors, includes or arbitrary command arguments are used here.
SMOKE_SOURCE = b"""end_time 1 sec
event_output
   file STDOUT
   disable all
   enable PLATFORM_ADDED
end_event_output
platform info_kiosk_one WSF_PLATFORM
   side neutral
   position 30.0n 120.0e altitude 0 m
end_platform
platform info_kiosk_two WSF_PLATFORM
   side neutral
   position 30.001n 120.001e altitude 0 m
end_platform
"""
SMOKE_SHA256 = "8454be16bfc40ecf58223dbd646f7cbccb420397e01aee1c86f84dd332d0d871"
_SMOKE_LINES = frozenset({
    "end_time 1 sec", "event_output", "file STDOUT", "disable all",
    "enable PLATFORM_ADDED", "end_event_output", "end_platform", "side neutral",
    "platform info_kiosk_one WSF_PLATFORM", "platform info_kiosk_two WSF_PLATFORM",
    "position 30.0n 120.0e altitude 0 m", "position 30.001n 120.001e altitude 0 m",
})
_RUN_ID = re.compile(r"[0-9a-f]{32}", re.ASCII)
_MAX_STDOUT_BYTES = 8 * 1024 * 1024


def _approved_smoke() -> ApprovedScenario:
    # Check the complete source against a pinned hash AND a deliberately smaller
    # non-combat whitelist than the general RSI runner. No local case files needed.
    if (hashlib.sha256(SMOKE_SOURCE).hexdigest() != SMOKE_SHA256
            or any(line.strip() not in _SMOKE_LINES
                   for line in SMOKE_SOURCE.decode("utf-8").splitlines())):
        raise WebUISettingsError("Fixed smoke source failed approval", status=500)
    return ApprovedScenario("settings-smoke", SMOKE_SOURCE, SMOKE_SHA256)


def _no_links(path: Path) -> None:
    for part in (path, *path.parents):
        if part.is_symlink() or (hasattr(part, "is_junction") and part.is_junction()):
            raise ValueError("Symbolic links and junctions are not allowed")
        if part.exists() and getattr(part.lstat(), "st_file_attributes", 0) & 0x400:
            raise ValueError("Reparse paths are not allowed")


def _local_absolute(value: str) -> Path:
    if (not value or any(ord(char) < 32 for char in value)
            or value.startswith(("\\\\", "//", "\\?", "\\."))):
        raise ValueError("Use an absolute local path")
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Use an absolute local path without traversal")
    if os.name == "nt":
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) != 3:
            raise ValueError("Use a local fixed drive, not a network or device path")
    _no_links(path)
    return path


def resolve_mission_exe(value: str) -> Path:
    """Accept only an absolute local mission.exe or install-root/bin/mission.exe."""
    path = _local_absolute(value.strip())
    if path.is_dir():
        path = path / "bin" / "mission.exe"
    _no_links(path)
    if path.name.lower() != "mission.exe" or path.suffix.lower() != ".exe":
        raise ValueError("Select mission.exe, not Wizard or another executable")
    if not path.is_file():
        raise ValueError("mission.exe does not exist or is not a regular file")
    with path.open("rb") as stream:
        if stream.read(2) != b"MZ":
            raise ValueError("mission.exe is not a Windows MZ executable")
    return path.resolve(strict=True)


def afsim_payload(config: AfsimConfig) -> dict[str, Any]:
    value = config.mission_exe.strip()
    exists = False
    valid = False
    message = "AFSIM mission.exe is not configured"
    if value:
        try:
            path = _local_absolute(value)
            candidate = path / "bin" / "mission.exe" if path.is_dir() else path
            _no_links(candidate)
            exists = candidate.exists()
            resolve_mission_exe(value)
            valid = True
            message = "mission.exe passed static checks; smoke run not yet verified"
        except (ValueError, OSError):
            message = "Select an existing absolute local mission.exe (MZ), or its AFSIM installation directory; links and network paths are not allowed"
    return {"mission_exe": config.mission_exe, "timeout_s": config.timeout_s,
            "configured": bool(value), "path_exists": exists, "path_valid": valid,
            "message": message}


def check_afsim_settings() -> dict[str, Any]:
    return {"afsim": afsim_payload(load_config().afsim)}


def update_afsim_settings(query: dict[str, list[str]]) -> dict[str, Any]:
    if not query or set(query) - {"mission_exe", "timeout_s"}:
        raise WebUISettingsError("Only mission_exe and timeout_s can be updated")
    if any(len(values) != 1 for values in query.values()):
        raise WebUISettingsError("Settings parameters must occur once")
    config = load_config()
    value = query.get("mission_exe", [config.afsim.mission_exe])[0].strip()
    try:
        timeout = int(query.get("timeout_s", [str(config.afsim.timeout_s)])[0])
        if not 1 <= timeout <= 60:
            raise ValueError
    except ValueError:
        raise WebUISettingsError("timeout_s must be an integer from 1 to 60") from None
    if value:
        try:
            value = str(resolve_mission_exe(value))
        except (ValueError, OSError):
            raise WebUISettingsError("Invalid local mission.exe path; select an absolute MZ mission.exe or AFSIM installation directory") from None
    config.afsim = AfsimConfig(mission_exe=value, timeout_s=timeout)
    save_config(config)  # Deliberately keep the unresolved config and other sections.
    return {"afsim": afsim_payload(config.afsim), "requires_restart": False}


def _run_root(workspace: Path) -> Path:
    workspace = workspace.expanduser().absolute()
    _local_absolute(str(workspace))
    workspace.mkdir(parents=True, exist_ok=True)
    _no_links(workspace)
    root = workspace.resolve(strict=True)
    path = root
    for name in (".scenclaw", "afsim-checks"):
        path = path / name
        _no_links(path)
        path.mkdir(exist_ok=True)
        _no_links(path)
        if not path.resolve(strict=True).is_relative_to(root):
            raise ValueError("Smoke run directory must stay inside the workspace")
    return path.resolve(strict=True)


class AfsimSmokeRuns:
    """One active process per gateway process; retain at most five run statuses."""

    MAX_RUNS = 5

    def __init__(self) -> None:
        self.runtimes: dict[str, Runtime] = {}
        self._lock = asyncio.Lock()

    async def start(self) -> dict[str, Any]:
        async with self._lock:
            if any(run.task is not None and not run.task.done()
                   for runtime in self.runtimes.values() for run in runtime.runs.values()):
                raise WebUISettingsError("An AFSIM smoke run is already active", status=409)
            config = load_config()
            case = _approved_smoke()
            try:
                executable = resolve_mission_exe(config.afsim.mission_exe)
                root = _run_root(config.workspace_path)
                # Runtime normally reuses scenario IDs. A new instance per click
                # prevents changed settings or prior failures from reusing a run.
                runtime = Runtime(executable, root, [case], config.afsim.timeout_s)
                receipt = await runtime.start(case.scenario_id)
            except (OSError, ValueError):
                raise WebUISettingsError("Unable to start smoke check: verify mission.exe and the safe workspace run directory") from None
            run_id = receipt["run_id"]
            while len(self.runtimes) >= self.MAX_RUNS:
                self.runtimes.pop(next(iter(self.runtimes)))
            self.runtimes[run_id] = runtime
            return self.status(run_id)

    def status(self, run_id: str) -> dict[str, Any]:
        if not _RUN_ID.fullmatch(run_id):
            raise WebUISettingsError("Invalid smoke run ID")
        runtime = self.runtimes.get(run_id)
        if runtime is None:
            raise WebUISettingsError("Unknown or expired smoke run ID", status=404)
        run = runtime.runs[run_id]
        finished = run.task is not None and run.task.done()
        result = {"run_id": run_id, "state": run.state, "exit_code": run.exit_code,
                  "simulation_complete_marker": False, "has_errors": False, "passed": False,
                  "elapsed_wall_s": run.elapsed_s, "source_sha256": run.source_sha256}
        if not finished:
            return result
        raw = None
        source_valid = False
        path = run.directory / "mission_stdout.txt"
        try:
            _no_links(run.directory)
            _no_links(path)
            _no_links(run.directory / "scenario.txt")
            if not run.directory.resolve(strict=True).is_relative_to(runtime.run_root):
                raise ValueError("Unsafe run path")
            with (run.directory / "scenario.txt").open("rb") as source:
                source_valid = hashlib.sha256(source.read(len(SMOKE_SOURCE) + 1)).hexdigest() == SMOKE_SHA256
            with path.open("rb") as stream:
                raw = stream.read(_MAX_STDOUT_BYTES + 1)
            if not 0 < len(raw) <= _MAX_STDOUT_BYTES:
                raw = None
            else:
                result["evidence_path"] = str(path)
        except (ValueError, OSError):
            pass
        result["simulation_complete_marker"] = bool(
            raw and any(line.strip() == b"Simulation complete" for line in raw.splitlines()))
        result["has_errors"] = raw is None or bool(re.search(rb"FATAL|ERROR", raw, re.I))
        task_failed = run.task.cancelled() or run.task.exception() is not None
        result["passed"] = bool(not task_failed and source_valid and run.started
                                and run.state == "exited" and run.exit_code == 0
                                and result["simulation_complete_marker"]
                                and not result["has_errors"])
        if task_failed:
            result.update(state="runtime_error", error="runtime_error")
        elif run.state != "exited":
            result["error"] = run.state
        elif not source_valid:
            result["error"] = "source_integrity_failed"
        elif run.exit_code != 0:
            result["error"] = "nonzero_exit"
        elif raw is None:
            result["error"] = "evidence_unavailable"
        elif result["has_errors"]:
            result["error"] = "stdout_errors"
        elif not result["simulation_complete_marker"]:
            result["error"] = "completion_marker_missing"
        return result


# Shared across adapters to prevent parallel starts through separate routers.
smoke_runs = AfsimSmokeRuns()
