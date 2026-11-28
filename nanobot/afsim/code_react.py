"""Optional model-authored AFSIM backend; never renders a compiler template.

The model chooses code edits and validation actions. Only host observations can
verify a version. Inputs are read-only and every revision runs in a fresh folder.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path
from time import perf_counter
from typing import Any

from nanobot.afsim.code_strategies import (
    AUTHORING_PROFILE,
    CODEGEN_STRATEGIES,
    CodeStrategy,
    noncombat_profile_errors,
)
from nanobot.afsim.linter import lint_afsim
from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator
from nanobot.agent.tools.shell import ExecTool

_SYSTEM = """You are nanobot's AFSIM code-authoring ReAct agent.
Write actual AFSIM source, not ScenarioIR and not calls to a compiler. Preserve
all read-only request/specification/acceptance requirements. Do not replace RF
radar with geometric sensors or stocked weapons with empty mounts. Do not invent
simulation success. Tool observations and hashes are the authority, not your claim.
Each response is one JSON object, with action and a short reason (no reasoning
transcript). Actions:
- write_code: include code, the entire single-file AFSIM source, no Markdown.
- patch_code: include replacements:[{old,new}], each old string unique in the
  current source. Use small exact edits for observed errors; never change inputs.
- validate_static: lint and validate the current source.
- run_runtime: execute the current statically-verified source with mission.
- finish: only after host verification for the CURRENT version is complete.
Any edit invalidates prior verification. Unknown commands or script exceptions
must be fixed in source by you, then revalidated and rerun. You may validate or
revise more than once. Budget is bounded; never finish early or weaken the contract.
Single-file execution profile: no include, file_path, external data, host file I/O,
network, system commands or dynamic loading. File output must be output/<name>
with a simple basename. Always event_output file output/events.evt; enable the
requested detection/track/weapon events. end_time must match the request duration.
Use the packaged Skill reference for domain syntax, not as a code template.
Its version coverage is explicit; do not claim arbitrary AFSIM version support.
The current static validator is partial; runtime is the final grammar authority.
Control-only actions must be tiny JSON responses, not regenerated source. Keep
reason under 30 words. Never weaken host safety or read-only input constraints.
Use runtime_attempts for completed workflow milestones, not just recent messages.
Do not repeat a completed one-time action because it left recent_observations.
When static_validation_required is true, validate_static must precede run_runtime.
"""

_NONCOMBAT_REACT_ACTIONS = """Choose one action per response:
- write_code: {"action":"write_code","code":"complete AFSIM source"}.
- patch_code: {"action":"patch_code","replacements":[{"old":"unique exact text","new":"replacement"}]}.
- validate_static: check the current revision after each edit.
- run_runtime: request mission only if state.runtime_required and current static validation passed.
- finish: only when the current artifact hash matches all required host verification hashes.
- unsupported: the request cannot be fulfilled within the non-combat profile.
After editing, validate the new revision before attempting a further edit or run.
Use the current static errors or first runtime diagnostic to repair failed revisions.
Do not repeat a validation or run on an unchanged failed revision; repair the source first.
"""

# This is an execution profile, not a claim to support all AFSIM syntax. Unknown
# scenario commands still go to mission for diagnosis; external resources don't.
_OUTPUT = re.compile(r"output/[A-Za-z][A-Za-z0-9_.-]*\.(?:evt|aer|log|txt)")
_EVENT = re.compile(r"^\s*(\d+(?:\.\d+)?)\s+([A-Z][A-Z0-9_]+)\s+(\S+)(?:\s+(\S+))?")
_EXTERNAL = re.compile(
    r"\b(?:include\w*|\w*file_path|\w*path_variable|plugin\w*|dll\w*|library_name|"
    r"WsfFile\w*|WsfXIO\w*|FileIO|FileStream|Stream|Socket|System|Process|Exec|Path|"
    r"dis_interface|xio_interface|system|system_command|shell|load_library|script_interface)\b",
    re.IGNORECASE,
)
# Restrict script call names to simulation-only operations. More interfaces need
# an explicit profile extension before running, not a hidden sandbox exemption.
_SCRIPT_CALLS = {
    "if", "Weapon", "Sensor", "FindPlatform", "IsValid", "MakeTrack", "Fire",
    "TurnOn", "TurnOff", "StartTracking", "StopTracking", "SelectMode",
    "Platform", "Track", "TrackId", "Name", "Side", "writeln", "write",
}


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _profile_errors(code: str) -> list[str]:
    errors = []
    if len(code.encode("utf-8")) > 2_000_000 or "\x00" in code:
        return ["Source exceeds single-file limits or contains NUL"]
    script = False
    event_file = False
    for number, raw in enumerate(code.splitlines(), 1):
        line = raw.split("#", 1)[0].split("//", 1)[0].strip()
        if not line:
            continue
        if _EXTERNAL.search(line):
            errors.append(f"line {number}: external resources/host interfaces are outside execution profile")
        if line.startswith(("execute ", "script ", "on_initialize", "on_update")):
            script = True
        if script:
            calls = re.findall(r"\b([A-Za-z_]\w*)\s*\(", line)
            unknown = sorted(set(calls) - _SCRIPT_CALLS)
            if unknown:
                errors.append(f"line {number}: script calls outside execution profile: {unknown}")
        if line in {"end_execute", "end_script", "end_on_initialize", "end_on_update"}:
            script = False
        tokens = line.split()
        for index, token in enumerate(tokens):
            value = token.strip('";,()')
            if (value in {"m/s", "m/sec", "ft/s", "ft/sec", "km/h", "km/hr", "deg/s", "deg/sec", "rad/s"}
                    and index > 0 and re.fullmatch(r"[-+\deE.]+", tokens[index - 1])):
                continue  # Dimensioned numeric units are not filesystem paths.
            if (re.search(r"(?:[A-Za-z]:[\\/]|\.\.[\\/]|[A-Za-z_][\w.-]*[/\\][\w.-]+)", value)
                    and not _OUTPUT.fullmatch(value)):
                errors.append(f"line {number}: external path token is outside execution profile")
        if tokens[0] in {"file", "log_file"}:
            value = " ".join(tokens[1:]).strip('"')
            if not _OUTPUT.fullmatch(value):
                errors.append(f"line {number}: outputs must use output/<simple-name>.(evt/aer/log/txt)")
            event_file |= tokens[0] == "file" and value == "output/events.evt"
        # No quoted paths outside the output folder, including paths in scripts.
        for value in re.findall(r'"([^"\n]*)"', line):
            if any(char in value for char in ("/", "\\", ":")) and not _OUTPUT.fullmatch(value):
                errors.append(f"line {number}: external path/URL in string is not allowed")
    if not event_file or not re.search(r"(?m)^\s*event_output\s*$", code):
        errors.append("event_output must write output/events.evt for fresh runtime evidence")
    return errors


def _roster(code: str) -> dict[str, str]:
    roster = {}
    current = None
    for raw in code.splitlines():
        line = raw.split("#", 1)[0].strip()
        match = re.fullmatch(r"platform\s+(\S+)\s+(\S+)", line)
        if match:
            current = match[1]
            roster[current] = ""
        elif current and line.startswith("side "):
            roster[current] = line.split()[1]
        elif line == "end_platform":
            current = None
    return roster


def _blocks(code: str, kind: str) -> dict[str, tuple[str, str]]:
    pattern = rf"(?ms)^[ \t]*(?:add |edit )?{kind}[ \t]+(\S+)(?:[ \t]+(\S+))?[ \t]*\n(.*?)^[ \t]*end_{kind}[ \t]*$"
    return {name: (base or "", body) for name, base, body in re.findall(pattern, code)}


def _ir_component_errors(code: str, spec: dict) -> list[str]:
    """Check supported mounted components against the read-only typed spec.

    This deliberately does not pretend to be a complete AFSIM semantic parser.
    Unsupported/missing translations fail rather than silently removing mounts.
    """
    errors = []
    platforms, types = _blocks(code, "platform"), _blocks(code, "platform_type")
    sensors, weapons = _blocks(code, "sensor"), _blocks(code, "weapon")
    patterns = _blocks(code, "antenna_pattern")
    sensor_ir = {sensor["sensor_type_id"]: sensor for sensor in spec["sensors"]}

    def expand(table: dict, base: str, body: str) -> tuple[str, str]:
        seen = set()
        while base in table and base not in seen:
            seen.add(base)
            base, parent = table[base]
            body = parent + "\n" + body
        return base, body

    def scalar(body: str, key: str, units: dict) -> float | None:
        matches = re.findall(rf"(?m)^[ \t]*{key}[ \t]+([-+\deE.]+)[ \t]+(\S+)[ \t]*$", body)
        if not matches:
            return None
        number, unit = matches[-1]
        factor = units.get(unit.lower())
        return float(number) * factor if factor is not None else None

    def equal(body: str, key: str, value: float, units: dict, label: str) -> None:
        actual = scalar(body, key, units)
        if actual is None or abs(actual - value) > max(abs(value) * 1e-6, 1e-15):
            errors.append(f"{label}: read-only IR requires {key}={value}, source gives {actual}")

    for platform in spec["platforms"]:
        pid = platform["platform_id"]
        if pid not in platforms:
            continue  # Roster validation gives the primary diagnostic.
        base, body = platforms[pid]
        _, body = expand(types, base, body)
        mounts = _blocks(body, "sensor")
        for mount in platform["sensors"]:
            label = f"{pid}/{mount['instance_name']}"
            if mount["instance_name"] not in mounts:
                errors.append(f"{label}: missing mounted sensor from read-only IR")
                continue
            base, config = mounts[mount["instance_name"]]
            base, config = expand(sensors, base, config)
            required = sensor_ir[mount["sensor_type_id"]]
            if base != required["base_type"]:
                errors.append(f"{label}: sensor base differs from read-only IR {required['base_type']}")
            if mount.get("enabled", True) and re.search(r"(?m)^[ \t]*off[ \t]*$", config):
                errors.append(f"{label}: required sensor is disabled")
            equal(config, "frame_time", required["frame_time_s"], {"sec": 1, "s": 1}, label)
            equal(config, "maximum_range", required["maximum_range_m"], {"m": 1, "km": 1000, "nmi": 1852}, label)
            rf = required.get("radar")
            if rf:
                equal(config, "frequency", rf["frequency_hz"], {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}, label)
                equal(config, "power", rf["power_w"], {"watts": 1, "w": 1, "kw": 1000}, label)
                noise = scalar(config, "noise_power", {"watts": 1, "w": 1})
                dbw = scalar(config, "noise_power", {"dbw": 1})
                if dbw is not None:
                    noise = 10 ** (dbw / 10)
                if noise is None or abs(noise - rf["noise_power_w"]) > rf["noise_power_w"] * 1e-6:
                    errors.append(f"{label}: receiver noise differs from read-only RF IR")
                antenna_names = re.findall(r"(?m)^[ \t]*antenna_pattern[ \t]+(\S+)[ \t]*$", config)
                gains = [scalar(patterns.get(name, ("", ""))[1], "peak_gain", {"db": 1}) for name in antenna_names]
                expected_gains = [rf["tx_antenna_gain_db"], rf["rx_antenna_gain_db"]]
                if gains != expected_gains:
                    errors.append(f"{label}: TX/RX antenna gains differ from read-only RF IR {expected_gains}")
        mounts = _blocks(body, "weapon")
        for mount in platform["weapons"]:
            label = f"{pid}/{mount['instance_name']}"
            if mount["instance_name"] not in mounts:
                errors.append(f"{label}: missing stocked weapon from read-only IR")
                continue
            base, config = expand(weapons, *mounts[mount["instance_name"]])
            quantities = re.findall(r"(?m)^[ \t]*quantity[ \t]+(\d+)[ \t]*$", config)
            if base != mount["weapon_type"] or not quantities or int(quantities[-1]) != mount["quantity"]:
                errors.append(f"{label}: weapon base/stock differs from read-only IR")
    return errors


def extract_scenario_ir(llm: Any, request: str, hints: dict, *, max_rounds: int = 3,
                        max_tokens: int = 8192, acceptance: dict | None = None) -> dict:
    """Extract/repair a typed specification, without invoking an AFSIM compiler."""
    from pydantic import ValidationError

    from nanobot.afsim.capabilities import DEFAULT_CAPABILITY_REGISTRY
    from nanobot.afsim.schemas import ScenarioIR
    from nanobot.agent.tools.nl_scenario_planner import (
        _build_system_prompt,
        _sync_intents,
        normalize_ir_payload,
    )

    head = [{"role": "system", "content": _build_system_prompt(DEFAULT_CAPABILITY_REGISTRY)},
            {"role": "user", "content": json.dumps({"request": request, "hints": hints, "read_only_acceptance": acceptance or {}}, ensure_ascii=False)}]
    messages = list(head)
    trace = []
    for step in range(1, max(1, min(max_rounds, 8)) + 1):
        raw = llm.chat(messages, temperature=0.1, max_tokens=max_tokens, json_object=True)
        secret = getattr(llm, "api_key", "")
        if secret and secret in raw:
            return {"success": False, "reason": "secret_in_response", "trace": trace, "compiler_used": False}
        if getattr(llm, "last_finish_reason", None) == "length":
            trace.append({"round": step, "stage": "extract_ir", "ok": False, "errors": ["IR response truncated"]})
            break
        try:
            payload = json.loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("IR must be a JSON object")
            if "__out_of_scope__" in payload:
                return {"success": False, "reason": str(payload["__out_of_scope__"]), "trace": trace}
            payload, normalizations = normalize_ir_payload(payload)
            normalizations += _sync_intents(payload)
            scenario = ScenarioIR.model_validate(payload)
            if not scenario.platforms or not scenario.sensors:
                raise ValueError("IR must contain platforms and sensors")
            if hints.get("duration_s") is not None and abs(scenario.mission.duration_s - float(hints["duration_s"])) > 1e-6:
                raise ValueError("IR duration must match read-only caller duration")
            expected = (acceptance or {}).get("expected_platforms")
            if expected is not None and {p.platform_id: p.side.value for p in scenario.platforms} != expected:
                raise ValueError(f"IR roster/sides must match read-only caller acceptance {expected}")
            trace.append({"round": step, "stage": "extract_ir" if step == 1 else "repair_ir",
                          "ok": True, "normalizations": normalizations})
            return {"success": True, "scenario_ir": scenario.model_dump(mode="json"), "trace": trace,
                    "validation_scope": "scenario_ir_schema_only", "compiler_used": False}
        except (ValueError, TypeError, KeyError, ValidationError) as exc:
            trace.append({"round": step, "stage": "extract_ir" if step == 1 else "repair_ir",
                          "ok": False, "errors": [str(exc)[:4000]]})
            messages = [*head, {"role": "assistant", "content": raw},
                        {"role": "user", "content": "Repair the full ScenarioIR, preserving the request: " + str(exc)[:4000]}]
    return {"success": False, "reason": "ir_extraction_failed", "trace": trace, "compiler_used": False}


@dataclass
class _Revision:
    code: str = ""
    folder: Path | None = None
    number: int = 0
    static: dict = field(default_factory=dict)
    runtime: dict = field(default_factory=dict)
    static_hash: str | None = None
    runtime_hash: str | None = None

    @property
    def digest(self) -> str:
        return _hash(self.code)

    @property
    def entry(self) -> Path | None:
        return self.folder / "scenario.txt" if self.folder else None

    def unchanged(self) -> bool:
        entry = self.entry
        try:
            return entry is not None and entry.read_bytes() == self.code.encode("utf-8")
        except OSError:
            return False

    def verified(self, runtime_required: bool) -> bool:
        return bool(self.code and self.unchanged() and self.static.get("ok")
                    and self.static_hash == self.digest and (not runtime_required or (
                        self.runtime.get("ok") and self.runtime_hash == self.digest)))


def _runtime_feedback(observation: dict) -> dict:
    """Expose actionable mission evidence to the agent, not a second full log."""
    feedback = {key: value for key, value in observation.items() if key != "log_excerpt"}
    if observation.get("exit_code") not in (0, None):
        # Missing events are merely downstream effects of a parser/load error.
        feedback.pop("acceptance_errors", None)
    lines = observation.get("log_excerpt", "").splitlines()
    for index, line in enumerate(lines):
        if re.search(r"\*{5}\s+ERROR|Script Exception", line, re.IGNORECASE):
            feedback["first_diagnostic"] = "\n".join(
                part.strip() for part in lines[index:index + 3] if part.strip()
            )[:600]
            break
    return feedback


class AfsimCodeReAct:
    """Model-authored code loop; strategies share the same host verification gates."""

    def __init__(
        self, llm: Any, output_root: Path, *, runtime_validate: bool = False,
        max_steps: int = 12, max_tokens: int = 8192, runtime_timeout_s: int = 30,
        exec_tool: ExecTool | None = None, strategy: str = "react", noncombat: bool = False,
    ) -> None:
        if strategy not in CODEGEN_STRATEGIES:
            raise ValueError("Unknown codegen strategy")
        self.strategy = strategy
        self.noncombat = noncombat or strategy != "react"
        self.llm = llm
        self.root = Path(output_root).resolve()
        self.runtime_validate = runtime_validate
        self.max_steps = max(1, min(int(max_steps), 32))
        self.max_tokens = int(max_tokens)
        self.timeout = max(1, min(int(runtime_timeout_s), 600))
        self.exec_tool = exec_tool or ExecTool(working_dir=str(self.root))
        # Package-relative knowledge travels with the Skill; no installation paths,
        # scenario renderer, shell access or implicit workspace overrides are added.
        self.authoring_guidance = files("nanobot").joinpath(
            "skills", "afsim-scenario", "references", "code-authoring.md",
        ).read_text(encoding="utf-8")
        if not self.authoring_guidance.strip():
            raise ValueError("AFSIM code-authoring Skill reference is empty")

    def _static(self, code: str, hints: dict, spec: dict | None, acceptance: dict) -> dict:
        lint = lint_afsim(code)
        report = ScenarioValidator(code).validate_all()
        errors = _profile_errors(code)
        errors += [f"line {d.line} {d.code}: {d.message}" for d in lint.diagnostics
                   if d.severity.value == "error"]
        errors += [f"{i.rule_id}: {i.description}" for i in report.issues if i.severity == "error"]
        duration = spec["mission"]["duration_s"] if spec else hints.get("duration_s")
        if (spec and hints.get("duration_s") is not None
                and abs(float(spec["mission"]["duration_s"]) - float(hints["duration_s"])) > 1e-6):
            errors.append("Model IR duration conflicts with read-only caller duration")
        if duration is not None:
            times = re.findall(r"(?m)^\s*end_time\s+([\d.]+)\s+(sec|s|min|hr)\s*$", code)
            seconds = [float(value) * {"sec": 1, "s": 1, "min": 60, "hr": 3600}[unit]
                       for value, unit in times]
            if len(seconds) != 1 or abs(seconds[0] - float(duration)) > 1e-6:
                errors.append(f"end_time must equal read-only duration {duration} sec")
        expected = acceptance.get("expected_platforms")
        if spec:
            ir_roster = {p["platform_id"]: p["side"] for p in spec["platforms"]}
            if expected is not None and expected != ir_roster:
                errors.append("Model IR roster conflicts with read-only caller platform contract")
            expected = ir_roster
            # Do not silently replace a real RF sensor with geometry.
            for sensor in spec["sensors"]:
                if not re.search(rf"(?m)^\s*(?:add )?sensor\s+\S+\s+{re.escape(sensor['base_type'])}\s*$", code):
                    errors.append(f"read-only IR requires sensor base {sensor['base_type']}")
            errors += _ir_component_errors(code, spec)
        if expected is not None and _roster(code) != expected:
            errors.append(f"platform roster/sides differ from read-only contract: expected {expected}, got {_roster(code)}")
        return {"ok": not errors, "errors": errors[:60], "score": report.score,
                "warnings": [i.description for i in report.issues if i.severity != "error"],
                "validation_scope": "partial_static_rules_and_provided_contract"}

    def _runtime(
        self, folder: Path, code: str, acceptance: dict, *, mission_exe: str | None = None,
    ) -> dict:
        executable = mission_exe or os.environ.get("AFSIM_MISSION_EXE", "")
        if not executable:
            from nanobot.config.loader import load_config

            try:
                executable = load_config().afsim.mission_exe
            except Exception:
                return {"ok": False, "blocked": True, "error": "Unable to load host AFSIM configuration"}
        if not executable:
            return {"ok": False, "blocked": True, "error": "Configure AFSIM mission.exe in Settings or set host AFSIM_MISSION_EXE to enable runtime validation"}
        exe = Path(executable).expanduser().resolve()
        if not exe.is_file() or exe.name.lower() not in {"mission.exe", "mission"}:
            return {"ok": False, "blocked": True, "error": "AFSIM_MISSION_EXE must be an existing mission executable"}
        args = [str(exe), "scenario.txt"]
        command = subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)
        # Respect all existing command/workspace/sandbox policies. In restricted
        # mode an external exe may be denied: report it, never exempt ourselves.
        prepared = self.exec_tool._prepare_command(command, str(folder), timeout=self.timeout)
        if isinstance(prepared, str):
            return {"ok": False, "blocked": True, "error": prepared}
        (folder / "output").mkdir(exist_ok=True)
        start = perf_counter()
        try:
            if os.name != "nt" and (self.exec_tool.sandbox or self.exec_tool.path_prepend or self.exec_tool.path_append):
                process = subprocess.run(["/bin/sh", "-c", prepared.command], cwd=prepared.cwd,
                                         env=prepared.env, capture_output=True, timeout=prepared.timeout,
                                         encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            else:
                process = subprocess.run(args, cwd=prepared.cwd, env=prepared.env,
                                         capture_output=True, timeout=prepared.timeout,
                                         encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
            log = process.stdout + process.stderr
            exit_code = process.returncode
        except subprocess.TimeoutExpired as exc:
            log = (exc.stdout or b"") + (exc.stderr or b"")
            if isinstance(log, bytes):
                log = log.decode("utf-8", errors="replace")
            exit_code = None
            log += "\nRuntime timeout"
        (folder / "mission_stdout.txt").write_text(log, encoding="utf-8")
        unchanged = (folder / "scenario.txt").read_bytes() == code.encode("utf-8")
        faults = [line for line in log.splitlines() if re.search(
            r"\*{5}\s+(?:ERROR|FATAL)|Script Exception|Runtime timeout", line, re.IGNORECASE)]
        complete = bool(re.search(r"(?m)^\s*Simulation complete\s*$", log))
        events = []
        event_path = folder / "output/events.evt"
        if event_path.is_file():
            for line in event_path.read_text(encoding="utf-8", errors="replace").splitlines():
                match = _EVENT.match(line)
                if match:
                    time, event, source, target = match.groups()
                    sensor = re.search(r"\bSensor:\s+(\S+)", line)
                    events.append({"time_s": float(time), "event_type": event,
                                   "source_platform": source, "target_platform": target,
                                   "sensor_name": sensor[1] if sensor else None, "line": line})
                elif events:
                    events[-1]["line"] += "\n" + line
        failures = []
        observers = {e["source_platform"] for e in events if e["event_type"] == "SENSOR_TRACK_INITIATED"}
        if len(observers) < acceptance.get("minimum_observers", 0):
            failures.append(f"only {len(observers)} observing platforms; expected >= {acceptance['minimum_observers']}")
        for assertion in acceptance.get("event_assertions", []):
            matches = [e for e in events if all(assertion.get(key) is None
                       or (key == "sensor_name" and not e["event_type"].startswith("SENSOR_"))
                       or e[key] == assertion[key]
                       for key in ("event_type", "source_platform", "target_platform", "sensor_name"))
                       and (not assertion.get("detected_only") or re.search(r"\bDetected:\s*(?:1|true)\b", e["line"]))]
            if len(matches) < assertion.get("minimum_count", 1):
                failures.append(f"unmet read-only event assertion {assertion}; got {len(matches)}")
        if "scheduled_engagements" in acceptance:
            fires = [e for e in events if e["event_type"] == "WEAPON_FIRED"]
            schedule = acceptance["scheduled_engagements"]
            if len(fires) != len(schedule):
                failures.append(f"read-only IR schedules {len(schedule)} fires; runtime observed {len(fires)}")
            for engagement in schedule:
                matches = [e for e in fires if e["source_platform"] == engagement["shooter_platform"]
                           and e["target_platform"] == engagement["target_platform"]
                           and abs(e["time_s"] - engagement["fire_time_s"]) < 1e-4
                           and re.search(rf"\(\s*{re.escape(engagement['weapon_name'])}\s*\)", e["line"])]
                if len(matches) != 1:
                    failures.append(f"runtime does not preserve read-only IR scheduled engagement {engagement['engagement_id']}")
        counts = {}
        for event in events:
            name = event["event_type"]
            counts[name] = counts.get(name, 0) + 1
        return {"ok": exit_code == 0 and complete and unchanged and not faults and not failures,
                "exit_code": exit_code, "simulation_complete": complete, "source_unchanged": unchanged,
                "faults": faults, "acceptance_errors": failures, "event_counts": counts,
                "observing_platforms": len(observers), "process_wall_s": round(perf_counter() - start, 3),
                "warnings": [line for line in log.splitlines() if "***** WARNING" in line],
                "log_excerpt": log[-16000:]}

    def run(self, request: str, hints: dict | None = None, scenario_ir: dict | None = None,
            acceptance: dict | None = None) -> dict:
        plan = CodeStrategy(self.strategy) if self.strategy != "react" else None
        if self.noncombat and scenario_ir is not None:
            raise ValueError("The non-combat codegen profile requires direct natural-language input")
        hints, spec = copy.deepcopy(hints or {}), copy.deepcopy(scenario_ir)
        contract = copy.deepcopy(acceptance or {})
        if spec:
            contract["event_assertions"] = [*contract.get("event_assertions", []), *spec.get("assertions", [])]
            contract["scheduled_engagements"] = spec.get("engagements", [])
        source = {"request": request, "hints": hints, "scenario_ir": spec, "acceptance": contract}
        source_hash = _hash(json.dumps(source, ensure_ascii=False, sort_keys=True))
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "request.txt").write_bytes(request.encode("utf-8"))
        _json(self.root / "source.json", source)
        current = _Revision()
        versions = 0
        branches: list[_Revision] = []
        trace = []
        success, reason = False, "max_steps"
        truncated_retry_used = False
        protocol_note = ""

        def observe(action: str, decision: dict) -> dict:
            nonlocal current, versions
            if action in {"write_code", "patch_code"}:
                if action == "write_code":
                    candidate = decision["code"]
                    if not isinstance(candidate, str) or not candidate.strip():
                        raise ValueError("write_code requires complete non-empty source")
                else:
                    replacements = decision.get("replacements")
                    if not current.code or not isinstance(replacements, list) or not replacements:
                        raise ValueError("patch_code requires current code and non-empty replacements")
                    candidate = current.code
                    for replacement in replacements:
                        old, new = replacement["old"], replacement["new"]
                        if not isinstance(old, str) or not old or not isinstance(new, str) or candidate.count(old) != 1:
                            raise ValueError("Each patch old string must occur exactly once")
                        candidate = candidate.replace(old, new, 1)
                contents = candidate.encode("utf-8")
                if len(contents) > 2_000_000:
                    raise ValueError("Source exceeds 2 MB limit")
                if plan and phase and phase.drafting and any(candidate == branch.code for branch in branches):
                    raise ValueError("Draft duplicates another candidate; independently choose a different structure")
                if plan and not (phase and phase.drafting) and candidate == current.code:
                    raise ValueError("Repair must change the current source")
                versions += 1
                folder = self.root / f"version_{versions:03d}"
                folder.mkdir()
                (folder / "scenario.txt").write_bytes(contents)
                current = _Revision(candidate, folder, versions)
                if plan:
                    plan.edited()
                return {"ok": True, "version": versions, "artifact_hash": current.digest,
                        "message": "Model-authored revision saved; all verification invalidated"}
            if action in {"validate_static", "run_runtime"}:
                if action == "run_runtime":
                    if not self.runtime_validate:
                        raise ValueError("Runtime not authorized by caller (runtime_validate=false)")
                    if not current.static.get("ok") or current.static_hash != current.digest:
                        raise ValueError("Current source must pass static validation before runtime")
                if not current.code:
                    raise ValueError("No source yet")
                if not current.unchanged():
                    raise ValueError("Source changed outside the model action loop")
                if action == "validate_static":
                    current.static_hash = None
                    checked = self._static(current.code, hints, spec, contract)
                    if self.noncombat and (outside_profile := noncombat_profile_errors(current.code)):
                        checked = {**checked, "ok": False, "errors": [*outside_profile, *checked["errors"]][:60]}
                    _json(current.folder / "static.json", checked)
                    current.static = checked
                    current.static_hash = current.digest if checked["ok"] else None
                    return checked
                # Execute each immutable version once; never reuse stale event files.
                current.runtime_hash = None
                if not current.runtime:
                    current.runtime = self._runtime(current.folder, current.code, contract)
                _json(current.folder / "runtime.json", current.runtime)
                current.runtime_hash = current.digest if current.runtime.get("ok") else None
                return current.runtime
            if action == "finish":
                if not current.verified(self.runtime_validate):
                    raise ValueError("Cannot finish: current source lacks required host verification")
                return {"ok": True, "verified_current_hash": current.digest}
            if plan:
                return plan.record(action, decision, current.digest)
            raise ValueError(f"Unknown action {action}; no arbitrary tools or shell are available")

        def record(action: str, outcome: dict, *, actor: str = "model", note: str = "") -> None:
            trace.append({"step": step, "phase": phase.name if phase else "act", "actor": actor,
                          "action": action, "reason": note, "version": current.number,
                          "artifact_hash": current.digest, "observation": copy.deepcopy(outcome)})
            _json(self.root / "trace.json", trace)

        def safely_observe(action: str, decision: dict) -> dict:
            try:
                return observe(action, decision)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                return {"ok": False, "error": str(exc)[:2000]}

        for step in range(1, self.max_steps + 1):
            phase = plan.phase(bool(current.code), current.verified(self.runtime_validate), len(branches)) if plan else None
            # Each breadth draft sees the request, not the other draft or its observations.
            isolated = bool(phase and phase.drafting)
            view = _Revision() if isolated else current
            state = {"version": view.number, "code": view.code, "artifact_hash": view.digest,
                     "static": view.static, "runtime": view.runtime, "validated_artifact_hash": view.static_hash,
                     "runtime_artifact_hash": view.runtime_hash, "runtime_required": self.runtime_validate,
                     "remaining_calls": self.max_steps - step + 1, "protocol_note": protocol_note,
                     "static_validation_required": not view.code or view.static_hash != view.digest,
                     "runtime_attempts": [
                         {"step": row["step"], "version": row["version"],
                          "exit_code": row["observation"]["exit_code"],
                          "simulation_complete": row["observation"].get("simulation_complete", False),
                          "faults": [str(f)[:300] for f in row["observation"].get("faults", [])[:4]]}
                         for row in (() if isolated else trace)
                         if row["action"] == "run_runtime" and "exit_code" in row["observation"]
                     ],
                     "recent_observations": [{"action": row["action"], "observation": (
                         _runtime_feedback(row["observation"]) if self.noncombat and row["action"] == "run_runtime"
                         else row["observation"])} for row in (() if isolated else trace[-6:])]}
            if self.noncombat:
                state["runtime"] = _runtime_feedback(view.runtime)
                system = AUTHORING_PROFILE + "\n"
                if plan and phase:
                    state.update(plan.context(phase))
                    system += "Current phase: " + phase.instruction
                else:
                    system += _NONCOMBAT_REACT_ACTIONS
            else:
                system = _SYSTEM + "\n\n" + self.authoring_guidance
            try:
                chat_options = {"temperature": 0.1, "max_tokens": self.max_tokens, "json_object": True}
                if truncated_retry_used:
                    chat_options["reasoning_effort"] = "low"
                raw = self.llm.chat([{"role": "system", "content": system},
                                     {"role": "user", "content": json.dumps(
                                         {"read_only_source": source, "state": state}, ensure_ascii=False)}],
                                    **chat_options)
            except Exception as exc:
                reason = "model_error"
                record("model_error", {"ok": False, "error": type(exc).__name__})
                break
            if getattr(self.llm, "last_finish_reason", None) == "length":
                record("invalid_response", {"ok": False, "error": "Model response was truncated; no source/actions applied",
                                            "usage": getattr(self.llm, "last_usage", None)})
                reason = "truncated_response"
                if truncated_retry_used:
                    break
                truncated_retry_used = True
                protocol_note = "Previous response was truncated. Return only the JSON required in the current phase; no extra prose."
                continue
            reason = "max_steps"
            secret = getattr(self.llm, "api_key", "")
            if secret and secret in raw:
                reason = "secret_in_response"
                break
            (self.root / f"response_{step:03d}.json").write_bytes(raw.encode("utf-8"))
            action, note = "invalid_response", ""
            try:
                decision = json.loads(raw)
                if not isinstance(decision, dict) or not isinstance(decision.get("action"), str):
                    raise ValueError("Response must be a JSON object with a string action")
                action, note = decision["action"], str(decision.get("reason", ""))[:300]
                if self.noncombat and action == "unsupported":
                    reason = "unsupported_request"
                    record(action, {"ok": False, "error": "Request outside the codegen profile"})
                    break
                if phase and action not in phase.actions:
                    raise ValueError(f"Phase {phase.name} accepts only {', '.join(phase.actions)}")
                outcome = safely_observe(action, decision)
            except (ValueError, TypeError) as exc:
                outcome = {"ok": False, "error": str(exc)[:2000]}
            record(action, outcome, note=note)
            protocol_note = outcome.get("error", "")
            if not outcome["ok"]:
                continue
            if not plan:
                if action == "finish":
                    success, reason = True, "success"
                    break
                continue
            # For phased runs a successful response has cleared the previous
            # truncation; any later recovery is still limited by max_steps.
            truncated_retry_used = False
            if action in {"write_code", "patch_code"}:
                checked = safely_observe("validate_static", {})
                record("validate_static", checked, actor="host")
                if checked["ok"] and self.runtime_validate:
                    record("run_runtime", safely_observe("run_runtime", {}), actor="host")
                if isolated:
                    branches.append(current)
                    if len(branches) < 2:
                        continue
                    # Choose by observed results, never by a model's candidate rating.
                    current = max(branches, key=lambda revision: (
                        revision.verified(self.runtime_validate), bool(revision.static.get("ok")),
                        revision.static.get("score", 0), -len(revision.static.get("warnings", [])),
                    ))
                    record("select_branch", {"ok": True, "selected_version": current.number,
                           "candidates": [{"version": branch.number, "artifact_hash": branch.digest,
                                           "static_ok": bool(branch.static.get("ok")),
                                           "runtime_ok": bool(branch.runtime.get("ok"))} for branch in branches]}, actor="host")
            if current.verified(self.runtime_validate) and (
                plan.name != "verify" or plan.reviewed_hash == current.digest
            ):
                record("finish", observe("finish", {}), actor="host")
                success, reason = True, "success"
                break

        unchanged = current.unchanged()
        source_unchanged = (
            source_hash == _hash(json.dumps(source, ensure_ascii=False, sort_keys=True))
            and (self.root / "request.txt").read_bytes() == request.encode("utf-8")
            and json.loads((self.root / "source.json").read_text(encoding="utf-8")) == source
        )
        _json(self.root / "trace.json", trace)
        passed = success and unchanged and source_unchanged
        if success and not passed:
            reason = "artifact_or_input_changed"
        runtime_verified = passed and self.runtime_validate
        result = {"success": passed, "termination_reason": reason, "runtime_verified": runtime_verified,
                  "validation_scope": "afsim_runtime_and_provided_contract" if runtime_verified else "partial_static_rules_and_provided_contract",
                  "compiler_used": False, "rag_used": False, "code_author": "llm",
                  "orchestration": f"code_{self.strategy}", "codegen_strategy": self.strategy,
                  "llm_calls": step, "versions": versions, "trace": trace, "afsim_code": current.code,
                  "artifact_hash": current.digest, "validated_artifact_hash": current.static_hash,
                  "runtime_artifact_hash": current.runtime_hash, "source_unchanged": unchanged,
                  "input_unchanged": source_unchanged, "input_hash": source_hash,
                  "scenario_ir": spec, "static": current.static, "runtime": current.runtime,
                  "skill_context": {"name": "afsim-scenario", "reference": "references/code-authoring.md",
                                    "sha256": _hash(self.authoring_guidance)} if not self.noncombat else None,
                  "authoring_profile": "single_file_noncombat" if self.noncombat else "single_file",
                  "reviewed_artifact_hash": plan.reviewed_hash if plan else None,
                  "project": {"project_root": str(self.root), "entry": str(current.entry) if current.entry else None}}
        _json(self.root / "result.json", result)
        return result
