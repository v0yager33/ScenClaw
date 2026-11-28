"""Phase protocols for direct, non-combat AFSIM code authoring."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

CODEGEN_STRATEGIES = ("react", "self-ask", "step-back", "verify", "breadth")

AUTHORING_PROFILE = """You author single-file, non-combat AFSIM 2.9 simulation source.
The request and acceptance criteria are read-only. Do not add weapons, combat,
combat sensors, scripts, external resources, network, or host interfaces. If the
request needs capabilities outside this profile, return {"action":"unsupported"}.
Return one JSON object with action and the fields for the current phase only.
Only the host may report validation or runtime success. On a failed check,
repair the model-authored source using its concrete diagnostics. Do not weaken
or reinterpret a requirement to make a failed check pass.

Use one lowercase directive per line, with no scenario/simulation wrapper or
markdown. Define platform_type before instances. Use `position <latitude> <longitude> altitude
<value> m` as one directive, with n/s/e/w suffixes. Altitude is not a standalone
command. Route points take altitude and speed; the first point matches the
initial position. End time must match the request; use sec.
For a platform with sensing, define its platform_type based on WSF_PLATFORM.
Inside that type, declare `sensor <name> WSF_GEOMETRIC_SENSOR`, its fields and
`end_sensor`. Declare `processor <name> WSF_TRACK_PROCESSOR` and `end_processor`
as a sibling, not inside the sensor; do not use a track_processor directive.
The platform instance references that type, not a bare sensor declaration.
Use flags such as on and reports_bearing without a Boolean argument.
Use event_output / file output/events.evt and explicitly enable requested
non-combat events. File paths may use only simple basenames under output/.
On parser failure, prioritize the first reported error and source location;
events cannot exist until parsing succeeds. Respond only with the required JSON.
"""

# Match complete lines, including arguments, rather than trusting the first token.
# The localized grammar is only a scope check; the shared validator and mission
# still determine whether the accepted directives are valid in context.
_ID = r"[A-Za-z_][A-Za-z0-9_-]*"
_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
_TIME = rf"{_NUMBER}\s+(?:s|sec|min|hr)"
_LENGTH = rf"{_NUMBER}\s+(?:m|km|ft|nm)"
_ANGLE = rf"{_NUMBER}\s+deg"
_SPEED = rf"{_NUMBER}\s+(?:m/s|ft/s|km/h|knots)"
_OUTPUT = r"output/[A-Za-z][A-Za-z0-9_.-]*\.(?:evt|log|txt)"
_EVENTS = ("PLATFORM_ADDED", "PLATFORM_REMOVED", "PLATFORM_POSITION", "SENSOR_DETECTION_ATTEMPT",
           "SENSOR_TRACK_INITIATED", "SENSOR_TRACK_UPDATED", "SENSOR_TRACK_DROPPED")
_BLOCKS_AND_FLAGS = """
    event_output end_event_output end_platform_type end_platform end_mover route end_route
    end_sensor end_processor on off reports_location reports_range reports_bearing
    reports_elevation reports_velocity ignore_same_side
""".split()
_ARGUMENTS = {
    **dict.fromkeys(_BLOCKS_AND_FLAGS, ""),
    "end_time": _TIME, "frame_time": _TIME,
    "maximum_range": _LENGTH, "minimum_range": _LENGTH,
    "heading": _ANGLE, "pitch": _ANGLE, "roll": _ANGLE,
    "speed": _SPEED, "altitude": _LENGTH,
    "azimuth_field_of_view": rf"{_ANGLE}\s+{_ANGLE}",
    "elevation_field_of_view": rf"{_ANGLE}\s+{_ANGLE}",
    "position": rf"{_NUMBER}[ns]\s+{_NUMBER}[ew]\s+altitude\s+{_LENGTH}(?:\s+speed\s+{_SPEED})?",
    "side": _ID, "platform_type": rf"{_ID}\s+{_ID}", "platform": rf"{_ID}\s+{_ID}",
    "mover": r"WSF_(?:AIR|GROUND)_MOVER", "sensor": rf"{_ID}\s+WSF_GEOMETRIC_SENSOR",
    "processor": rf"{_ID}\s+WSF_TRACK_PROCESSOR", "file": _OUTPUT, "log_file": _OUTPUT,
    "enable": "|".join(_EVENTS), "disable": "|".join((*_EVENTS, "all")),
}
_LINE_ARGUMENTS = {key: re.compile(pattern, re.ASCII) for key, pattern in _ARGUMENTS.items()}


def noncombat_profile_errors(code: str) -> list[str]:
    errors = []
    platform_types = {"WSF_PLATFORM"}
    for number, raw in enumerate(code.split("\n"), 1):
        tokens = raw.split("#", 1)[0].strip(" \t\r").split(maxsplit=1)
        if not tokens:
            continue
        directive, *args = tokens
        pattern = _LINE_ARGUMENTS.get(directive)
        if pattern is None:
            errors.append(f"line {number}: directive outside the non-combat profile: {directive}")
        elif not pattern.fullmatch(args[0] if args else ""):
            errors.append(f"line {number}: invalid {directive} arguments for the non-combat profile; use one directive per line")
        elif directive in {"platform", "platform_type"}:
            name, base = args[0].split()
            if base not in platform_types:
                errors.append(f"line {number}: use WSF_PLATFORM or a previously declared local platform_type")
            elif directive == "platform_type":
                if name.upper().startswith("WSF_"):
                    errors.append(f"line {number}: local platform_type names cannot start with WSF_")
                else:
                    platform_types.add(name)
    return errors


@dataclass(frozen=True)
class Phase:
    name: str
    actions: tuple[str, ...]
    instruction: str
    drafting: bool = False


def _strings(value: object, name: str, low: int, high: int) -> list[str]:
    if (not isinstance(value, list) or not low <= len(value) <= high
            or any(not isinstance(item, str) or not item.strip() or len(item) > 480 for item in value)):
        raise ValueError(f"{name} must contain {low}–{high} non-empty short strings")
    if len({item.strip().casefold() for item in value}) != len(value):
        raise ValueError(f"{name} must be distinct")
    return [item.strip() for item in value]


@dataclass
class CodeStrategy:
    name: str
    notes: dict = field(default_factory=dict)
    review_issues: list[dict] = field(default_factory=list)
    reviewed_hash: str | None = None

    def phase(self, has_code: bool, verified: bool, branches: int) -> Phase:
        if self.name == "self-ask":
            if "questions" not in self.notes:
                return Phase("decompose", ("decompose",),
                             'Extract 2–3 concrete subquestions from the request. Return {"action":"decompose","questions":["..."]}.')
            index = len(self.notes["answers"])
            if index < len(self.notes["questions"]):
                return Phase("answer", ("answer",),
                             'Answer only state.active_question using the request and earlier answers. Return {"action":"answer","answer":"..."}.')
        if self.name == "step-back" and "principles" not in self.notes:
            return Phase("abstract", ("abstract",),
                         'Identify 2–5 reusable design rules for representing and checking the request; do not author code yet. Return {"action":"abstract","principles":["..."]}.')
        if self.name == "verify":
            if "checklist" not in self.notes:
                return Phase("checklist", ("checklist",),
                             'Extract 2–6 auditable checks from the request before seeing code. No invented requirements. Return {"action":"checklist","checks":["..."]}.')
            if verified and not self.review_issues:
                return Phase("review", ("review",),
                             'Independently compare current source and host observations to every checklist item. '
                             'Return {"action":"review","artifact_hash":"<copy state.artifact_hash>","findings":'
                             '[{"id":"c1","status":"pass|fail|unknown","evidence":"specific current source or host observation"}]}. '
                             'Cover every ID exactly once, without edits. Lack of concrete evidence is unknown, not pass.')
        if self.name == "breadth" and branches < 2:
            approach = ("prefer a minimal valid design with few components" if branches == 0
                        else "independently favor reusable type definitions and explicit event evidence")
            return Phase(f"draft_{branches + 1}", ("write_code",),
                         f"Author a complete candidate from scratch; {approach}. "
                         'Return {"action":"write_code","code":"the entire AFSIM source"}.', drafting=True)
        if not has_code:
            phase = {"self-ask": "synthesize", "step-back": "act"}.get(self.name, "author")
            return Phase(phase, ("write_code",),
                         'Author one complete source using the request and strategy notes. Return {"action":"write_code","code":"the entire AFSIM source"}.')
        return Phase("repair", ("patch_code", "write_code"),
                     'Fix the current diagnostics and review issues. Prefer {"action":"patch_code","replacements":[{"old":"exact unique text","new":"replacement"}]}; '
                     'when needed, return {"action":"write_code","code":"the entire AFSIM source"}.')

    def context(self, phase: Phase) -> dict:
        context = {"strategy": self.name, "phase": phase.name, "notes": self.notes,
                   "review_issues": self.review_issues}
        if phase.name == "answer":
            context["active_question"] = self.notes["questions"][len(self.notes["answers"])]
        return context

    def record(self, action: str, decision: dict, artifact_hash: str) -> dict:
        if action == "decompose":
            questions = _strings(decision.get("questions"), "questions", 2, 3)
            self.notes.update(questions=questions, answers=[])
            return {"ok": True, "questions": questions}
        if action == "answer":
            answer, = _strings([decision.get("answer")], "answer", 1, 1)
            index = len(self.notes["answers"])
            self.notes["answers"].append(answer)
            return {"ok": True, "question": self.notes["questions"][index], "answer": answer}
        if action == "abstract":
            self.notes["principles"] = _strings(decision.get("principles"), "principles", 2, 5)
            return {"ok": True, "principles": self.notes["principles"]}
        if action == "checklist":
            checks = _strings(decision.get("checks"), "checks", 2, 6)
            self.notes["checklist"] = {f"c{i}": text for i, text in enumerate(checks, 1)}
            return {"ok": True, "checklist": self.notes["checklist"]}
        if action != "review":
            raise ValueError("Unknown strategy action")
        findings = decision.get("findings")
        checklist = self.notes["checklist"]
        if decision.get("artifact_hash") != artifact_hash:
            raise ValueError("Review must reference state.artifact_hash for the current source")
        if not isinstance(findings, list) or len(findings) != len(checklist):
            raise ValueError("Review must cover each checklist ID exactly once")
        seen = set()
        for item in findings:
            if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                    or item["id"] not in checklist or item["id"] in seen
                    or item.get("status") not in ("pass", "fail", "unknown")
                    or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()
                    or len(item["evidence"]) > 600):
                raise ValueError("Invalid review finding; use a unique checklist ID, status and evidence")
            seen.add(item["id"])
        self.review_issues = [item for item in findings if item["status"] != "pass"]
        self.reviewed_hash = None if self.review_issues else artifact_hash
        return {"ok": not self.review_issues, "reviewed_artifact_hash": artifact_hash, "findings": findings}

    def edited(self) -> None:
        self.review_issues = []
        self.reviewed_hash = None
