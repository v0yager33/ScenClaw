"""Opt-in, static-only ReAct for the non-engagement cooperative survey fixture.

The upstream COA is read-only. Models select a bounded tool action; they cannot
supply coordinates, source text, platform definitions or executable commands.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator
from nanobot.afsim.compiler import compile_scenario
from nanobot.afsim.schemas import GeoPoint, RoutePointIR, ScenarioIR

GROUPS = ('ALPHA', 'BRAVO', 'CHARLIE')
PHASES = ('Phase_1', 'Phase_2', 'Phase_3')
STATIONS = (('IN1', 'IN2'), ('OBS1', 'OBS2'), ('OUT1', 'OUT2'))
CATALOG = {station: (-30.06 + 0.014 * phase + 0.002 * variant, 0.0005 * variant)
           for phase, choices in enumerate(STATIONS, 1) for variant, station in enumerate(choices)}
MARKER = re.compile(r'CHECKPOINT\s*=\s*([A-Z]+\d+)\b', re.I)
REPLAY = re.compile(r'^event_pipe\n[ \t]+file replay\.aer\nend_event_pipe\n', re.M)
NAME = 'cooperative_survey'
TARGET = 'charlie_02'
TOOLS = {
    'inspect_coa': 'Read the immutable COA and compare required checkpoints with the active local catalog.',
    'resolve_station': 'Load one missing checkpoint from the trusted synthetic fixture catalog. Input: station.',
    'build_ir': 'Construct the first candidate IR after the COA audit has no missing checkpoints.',
    'validate_ir': 'Independently audit the current IR against the source-derived waypoint requirements.',
    'repair_ir': 'Restore one observed missing checkpoint in the current IR. Input: platform, phase.',
    'compile': 'Compile only the current IR that passed its audit.',
    'validate_source': 'Check the current source with the native static validator and the replay contract.',
    'enable_replay': 'After an observed missing replay declaration, recompile the same verified IR with replay.',
}
ARGS = {'resolve_station': {'station'}, 'repair_ir': {'platform', 'phase'}}


class ChatClient(Protocol):
    def chat(self, messages: list[dict], *, max_tokens: int, json_object: bool) -> str: ...


def _sha(text: str | bytes) -> str:
    return hashlib.sha256(text.encode('utf-8') if isinstance(text, str) else text).hexdigest()


def _source_requirements(coa: dict) -> dict[tuple[str, str], str]:
    groups = [unit['unit_id'] for unit in coa['units']]
    phases = [phase['phase_id'] for phase in coa['phases']]
    if len(groups) != 3 or set(groups) != set(GROUPS) or tuple(phases) != PHASES:
        raise ValueError('Only the three-group cooperative survey fixture is supported')
    if any(not phase['transition_trigger'] for phase in coa['phases']):
        raise ValueError('Survey plan is missing phase conditions')
    required = {}
    for cell in coa['matrix']:
        group, phase = key = (cell['unit_id'], cell['phase_id'])
        actions = cell['actions']
        marks = MARKER.findall(' '.join(actions))
        if (group not in GROUPS or phase not in PHASES or key in required or len(actions) < 2
                or len(marks) != 1 or marks[0].upper() not in STATIONS[PHASES.index(phase)]):
            raise ValueError(f'Invalid survey requirement: {key}')
        required[key] = marks[0].upper()
    if len(required) != 9 or len({required[group, PHASES[1]] for group in GROUPS}) < 2:
        raise ValueError('Survey matrix must contain all nine cells and diversified sampling checkpoints')
    return required


def _point(group: str, instance: int, station: tuple[float, float] | None = None) -> GeoPoint:
    longitude, shift = station or (-30.06, 0.0)
    return GeoPoint(latitude_deg=0.015 - 0.014 * GROUPS.index(group) + 0.001 * (instance - 1) + shift,
                    longitude_deg=longitude, altitude_m=900 + 100 * instance)


@dataclass(frozen=True)
class SurveyResult:
    summary: dict
    trajectory: list[dict]
    ir_versions: dict[str, dict] = field(repr=False)
    source_versions: dict[str, str] = field(repr=False)


@dataclass
class _SurveyTools:
    required: dict[tuple[str, str], str]
    faults: bool
    catalog: dict = field(init=False)
    missing: list[str] | None = None
    ir: ScenarioIR | None = None
    ir_audit: dict | None = None
    source: str | None = None
    source_audit: dict | None = None
    ir_versions: dict = field(default_factory=dict)
    source_versions: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.catalog = CATALOG.copy()
        if self.faults:
            del self.catalog[self.required['CHARLIE', 'Phase_2']]

    def allowed(self) -> list[str]:
        if self.missing is None:
            return ['inspect_coa']
        if self.missing:
            return ['resolve_station']
        if self.ir is None:
            return ['build_ir']
        if self.ir_audit is None:
            return ['validate_ir']
        if self.ir_audit['issues']:
            return ['repair_ir']
        if self.source is None:
            return ['compile']
        if self.source_audit is None:
            return ['validate_source']
        if self.source_audit['issues'] == ['missing_replay_declaration']:
            return ['enable_replay']
        return []

    def state(self) -> dict:
        return {'available_tools': self.allowed(), 'missing_stations': self.missing,
                'ir_present': self.ir is not None, 'source_present': self.source is not None,
                'ir_audit': self.ir_audit, 'source_audit': self.source_audit}

    def apply(self, action: str, args: dict) -> dict:
        if action not in self.allowed() or set(args) != ARGS.get(action, set()):
            raise ValueError('Tool or inputs are not available in the current state')
        if action == 'inspect_coa':
            return self.inspect_coa()
        if action == 'resolve_station':
            if args['station'] not in (self.missing or []):
                raise ValueError('Resolve only checkpoints reported missing by inspect_coa')
            self.catalog[args['station']] = CATALOG[args['station']]
            return self.inspect_coa()
        if action == 'build_ir':
            self.ir = self.build_ir()
            return self.snapshot_ir()
        if action == 'validate_ir':
            return self.validate_ir()
        if action == 'repair_ir':
            key = (args['platform'], args['phase'])
            issue = next((i for i in self.ir_audit['issues'] if (i['platform'], i['phase']) == key), None)
            if issue is None:
                raise ValueError('Repair must refer to a current IR issue')
            platform = next(p for p in self.ir.platforms if p.platform_id == issue['platform'])
            position = GeoPoint.model_validate(issue['expected_point'])
            platform.route.insert(PHASES.index(issue['phase']), RoutePointIR(position=position, speed_mps=55))
            self.ir_audit = None
            return self.snapshot_ir()
        if action in ('compile', 'enable_replay'):
            return self.compile_source(omit_replay=action == 'compile' and self.faults)
        if action == 'validate_source':
            return self.validate_source()
        raise AssertionError('Unreachable tool dispatch')

    def inspect_coa(self) -> dict:
        self.missing = sorted(set(self.required.values()) - self.catalog.keys())
        return {'missing_stations': self.missing[:], 'requirements': [
            {'group': group, 'phase': phase, 'station': self.required[group, phase]}
            for group in GROUPS for phase in PHASES]}

    def build_ir(self) -> ScenarioIR:
        intents, instances, assignments = [], [], []
        for group in GROUPS:
            for instance in (1, 2):
                platform = f'{group.lower()}_{instance:02d}'
                origin = _point(group, instance)
                route = [_point(group, instance, self.catalog[self.required[group, phase]]) for phase in PHASES]
                intents.append(dict(platform_id=platform, side='neutral', domain='air', type_hint='SYNTHETIC_SURVEY',
                                    initial_position=origin, route=route))
                realized = [dict(position=position, speed_mps=55) for position in route]
                if self.faults and platform == TARGET:
                    del realized[1]
                instances.append(dict(platform_id=platform, side='neutral', platform_type='SYNTHETIC_SURVEY',
                                      mover_type='WSF_AIR_MOVER', position=origin, heading_deg=90, route=realized,
                                      sensors=[dict(instance_name='survey_sample', sensor_type_id='cooperative_sample')]))
                assignments.extend(dict(platform_id=platform, task=f'{phase}: {self.required[group, phase]}')
                                   for phase in PHASES)
        return ScenarioIR.model_validate(dict(
            scenario_id=NAME,
            mission=dict(mission_id=NAME, name='Cooperative survey fixture', duration_s=145,
                         objective='Check synthetic survey handoff and static output', platforms=intents,
                         assumptions=['Synthetic station map; no engagement.',
                                      'COA phase conditions retained upstream; not runtime triggers.']),
            selected_coa=dict(coa_id=NAME + '_coa', mission_id=NAME, summary='Synthetic survey checkpoints',
                              assignments=assignments),
            sensors=[dict(sensor_type_id='cooperative_sample', maximum_range_m=2500,
                          frame_time_s=2, ignore_same_side=False)], platforms=instances))

    def snapshot_ir(self) -> dict:
        data = self.ir.model_dump(mode='json')
        sha = _sha(json.dumps(data, sort_keys=True, separators=(',', ':')))
        self.ir_versions[sha] = data
        return {'ir_sha256': sha, 'platform_count': len(data['platforms'])}

    def validate_ir(self) -> dict:
        snapshot = self.snapshot_ir()
        platforms = {p.platform_id: p for p in self.ir.platforms}
        issues = []
        for group in GROUPS:
            for instance in (1, 2):
                name = f'{group.lower()}_{instance:02d}'
                observed = [p.position for p in platforms[name].route]
                expected = [_point(group, instance, CATALOG[self.required[group, phase]]) for phase in PHASES]
                if observed == expected:
                    continue
                missing = [idx for idx, p in enumerate(expected) if p not in observed]
                if not missing or observed != [p for i, p in enumerate(expected) if i not in missing]:
                    raise ValueError(f'Unexpected extra or reordered waypoints for {name}')
                for idx in missing:
                    issues.append({'rule': 'missing_phase_waypoint', 'platform': name, 'phase': PHASES[idx],
                                   'station': self.required[group, PHASES[idx]],
                                   'expected_point': expected[idx].model_dump(mode='json')})
        self.ir_audit = {**snapshot, 'issues': issues}
        return self.ir_audit

    def compile_source(self, omit_replay: bool) -> dict:
        snapshot = self.snapshot_ir()
        if not self.ir_audit or self.ir_audit['issues'] or snapshot['ir_sha256'] != self.ir_audit['ir_sha256']:
            raise ValueError('Current IR has no passing audit')
        code = compile_scenario(self.ir)
        if omit_replay:
            code, count = REPLAY.subn('', code)
            if count != 1:
                raise ValueError('Replay fault injection could not be applied')
        self.source = code
        self.source_audit = None
        sha = _sha(code)
        self.source_versions[sha] = code
        return {**snapshot, 'source_sha256': sha, 'lines': len(code.splitlines())}

    def validate_source(self) -> dict:
        native = ScenarioValidator(self.source).validate_all()
        replay_count = len(REPLAY.findall(self.source))
        issues = []
        if native.errors:
            issues.extend(dict(rule=i.rule_id, description=i.description) for i in native.issues)
        if replay_count != 1:
            issues.append('missing_replay_declaration')
        self.source_audit = {'source_sha256': _sha(self.source), 'native_errors': native.errors,
                             'native_warnings': native.warnings, 'replay_declarations': replay_count, 'issues': issues}
        return self.source_audit


def run_survey_react(coa_bytes: bytes, llm: ChatClient, *, inject_faults: bool = False,
                     max_calls: int = 16) -> SurveyResult:
    """Run bounded tool selection; reports static success only for the last audited source."""
    if not 1 <= max_calls <= 30:
        raise ValueError('max_calls must be between 1 and 30')
    required = _source_requirements(json.loads(coa_bytes))
    tools = _SurveyTools(required, inject_faults)
    trajectory = []
    system = ('You orchestrate a non-engagement synthetic survey fixture. Select one currently available tool '
              'using the actual observations, never invent a missing station or IR issue. Progress rather than '
              'repeating read-only work. Output only JSON {"action":"tool_name","input":{}}. Names and input '
              'values must match observations exactly; inputs are empty except where the tool specifies keys. '
              'No runtime execution. You may not change the source COA or author source text.')
    termination = 'call_budget'
    for step in range(1, max_calls + 1):
        state = tools.state()
        last = trajectory[-1] if trajectory else {}
        payload = {'current_state': state, 'tool_contracts': {name: TOOLS[name] for name in tools.allowed()},
                   'latest_action': last.get('action'), 'latest_observation': last.get('observation')}
        messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': json.dumps(payload)}]
        row: dict[str, Any] = {'step': step, 'state_before': state}
        try:
            answer = llm.chat(messages, max_tokens=2048, json_object=True)
            row['finish_reason'] = getattr(llm, 'last_finish_reason', None)
        except Exception as exc:
            row['error'] = f'Model call failed: {type(exc).__name__}'
            trajectory.append(row)
            termination = 'model_error'
            break
        try:
            if row['finish_reason'] == 'length':
                raise ValueError('Model response was truncated')
            result = json.loads(answer)
            if not isinstance(result, dict) or set(result) != {'action', 'input'}:
                raise ValueError('The response must contain exactly action and input')
            action, args = result['action'], result['input']
            if (not isinstance(action, str) or not isinstance(args, dict)
                    or any(not isinstance(value, str) for value in args.values())):
                raise ValueError('Invalid tool action or input types')
            row.update(action=action, input=args)
            row['observation'] = tools.apply(action, args)
        except ValueError as exc:
            row['observation'] = {'error': str(exc)}
        trajectory.append(row)
        if tools.source_audit is not None and not tools.source_audit['issues']:
            termination = 'static_pass'
            break
        if not tools.allowed():
            termination = 'unsupported_static_issue'
            break
    final = tools.source_audit or {}
    summary = {'success': termination == 'static_pass', 'termination': termination, 'llm_calls': len(trajectory),
               'scope': 'cooperative_survey_static_only', 'injected_faults': inject_faults,
               'runtime_verified': False, 'phase_conditions_compiled': False, 'coa_sha256': _sha(coa_bytes),
               'ir_sha256': (tools.ir_audit or {}).get('ir_sha256'), 'source_sha256': final.get('source_sha256')}
    return SurveyResult(summary, trajectory, tools.ir_versions, tools.source_versions)
