from __future__ import annotations

import hashlib
import json

import pytest

from nanobot.afsim.survey_react import run_survey_react


def _coa() -> bytes:
    groups = ('ALPHA', 'BRAVO', 'CHARLIE')
    phases = ('Phase_1', 'Phase_2', 'Phase_3')
    checkpoints = (('IN1', 'OBS1', 'OUT1'), ('IN2', 'OBS1', 'OUT2'), ('IN1', 'OBS2', 'OUT1'))
    return json.dumps({
        'units': [{'unit_id': group} for group in groups],
        'phases': [{'phase_id': phase, 'transition_trigger': 'Confirmed → advance'} for phase in phases],
        'matrix': [{'unit_id': group, 'phase_id': phase, 'actions': ['Log', f'Visit CHECKPOINT={station}']}
                   for group, row in zip(groups, checkpoints, strict=True)
                   for phase, station in zip(phases, row, strict=True)],
    }).encode()


class ScriptedModel:
    def __init__(self, steps):
        self.steps = iter(steps)

    def chat(self, messages, *, max_tokens, json_object):
        return json.dumps(next(self.steps))


def _run(*steps, faults=False):
    model = ScriptedModel({'action': step, 'input': {}} if isinstance(step, str) else step for step in steps)
    return run_survey_react(_coa(), model, max_calls=len(steps), inject_faults=faults)


def test_observations_gate_compilation_and_replay_repair():
    result = _run(
        'inspect_coa', {'action': 'resolve_station', 'input': {'station': 'OBS2'}}, 'build_ir', 'validate_ir',
        'compile',  # Must be rejected while the IR is invalid.
        {'action': 'repair_ir', 'input': {'platform': 'charlie_02', 'phase': 'Phase_2'}},
        'validate_ir', 'compile', 'validate_source', 'enable_replay', 'validate_source', faults=True,
    )
    assert result.summary['success'] and not result.summary['runtime_verified']
    assert result.summary['coa_sha256'] == hashlib.sha256(_coa()).hexdigest()
    assert result.trajectory[0]['observation']['missing_stations'] == ['OBS2']
    assert result.trajectory[3]['observation']['issues'][0]['phase'] == 'Phase_2'
    assert 'error' in result.trajectory[4]['observation']
    assert result.trajectory[8]['observation']['issues'] == ['missing_replay_declaration']
    assert not result.trajectory[-1]['observation']['issues']
    assert len(result.ir_versions) == len(result.source_versions) == 2
    assert result.trajectory[7]['observation']['ir_sha256'] == result.trajectory[9]['observation']['ir_sha256']


def test_clean_case_skips_corrections_and_matches_fault_repair():
    clean = _run('inspect_coa', 'build_ir', 'validate_ir', 'compile', 'validate_source')
    repaired = _run(
        'inspect_coa', {'action': 'resolve_station', 'input': {'station': 'OBS2'}}, 'build_ir', 'validate_ir',
        {'action': 'repair_ir', 'input': {'platform': 'charlie_02', 'phase': 'Phase_2'}}, 'validate_ir',
        'compile', 'validate_source', 'enable_replay', 'validate_source', faults=True,
    )
    assert clean.summary['success'] and repaired.summary['success']
    assert clean.summary['source_sha256'] == repaired.summary['source_sha256']
    assert clean.summary['ir_sha256'] == repaired.summary['ir_sha256']


def test_unrecognized_checkpoint_is_rejected_before_a_model_call():
    with pytest.raises(ValueError, match='Invalid survey requirement'):
        run_survey_react(_coa().replace(b'CHECKPOINT=IN1', b'CHECKPOINT=UNKNOWN8'), ScriptedModel([]))


def test_model_cannot_invent_a_repair_target():
    result = _run('inspect_coa', {'action': 'resolve_station', 'input': {'station': 'OBS1'}}, faults=True)
    assert not result.summary['success'] and result.summary['termination'] == 'call_budget'
    assert 'error' in result.trajectory[-1]['observation']
    assert not result.ir_versions and not result.source_versions
