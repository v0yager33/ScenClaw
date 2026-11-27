"""Classic orchestration regressions with real static validation and fixes."""
from __future__ import annotations

import json
from copy import deepcopy

import pytest

from nanobot.agent.tools.afsim_agent_loop import AgentLoop, ErrorDependencyGraph, FixAction
from nanobot.agent.tools.scenario_validator_tool import ScenarioValidator

CLEAN = """platform_type SYNTHETIC_AIR WSF_PLATFORM
end_platform_type
platform blue_01 SYNTHETIC_AIR
   side blue
   position 0.0n 30.0w altitude 1000 m
end_platform
end_time 60 sec
"""


def validate(code):
    result = ScenarioValidator(code).validate_all()
    return {
        "score": result.score,
        "summary": {"errors": result.errors, "warnings": result.warnings},
        "issues": [{"rule": i.rule_id, "severity": i.severity, "level": i.level,
                    "line": i.line_number, "description": i.description,
                    "suggestion": i.suggestion} for i in result.issues],
    }


@pytest.mark.parametrize("as_json", [False, True])
@pytest.mark.parametrize("extra", ["end_sensor\n", "end_sensor\nend_mover\n"])
def test_high_scores_and_shifted_lines_use_real_current_diagnostics(extra, as_json):
    calls = []

    def checked(code):
        calls.append(code)
        result = validate(code)
        return json.dumps(result) if as_json else result

    assert validate(CLEAN)["summary"]["errors"] == 0
    count = len(extra.splitlines())
    loop = AgentLoop(lambda *args: {"scenario_code": extra + CLEAN}, checked)
    result = loop.run({}, {}, {})
    assert result.converged and result.final_errors == 0 and result.final_score == 100
    assert result.final_code == CLEAN
    assert result.total_fixes_applied == count
    assert len(calls) == count + 1
    assert all(s.score <= t.score for s, t in zip(result.history, result.history[1:]))


@pytest.mark.parametrize("rounds, converged, errors", [(1, False, 1), (2, True, 0)])
def test_fix_budget_is_preserved_per_round(rounds, converged, errors):
    loop = AgentLoop(lambda *args: "end_sensor\nend_mover\n" + CLEAN, validate,
                     max_rounds=rounds, top_k_fixes=1)
    result = loop.run({}, {}, {})
    assert result.converged is converged and result.final_errors == errors
    assert result.total_fixes_applied == rounds
    assert result.rounds == rounds


@pytest.mark.parametrize("code, score, errors", [("", 100, 0), ("valid", 80, 0), ("invalid", 90, 1)])
def test_convergence_requires_nonempty_threshold_and_zero_errors(code, score, errors):
    loop = AgentLoop(lambda *args: code, lambda value: {
        "score": score, "summary": {"errors": errors}, "issues": [],
    })
    assert not loop.run({}, {}, {}).converged


def test_history_is_per_run_and_returned_snapshots_are_detached():
    loop = AgentLoop(lambda *args: CLEAN, validate)
    first = loop.run({}, {}, {})
    saved = deepcopy(first.history)
    second = loop.run({}, {}, {})
    assert first.history == saved
    assert second.rounds == 0 and len(second.history) == len(loop.history) == 1
    second.history[0].actions_taken.append("external mutation")
    assert loop.history == saved and first.history == saved


def test_score_decrease_rolls_back_and_stops_after_two_rounds():
    issue = {"rule": "SYN_001", "severity": "error", "line": 1}
    loop = AgentLoop(lambda *args: "original", lambda code: {
        "score": 80 if code == "original" else 70,
        "summary": {"errors": 1}, "issues": [issue],
    }, max_rounds=10)
    loop.fix_library.apply_fix = lambda code, diagnosis: (
        "worse", FixAction("SYN_001", "replace", description="test regression"),
    )
    result = loop.run({}, {}, {})
    assert result.final_code == "original" and result.final_score == 80
    assert not result.converged and result.total_fixes_applied == 0 and result.rounds == 2


def test_reverse_pagerank_prioritizes_cause_not_effect():
    graph = ErrorDependencyGraph()
    graph.build([
        {"rule": "SYN_002", "severity": "error", "level": "syntax", "line": 1},
        {"rule": "SEM_002", "severity": "error", "level": "semantic", "line": 100},
    ])
    assert graph.edges == [(0, 1, pytest.approx(0.8))]
    ranks = graph.pagerank()
    assert sum(ranks) == pytest.approx(1)
    assert ranks[0] > ranks[1] > 0
    assert graph.find_root_causes()[0][0] == 0


def test_pagerank_preserves_dangling_and_isolated_mass():
    graph = ErrorDependencyGraph()
    graph.nodes = [{"severity": "error"}] * 3
    graph._adj = {0: [(1, 0.8)], 1: [], 2: []}
    ranks = graph.pagerank()
    assert sum(ranks) == pytest.approx(1)
    assert ranks[0] > ranks[1] == pytest.approx(ranks[2])
    graph._adj = {0: [], 1: [], 2: []}
    assert graph.pagerank() == pytest.approx([1 / 3] * 3)
