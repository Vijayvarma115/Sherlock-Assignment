"""
Formal test suite. Run with: pytest tests/ -v

Covers every edge case named explicitly in the challenge brief, plus the
graceful-uncertainty requirement (ambiguous case must NOT force a guess).
Each test uses a fresh FusionEngine (no cross-test weight leakage) by
passing explicit default weights rather than relying on the on-disk
weights.json, which the continuous-learning loop mutates.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from backend.simulator import get_scenario
from backend.orchestrator import Orchestrator
from backend.fusion_engine import DEFAULT_WEIGHTS


def _run(scenario_name):
    meta, events, ground_truth = get_scenario(scenario_name)
    orch = Orchestrator(meta)
    orch.engine.weights = dict(DEFAULT_WEIGHTS)  # isolate from learned weights on disk
    for ev in events:
        orch.process_event(ev)
    final = orch.snapshot()
    top = final["ranking"][0]["participant_id"] if final["ranking"] else None
    return final, top, ground_truth


@pytest.mark.parametrize("scenario_name,expected", [
    ("standard", "p3"),
    ("device_name_join", "p2"),
    ("nickname", "p2"),
    ("wrong_name_in_calendar", "p2"),
    ("multiple_interviewers", "p4"),
    ("display_name_change_midcall", "p2"),
    ("silent_observers", "p4"),
])
def test_identifies_correct_candidate(scenario_name, expected):
    final, top, ground_truth = _run(scenario_name)
    assert top == expected == ground_truth, (
        f"scenario={scenario_name} expected={expected} got={top} decision={final['decision']}"
    )
    assert final["decision"] in ("CONFIRMED", "LIKELY"), (
        f"scenario={scenario_name} resolved to {final['decision']}, expected a confident decision"
    )


def test_ambiguous_case_does_not_force_a_guess():
    final, top, ground_truth = _run("ambiguous_two_speakers")
    assert ground_truth is None
    assert final["decision"] == "AMBIGUOUS", (
        f"expected AMBIGUOUS when evidence is genuinely symmetric, got {final['decision']}"
    )
    # both participants should be within a tight confidence margin of each other
    top_conf = final["ranking"][0]["relative_confidence"]
    second_conf = final["ranking"][1]["relative_confidence"]
    assert abs(top_conf - second_conf) < 0.2


def test_silent_observers_are_not_misidentified():
    final, top, ground_truth = _run("silent_observers")
    ids_in_top = [r["participant_id"] for r in final["ranking"][:1]]
    assert "p2" not in ids_in_top  # HR Observer
    assert "p3" not in ids_in_top  # silent Guest
    assert top == "p4"


def test_interviewers_are_excluded_not_just_ranked_low():
    final, top, ground_truth = _run("multiple_interviewers")
    excluded = set(final["excluded"])
    assert {"p1", "p2", "p3"}.issubset(excluded)


def test_every_decision_has_an_explanation_trace():
    for scenario_name in ["standard", "device_name_join", "nickname"]:
        final, top, _ = _run(scenario_name)
        top_result = final["ranking"][0]
        assert len(top_result["top_signals"]) > 0
        for sig in top_result["top_signals"]:
            assert sig["reason"], "every contributing signal must carry a human-readable reason"


def test_insufficient_evidence_before_any_signals_observed():
    meta, events, _ = get_scenario("standard")
    orch = Orchestrator(meta)
    orch.engine.weights = dict(DEFAULT_WEIGHTS)
    # process only the very first join event
    orch.process_event(events[0])
    snap = orch.snapshot()
    assert snap["decision"] in ("INSUFFICIENT_EVIDENCE", "AMBIGUOUS", "LIKELY", "NO_CANDIDATE_DETECTED")
    # specifically should NOT be falsely CONFIRMED off a single signal
    assert snap["decision"] != "CONFIRMED"


def test_generic_device_name_is_neutral_not_negative():
    from backend.name_utils import name_match_score
    r = name_match_score("MacBook Pro", "Priya Nair")
    assert r["score"] == 0.5, "a generic device name must be neutral evidence, not treated as a mismatch"


def test_nickname_resolution():
    from backend.name_utils import name_match_score
    r = name_match_score("Rob C", "Robert Chen")
    assert r["score"] > 0.6, f"nickname should fuzzy/nickname-match reasonably well, got {r}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
