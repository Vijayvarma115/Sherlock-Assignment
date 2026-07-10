"""
Continuous learning loop.

"Learns as more interview data becomes available" is easy to hand-wave.
Here it's implemented concretely: after each interview, some ground truth
eventually becomes available (interviewer confirms the candidate in the
ATS, or a hiring outcome is logged). We replay that session's signal
history and run a small perceptron-style update on the per-signal weight
vector — signals that pointed strongly at the TRUE candidate get
reinforced; signals that pointed strongly at a wrong participant get
discounted. This is deliberately simple (perceptron, not full logistic
regression with regularization) because a prototype's job is to prove the
mechanism is sound and wired end-to-end; a production system would swap
this for a proper online logistic regression / calibration service
trained across thousands of historical sessions (see ARCHITECTURE.md).
"""

import json
import os
from .fusion_engine import load_weights, WEIGHTS_PATH

LEARNING_RATE = 0.05
MIN_WEIGHT = 0.1
MAX_WEIGHT = 8.0


def apply_feedback(engine, true_candidate_id: str):
    """engine: a FusionEngine instance after a session has run to completion.
    true_candidate_id: participant_id confirmed (by a human) as correct,
    or None if the session correctly resolved as ambiguous/no-candidate and
    we simply want to reinforce that caution rather than push toward a guess."""
    weights = load_weights()
    updates = {}

    for pid, events in engine.history.items():
        is_true = (pid == true_candidate_id)
        for evt in events:
            # magnitude of how strongly this signal event pushed toward "candidate"
            direction = 1.0 if evt.raw_score > 0.5 else (-1.0 if evt.raw_score < 0.5 else 0.0)
            if direction == 0.0:
                continue
            correct_direction = 1.0 if is_true else -1.0
            agreement = direction * correct_direction  # +1 if this signal pointed the right way, else -1

            delta = LEARNING_RATE * agreement * abs(evt.raw_score - 0.5) * 2
            updates.setdefault(evt.signal_name, []).append(delta)

    applied = {}
    for signal_name, deltas in updates.items():
        avg_delta = sum(deltas) / len(deltas)
        old_w = weights.get(signal_name, 1.0)
        new_w = max(MIN_WEIGHT, min(MAX_WEIGHT, old_w + avg_delta))
        weights[signal_name] = round(new_w, 4)
        applied[signal_name] = {"old": round(old_w, 4), "new": round(new_w, 4), "delta": round(avg_delta, 4)}

    with open(WEIGHTS_PATH, "w") as f:
        json.dump(weights, f, indent=2)

    return applied


def reset_weights():
    if os.path.exists(WEIGHTS_PATH):
        os.remove(WEIGHTS_PATH)
