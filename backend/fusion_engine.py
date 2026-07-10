"""
FusionEngine — the core reasoning component.

Why log-odds fusion (and not a rule cascade, and not "ask an LLM and trust it"):

  1. It's additive: log_odds(H | e1, e2, ..., en) ≈ log_odds(H) + sum(log_LR(ei))
     under a naive-independence assumption on the signals. This gives us
     explainability for free — the top contributing signals to any
     participant's score ARE the explanation, no extra machinery needed.

  2. It degrades gracefully. A single noisy or missing signal just
     contributes ~0 (neutral) instead of breaking a hard-coded if/else
     chain. Sherlock's own failure list (wrong name, nickname, device
     name, silent observers, renames) are all cases where *one* signal
     is unreliable — the fix is more independent signals, not a smarter
     single rule.

  3. It supports continuous learning cleanly: each signal has a scalar
     weight; recalibrating weights from feedback is a small perceptron/
     logistic-regression update over historical log_lr contributions
     (see feedback_store.py) — no retraining a black box.

  4. It naturally produces both an ABSOLUTE confidence (sigmoid of a
     participant's own log-odds — "how sure are we this specific person
     is the candidate") and a RELATIVE ranking (softmax across all
     participants) — we need both to detect "nobody looks like the
     candidate yet" vs "two people look equally likely."
"""

import json
import math
import os
from collections import defaultdict
from .models import SignalEvent, DecisionState

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights.json")

DEFAULT_WEIGHTS = {
    "email_exact_match": 4.5,
    "name_fuzzy_match": 2.2,
    "interviewer_list_exclusion": 5.0,
    "email_domain_heuristic": 1.8,
    "activity_answering_ratio": 1.6,
    "transcript_role_classifier": 1.3,
    "silent_observer_damping": 2.0,
    "face_continuity_bonus": 1.0,
    "llm_judge_meta_signal": 1.5,
    "sole_non_interviewer_bonus": 1.4,
}


def load_weights():
    if os.path.exists(WEIGHTS_PATH):
        with open(WEIGHTS_PATH) as f:
            saved = json.load(f)
        w = dict(DEFAULT_WEIGHTS)
        w.update(saved)
        return w
    return dict(DEFAULT_WEIGHTS)


def sigmoid(x):
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


def score_to_log_lr(score: float, weight: float) -> float:
    """Map a 0..1 raw signal score to a signed log-odds contribution.
    score=0.5 -> 0 (neutral). score=1.0 -> +weight. score=0.0 -> -weight."""
    return (score - 0.5) * 2.0 * weight


STATE_SIGNALS = {
    # Signals that represent a *current cumulative assessment*, recomputed
    # every periodic tick. These must OVERWRITE their previous contribution
    # for a participant, not stack on top of it — otherwise re-observing the
    # same underlying fact every tick would make confidence diverge toward
    # 100% over a long meeting even in a genuinely ambiguous case, which
    # breaks the independence assumption log-odds fusion relies on.
    "activity_answering_ratio", "silent_observer_damping",
    "face_continuity_bonus", "sole_non_interviewer_bonus", "llm_judge_meta_signal",
}


class FusionEngine:
    def __init__(self, weights=None):
        self.weights = weights or load_weights()
        self._accum = defaultdict(float)             # one-shot evidence, accumulates
        self._state = defaultdict(dict)               # participant_id -> {signal_name: latest log_lr}
        self.history = defaultdict(list)              # participant_id -> [SignalEvent, ...] (full audit trail)
        self.excluded = set()                          # participants ruled out (e.g. confirmed interviewers)

    def get_log_odds(self, participant_id):
        return self._accum.get(participant_id, 0.0) + sum(self._state.get(participant_id, {}).values())

    def apply(self, t, participant_id, signal_name, raw_score, reason):
        weight = self.weights.get(signal_name, 1.0)
        log_lr = score_to_log_lr(raw_score, weight)
        if signal_name in STATE_SIGNALS:
            self._state[participant_id][signal_name] = log_lr
        else:
            self._accum[participant_id] += log_lr
        evt = SignalEvent(t=t, participant_id=participant_id, signal_name=signal_name,
                           raw_score=raw_score, log_lr=log_lr, reason=reason)
        self.history[participant_id].append(evt)
        return evt

    def exclude(self, participant_id, reason, t=0.0):
        self.excluded.add(participant_id)
        self.apply(t, participant_id, "interviewer_list_exclusion", 0.0, reason)

    def _active_participants(self):
        return [p for p in self.history.keys() if p not in self.excluded]

    def snapshot(self, top_k_signals=3):
        participants = self._active_participants()
        if not participants:
            return {
                "decision": DecisionState.NO_CANDIDATE_DETECTED.value,
                "ranking": [],
            }

        log_odds = {p: self.get_log_odds(p) for p in participants}

        # relative ranking via softmax over log-odds
        max_lo = max(log_odds.values())
        exp_scores = {p: math.exp(log_odds[p] - max_lo) for p in participants}
        z = sum(exp_scores.values()) or 1.0
        relative = {p: exp_scores[p] / z for p in participants}

        ranking = []
        for p in sorted(participants, key=lambda x: -log_odds[x]):
            contribs = defaultdict(float)
            seen_state_signals = set()
            for evt in reversed(self.history[p]):
                if evt.signal_name in STATE_SIGNALS:
                    if evt.signal_name in seen_state_signals:
                        continue
                    seen_state_signals.add(evt.signal_name)
                    contribs[evt.signal_name] = evt.log_lr
                else:
                    contribs[evt.signal_name] += evt.log_lr
            top_signals = sorted(contribs.items(), key=lambda kv: -abs(kv[1]))[:top_k_signals]
            ranking.append({
                "participant_id": p,
                "absolute_confidence": round(sigmoid(log_odds[p]), 4),
                "relative_confidence": round(relative[p], 4),
                "log_odds": round(log_odds[p], 3),
                "top_signals": [
                    {"signal": name, "contribution": round(val, 3),
                     "reason": next((e.reason for e in reversed(self.history[p]) if e.signal_name == name), "")}
                    for name, val in top_signals
                ],
                "num_signals_observed": len(self.history[p]),
            })

        decision = self._decide(ranking)
        return {"decision": decision, "ranking": ranking, "excluded": list(self.excluded)}

    def _decide(self, ranking):
        if not ranking:
            return DecisionState.NO_CANDIDATE_DETECTED.value
        total_signals = sum(r["num_signals_observed"] for r in ranking)
        if total_signals < 3:
            return DecisionState.INSUFFICIENT_EVIDENCE.value

        top = ranking[0]
        second = ranking[1] if len(ranking) > 1 else None
        margin = top["relative_confidence"] - (second["relative_confidence"] if second else 0.0)

        if top["relative_confidence"] > 0.85 and margin > 0.35 and top["absolute_confidence"] > 0.75:
            return DecisionState.CONFIRMED.value
        if top["relative_confidence"] > 0.55 and margin > 0.15:
            return DecisionState.LIKELY.value
        if second and margin < 0.15:
            return DecisionState.AMBIGUOUS.value
        return DecisionState.LIKELY.value if top["absolute_confidence"] > 0.5 else DecisionState.INSUFFICIENT_EVIDENCE.value
