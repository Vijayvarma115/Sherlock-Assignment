"""
Orchestrator — the "agent" that consumes the live meeting event stream,
maintains participant state, dispatches to signal extractors, and drives
the FusionEngine. This is intentionally a plain event loop rather than a
heavyweight agent framework: at meeting-event volumes (dozens of events/
minute) a deterministic loop with an LLM called out to periodically is
more debuggable, cheaper, and more real-time-safe than routing every
event through an agentic planner. The "agentic" part is real but scoped
to where it earns its cost: periodic multi-signal synthesis
(judge_agent_review) and final natural-language explanation.
"""

from .models import EventType, ParticipantState, DecisionState
from .fusion_engine import FusionEngine
from .signals.metadata_signals import (
    email_signal, email_domain_signal, name_match_signal, interviewer_exclusion_signal,
)
from .signals.behavior_signals import (
    activity_answering_signal, silent_observer_signal, sole_non_interviewer_signal,
    face_continuity_signal,
)
from .llm_client import classify_utterance_role, judge_agent_review, generate_explanation

JUDGE_REVIEW_INTERVAL_S = 120  # how often the LLM synthesis pass runs (simulated seconds)


class Orchestrator:
    def __init__(self, calendar_meta, on_update=None):
        self.calendar_meta = calendar_meta
        self.participants = {}          # participant_id -> ParticipantState
        self.engine = FusionEngine()
        self.on_update = on_update       # optional callback(t, snapshot) for streaming (e.g. WebSocket)
        self._last_judge_review_t = -JUDGE_REVIEW_INTERVAL_S
        self._recent_transcript = []
        self._t = 0.0

    # ---------------------------------------------------------------- utils
    def _get_or_create(self, participant_id, display_name, t, email=None, face_cluster_id=None):
        if participant_id not in self.participants:
            self.participants[participant_id] = ParticipantState(
                participant_id=participant_id, display_name=display_name, email=email,
                face_cluster_id=face_cluster_id, join_time=t,
            )
            self.participants[participant_id].name_history.append((t, display_name))
        return self.participants[participant_id]

    def _emit(self, t, participant_id, signal_dict):
        if signal_dict is None:
            return
        self.engine.apply(t, participant_id, signal_dict["signal"], signal_dict["score"], signal_dict["reason"])

    def _run_join_time_signals(self, t, pstate):
        self._emit(t, pstate.participant_id, name_match_signal(pstate.display_name, self.calendar_meta))
        excl = interviewer_exclusion_signal(pstate.display_name, self.calendar_meta)
        if excl:
            self.engine.exclude(pstate.participant_id, excl["reason"], t)
        self._emit(t, pstate.participant_id, email_signal(pstate.email, self.calendar_meta))
        self._emit(t, pstate.participant_id, email_domain_signal(pstate.email, self.calendar_meta))

    def _run_structural_signal(self, t):
        active_ids = list(self.participants.keys())
        for pid, pstate in self.participants.items():
            sig = sole_non_interviewer_signal(pstate, self.engine.excluded, active_ids)
            self._emit(t, pid, sig)

    def _run_periodic_signals(self, t):
        all_p = list(self.participants.values())
        for pstate in all_p:
            elapsed = max(t - pstate.join_time, 1.0)
            self._emit(t, pstate.participant_id, activity_answering_signal(pstate, all_p))
            self._emit(t, pstate.participant_id, silent_observer_signal(pstate, elapsed))
            self._emit(t, pstate.participant_id, face_continuity_signal(pstate))
        self._run_structural_signal(t)

        if t - self._last_judge_review_t >= JUDGE_REVIEW_INTERVAL_S and any(p.speech_turns for p in all_p):
            self._last_judge_review_t = t
            summary = [p.display_summary() for p in all_p]
            snippet = "\n".join(self._recent_transcript[-15:])
            review = judge_agent_review(summary, snippet, self.calendar_meta.__dict__)
            for pid, score in review["scores"].items():
                if pid in self.participants:
                    self._emit(t, pid, {"signal": "llm_judge_meta_signal", "score": score,
                                         "reason": f"LLM synthesis ({review['source']}): {review['rationale'][:160]}"})

    # ------------------------------------------------------------ main loop
    def process_event(self, ev):
        self._t = ev.t
        if ev.type == EventType.JOIN:
            pstate = self._get_or_create(ev.participant_id, ev.display_name, ev.t, ev.email, ev.face_cluster_id)
            self._run_join_time_signals(ev.t, pstate)

        elif ev.type == EventType.NAME_CHANGE:
            pstate = self.participants.get(ev.participant_id)
            if pstate:
                pstate.display_name = ev.display_name
                pstate.name_history.append((ev.t, ev.display_name))
                self._run_join_time_signals(ev.t, pstate)  # re-evaluate name-based signals

        elif ev.type == EventType.LEAVE:
            pstate = self.participants.get(ev.participant_id)
            if pstate:
                pstate.leave_time = ev.t

        elif ev.type == EventType.CAMERA_ON:
            if ev.participant_id in self.participants:
                self.participants[ev.participant_id].camera_on = True
        elif ev.type == EventType.CAMERA_OFF:
            if ev.participant_id in self.participants:
                self.participants[ev.participant_id].camera_on = False
        elif ev.type == EventType.SCREEN_SHARE_START:
            if ev.participant_id in self.participants:
                self.participants[ev.participant_id].is_screen_sharing = True
        elif ev.type == EventType.SCREEN_SHARE_END:
            if ev.participant_id in self.participants:
                self.participants[ev.participant_id].is_screen_sharing = False

        elif ev.type == EventType.SPEECH_SEGMENT:
            pstate = self.participants.get(ev.participant_id)
            if pstate:
                pstate.total_speech_seconds += ev.duration or 0.0
                pstate.speech_turns += 1
                role = classify_utterance_role(ev.text or "")
                if role["role"] == "answering":
                    pstate.answering_turns += 1
                elif role["role"] == "asking":
                    pstate.asking_turns += 1
                if ev.text:
                    self._recent_transcript.append(f"[{ev.participant_id}] {ev.text}")
                self._emit(ev.t, ev.participant_id, {
                    "signal": "transcript_role_classifier",
                    "score": role["score_is_answering"],
                    "reason": role["reason"],
                })

        elif ev.type == EventType.TICK:
            self._run_periodic_signals(ev.t)

        if self.on_update:
            self.on_update(ev.t, self.snapshot())

    def snapshot(self):
        snap = self.engine.snapshot()
        snap["t"] = self._t
        if snap["ranking"]:
            top = snap["ranking"][0]
            top_pstate = self.participants.get(top["participant_id"])
            snap["explanation"] = generate_explanation(top, self.calendar_meta.__dict__)
            snap["top_participant_name"] = top_pstate.display_name if top_pstate else "?"
        else:
            snap["explanation"] = "No sufficient evidence yet to identify the candidate."
            snap["top_participant_name"] = None
        snap["participants"] = {pid: p.display_summary() for pid, p in self.participants.items()}
        return snap
