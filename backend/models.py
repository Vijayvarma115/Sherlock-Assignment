"""
Core data models for the Sherlock Candidate Identification Engine.

Design note: identity is anchored on `participant_id` (the stable session
identifier a meeting SDK gives every participant), NOT on `display_name`.
Display names are treated as noisy, mutable evidence — because candidates
rename themselves, join as "MacBook Pro", or get typo'd by interviewers.
`face_cluster_id` is a second stable anchor (from a face-embedding service)
so identity survives even a display-name change mid-call.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
import time


class EventType(str, Enum):
    JOIN = "join"
    LEAVE = "leave"
    NAME_CHANGE = "name_change"
    CAMERA_ON = "camera_on"
    CAMERA_OFF = "camera_off"
    SCREEN_SHARE_START = "screen_share_start"
    SCREEN_SHARE_END = "screen_share_end"
    SPEECH_SEGMENT = "speech_segment"
    TICK = "tick"  # periodic heartbeat, drives time-based signals


@dataclass
class MeetingEvent:
    t: float                      # seconds since meeting start (simulated clock)
    type: EventType
    participant_id: Optional[str] = None
    display_name: Optional[str] = None
    email: Optional[str] = None
    face_cluster_id: Optional[str] = None
    text: Optional[str] = None            # for SPEECH_SEGMENT
    duration: Optional[float] = None      # for SPEECH_SEGMENT


@dataclass
class CalendarMetadata:
    """External metadata Sherlock receives from the ATS / calendar invite.
    Treated as a *prior*, not ground truth — interviewers do fat-finger this."""
    candidate_name: str
    candidate_email: Optional[str] = None
    interviewer_names: list = field(default_factory=list)
    interviewer_emails: list = field(default_factory=list)
    company_email_domain: Optional[str] = None  # e.g. "acme.com" -> interviewers


@dataclass
class ParticipantState:
    participant_id: str
    display_name: str
    email: Optional[str] = None
    face_cluster_id: Optional[str] = None
    join_time: float = 0.0
    leave_time: Optional[float] = None
    camera_on: bool = False
    is_screen_sharing: bool = False
    total_speech_seconds: float = 0.0
    speech_turns: int = 0
    answering_turns: int = 0   # turns classified as "answering" style
    asking_turns: int = 0      # turns classified as "asking" style
    name_history: list = field(default_factory=list)  # [(t, name), ...]

    def display_summary(self):
        return {
            "participant_id": self.participant_id,
            "display_name": self.display_name,
            "email": self.email,
            "camera_on": self.camera_on,
            "total_speech_seconds": round(self.total_speech_seconds, 1),
            "speech_turns": self.speech_turns,
            "answering_turns": self.answering_turns,
            "asking_turns": self.asking_turns,
            "name_history": self.name_history,
        }


@dataclass
class SignalEvent:
    """One atomic piece of evidence emitted by a signal extractor."""
    t: float
    participant_id: str
    signal_name: str
    raw_score: float      # 0..1, 0.5 = neutral/no-opinion
    log_lr: float          # signed log-likelihood-ratio contribution actually applied
    reason: str            # human-readable justification (for explainability)


class DecisionState(str, Enum):
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    AMBIGUOUS = "AMBIGUOUS"
    LIKELY = "LIKELY"
    CONFIRMED = "CONFIRMED"
    NO_CANDIDATE_DETECTED = "NO_CANDIDATE_DETECTED"


def now_ts():
    return time.time()
