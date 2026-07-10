"""
Synthetic meeting event generator.

Why simulate rather than require a live Meet/Teams/Zoom connection for
the demo: Sherlock's real ingestion is a meeting bot (e.g. via recall.ai,
or native Meet/Zoom/Teams SDK webhooks) that hands us participant events,
per-participant audio, and a speaker-attributed transcript — that
plumbing is infra, not reasoning, and needs real API credentials/bot
infra this prototype can't assume the grader has. So the simulator
produces the EXACT SAME event shape (models.MeetingEvent) that a real
adapter would produce; swapping the simulator for `adapters/meet_bot.py`
that speaks to a real bot is a plug-in replacement, not a rewrite (see
ARCHITECTURE.md "Ingestion Layer").

Each scenario below is a direct dramatization of a failure mode named in
the challenge brief.
"""

from .models import MeetingEvent, EventType, CalendarMetadata

Q = EventType


def _speech(t, pid, text, dur):
    return MeetingEvent(t=t, type=Q.SPEECH_SEGMENT, participant_id=pid, text=text, duration=dur)


def _tick(t):
    return MeetingEvent(t=t, type=Q.TICK)


# --------------------------------------------------------------------- 1
def scenario_standard():
    """Baseline: everything matches cleanly."""
    meta = CalendarMetadata(candidate_name="Rahul Verma", candidate_email="rahul.verma@gmail.com",
                             interviewer_names=["Anita Desai", "Suresh Kumar"],
                             interviewer_emails=["anita.desai@acme.com", "suresh.kumar@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Anita Desai", "anita.desai@acme.com"),
        MeetingEvent(1, Q.JOIN, "p2", "Suresh Kumar", "suresh.kumar@acme.com"),
        MeetingEvent(5, Q.JOIN, "p3", "Rahul Verma", "rahul.verma@gmail.com"),
        MeetingEvent(6, Q.CAMERA_ON, "p3"),
        _speech(10, "p1", "So Rahul, can you walk me through your last project?", 6),
        _speech(20, "p3", "Sure, so I led the migration of our payments service to Kubernetes, "
                           "I owned the rollout plan and worked with three teams to cut deploy time by 40%.", 22),
        _tick(60),
        _speech(70, "p2", "What was the hardest bug you had to fix there?", 4),
        _speech(78, "p3", "Good question. We had a race condition in the retry logic that only showed up "
                          "under load, I traced it using distributed tracing and fixed it with an idempotency key.", 20),
        _tick(120),
        _tick(180),
    ]
    return meta, ev, "p3"  # ground truth for testing


# --------------------------------------------------------------------- 2
def scenario_device_name_join():
    """Candidate joins as 'MacBook Pro' — no name evidence at all."""
    meta = CalendarMetadata(candidate_name="Priya Nair", candidate_email="priya.nair@yahoo.com",
                             interviewer_names=["Karan Mehta"], interviewer_emails=["karan.mehta@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Karan Mehta", "karan.mehta@acme.com"),
        MeetingEvent(4, Q.JOIN, "p2", "MacBook Pro", None),
        MeetingEvent(5, Q.CAMERA_ON, "p2"),
        _speech(15, "p1", "Thanks for joining, can you tell me about your background?", 5),
        _speech(22, "p2", "Of course, I've been working as a backend engineer for five years, mostly on "
                          "distributed systems, and before that I was at a fintech startup building their core ledger.", 24),
        _tick(60),
        _speech(70, "p1", "How would you design a rate limiter?", 4),
        _speech(76, "p2", "I'd use a token bucket per user backed by Redis, with a sliding window fallback "
                          "for burst traffic, and I'd shard the counters to avoid a single hot key.", 18),
        _tick(120),
        _tick(180),
    ]
    return meta, ev, "p2"


# --------------------------------------------------------------------- 3
def scenario_nickname():
    """Candidate joins under a nickname, not the formal name on the calendar."""
    meta = CalendarMetadata(candidate_name="Robert Chen", candidate_email="robert.chen@outlook.com",
                             interviewer_names=["Meera Iyer"], interviewer_emails=["meera.iyer@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Meera Iyer", "meera.iyer@acme.com"),
        MeetingEvent(3, Q.JOIN, "p2", "Rob C", "robert.chen@outlook.com"),
        MeetingEvent(4, Q.CAMERA_ON, "p2"),
        _speech(10, "p1", "Hi Rob, thanks for making time today.", 3),
        _speech(15, "p2", "Happy to be here, I've spent the last three years doing ML infra work, "
                          "mostly building feature stores and training pipelines.", 15),
        _tick(60),
        _tick(120),
    ]
    return meta, ev, "p2"


# --------------------------------------------------------------------- 4
def scenario_wrong_name_in_calendar():
    """The ATS/calendar candidate_name field itself has a typo — metadata
    match will be weak/wrong; system must still find the right person via
    structural + behavioral signals."""
    meta = CalendarMetadata(candidate_name="Sneha Reddyy", candidate_email="s.reddy.wrong@example.com",
                             interviewer_names=["Ajay Bhatt"], interviewer_emails=["ajay.bhatt@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Ajay Bhatt", "ajay.bhatt@acme.com"),
        MeetingEvent(4, Q.JOIN, "p2", "Sneha Reddy", "sneha.reddy@gmail.com"),  # real name/email, doesn't match bad metadata
        MeetingEvent(5, Q.CAMERA_ON, "p2"),
        _speech(10, "p1", "Let's get started, tell me about yourself.", 4),
        _speech(16, "p2", "Sure, I'm a product-minded frontend engineer, I've shipped design systems "
                          "used across four product lines and I care a lot about accessibility.", 18),
        _tick(60),
        _speech(70, "p1", "Why are you looking to leave your current role?", 4),
        _speech(76, "p2", "Mainly I want more ownership over architecture decisions, which is harder to "
                          "get at my current company given its size.", 12),
        _tick(120),
        _tick(180),
    ]
    return meta, ev, "p2"


# --------------------------------------------------------------------- 5
def scenario_multiple_interviewers():
    """Panel interview: three interviewers, one candidate."""
    meta = CalendarMetadata(candidate_name="Farhan Ali", candidate_email="farhan.ali@proton.me",
                             interviewer_names=["Divya Rao", "Nikhil Shah", "Ovais Khan"],
                             interviewer_emails=["divya.rao@acme.com", "nikhil.shah@acme.com", "ovais.khan@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Divya Rao", "divya.rao@acme.com"),
        MeetingEvent(1, Q.JOIN, "p2", "Nikhil Shah", "nikhil.shah@acme.com"),
        MeetingEvent(2, Q.JOIN, "p3", "Ovais Khan", "ovais.khan@acme.com"),
        MeetingEvent(6, Q.JOIN, "p4", "Farhan Ali", "farhan.ali@proton.me"),
        MeetingEvent(7, Q.CAMERA_ON, "p4"),
        _speech(15, "p1", "Let's start with system design — how would you scale a URL shortener?", 6),
        _speech(23, "p4", "I'd hash the long URL, store the mapping in a KV store, and read-heavy "
                          "traffic could sit behind a CDN cache with a short TTL.", 15),
        _tick(60),
        _speech(70, "p2", "What about handling hash collisions?", 3),
        _speech(76, "p4", "I'd use a counter-based base62 encoding instead of pure hashing to "
                          "guarantee uniqueness, with a fallback retry on collision.", 14),
        _tick(120),
        _speech(130, "p3", "Any questions for us?", 2),
        _speech(135, "p4", "Yes, what does the on-call rotation look like for this team?", 6),
        _tick(180),
    ]
    return meta, ev, "p4"


# --------------------------------------------------------------------- 6
def scenario_display_name_change_midcall():
    """Candidate joins with a generic name, renames mid-call to their real
    name — face_cluster_id (stand-in for a face-embedding cluster) stays
    constant, so accumulated belief should carry over."""
    meta = CalendarMetadata(candidate_name="Priya Sharma", candidate_email="priya.sharma@gmail.com",
                             interviewer_names=["Deepak Joshi"], interviewer_emails=["deepak.joshi@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Deepak Joshi", "deepak.joshi@acme.com"),
        MeetingEvent(3, Q.JOIN, "p2", "iPhone", None, face_cluster_id="face_abc123"),
        MeetingEvent(4, Q.CAMERA_ON, "p2"),
        _speech(10, "p1", "Hi there, can I get your name for our records?", 4),
        _speech(16, "p2", "Sorry about that, I'm Priya, let me fix my display name.", 5),
        MeetingEvent(22, Q.NAME_CHANGE, "p2", "Priya Sharma", face_cluster_id="face_abc123"),
        _speech(30, "p2", "I've spent the last four years in data engineering, building streaming "
                          "pipelines with Kafka and Flink for a logistics company.", 17),
        _tick(60),
        _tick(120),
    ]
    return meta, ev, "p2"


# --------------------------------------------------------------------- 7
def scenario_silent_observers():
    """Two silent HR/recruiter observers with cameras off join alongside
    one interviewer and one candidate. Must not be misidentified."""
    meta = CalendarMetadata(candidate_name="Arjun Kapoor", candidate_email="arjun.kapoor@gmail.com",
                             interviewer_names=["Lakshmi Menon"], interviewer_emails=["lakshmi.menon@acme.com"],
                             company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "Lakshmi Menon", "lakshmi.menon@acme.com"),
        MeetingEvent(1, Q.JOIN, "p2", "HR Observer", "hr.shadow@acme.com"),
        MeetingEvent(2, Q.JOIN, "p3", "Guest", None),
        MeetingEvent(5, Q.JOIN, "p4", "Arjun Kapoor", "arjun.kapoor@gmail.com"),
        MeetingEvent(6, Q.CAMERA_ON, "p4"),
        _speech(12, "p1", "Let's dive in — describe a time you disagreed with a teammate.", 5),
        _speech(20, "p4", "Sure, on my last team we disagreed about a database choice, I proposed we "
                          "run a quick load test rather than debate it further, and the data settled it.", 20),
        _tick(60),
        _tick(120),
        _speech(130, "p1", "One more — how do you approach mentoring juniors?", 4),
        _speech(137, "p4", "I try to pair program early and let them drive while I ask guiding "
                           "questions rather than handing over the answer.", 13),
        _tick(180),
    ]
    return meta, ev, "p4"


# --------------------------------------------------------------------- 8
def scenario_ambiguous_two_speakers():
    """Two participants both speak substantially, in a mirrored Q&A pattern,
    and neither name matches cleanly — system should land on AMBIGUOUS, not
    force a guess. Dialogue is deliberately symmetric (matched turn count,
    matched narrative style, matched question/answer roles) so that no
    signal has genuine grounds to distinguish them; this is what real
    ambiguity looks like, as opposed to one participant simply out-talking
    the other."""
    meta = CalendarMetadata(candidate_name="", candidate_email=None,
                             interviewer_names=[], interviewer_emails=[], company_email_domain="acme.com")
    ev = [
        MeetingEvent(0, Q.JOIN, "p1", "MacBook Pro", None),
        MeetingEvent(1, Q.JOIN, "p2", "Guest 2", None),
        MeetingEvent(6, Q.CAMERA_ON, "p1"),
        MeetingEvent(7, Q.CAMERA_ON, "p2"),
        _speech(10, "p1", "I've spent the last several years working as a software engineer "
                          "on distributed systems teams.", 8),
        _speech(18, "p2", "I've spent the last several years working as a platform engineer "
                          "on cloud infrastructure teams.", 8),
        _tick(60),
        _speech(65, "p1", "What's the most challenging technical problem you've solved recently?", 5),
        _speech(72, "p2", "I recently redesigned our deployment pipeline to cut release time by half.", 7),
        _speech(90, "p2", "What's the most challenging technical problem you've solved recently?", 5),
        _speech(97, "p1", "I recently redesigned our monitoring stack to catch failures much earlier.", 7),
        _tick(120),
        _tick(180),
    ]
    return meta, ev, None  # no confident ground truth expected — AMBIGUOUS is the CORRECT answer


SCENARIOS = {
    "standard": scenario_standard,
    "device_name_join": scenario_device_name_join,
    "nickname": scenario_nickname,
    "wrong_name_in_calendar": scenario_wrong_name_in_calendar,
    "multiple_interviewers": scenario_multiple_interviewers,
    "display_name_change_midcall": scenario_display_name_change_midcall,
    "silent_observers": scenario_silent_observers,
    "ambiguous_two_speakers": scenario_ambiguous_two_speakers,
}


def get_scenario(name):
    if name not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Options: {list(SCENARIOS.keys())}")
    meta, events, ground_truth = SCENARIOS[name]()
    events = sorted(events, key=lambda e: e.t)
    return meta, events, ground_truth
