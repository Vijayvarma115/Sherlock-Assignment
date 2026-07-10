# Sherlock — Live Candidate Identification Engine

A working prototype that identifies which participant in a live interview is
the **candidate** — not the interviewer(s), not silent observers — and keeps
updating its confidence in real time as new evidence arrives.

Built for the Sherlock AI Fraud Detection internship challenge.

---

## The core idea, in one paragraph

Every individual identity cue in this problem — display name, calendar
metadata, who's talking — can independently be wrong, missing, or ambiguous.
So instead of a rule cascade ("if name matches, else if email matches, else
guess highest talk-time"), this system treats identification as **Bayesian
evidence fusion**: every signal (name match, email match, interviewer-list
exclusion, speaking pattern, question/answer role, silence, face continuity
across renames, an LLM synthesis pass) contributes a signed log-odds vote for
each participant. Votes accumulate over the meeting. Confidence is reported
two ways — *relative* (softmax across participants, "who's most likely
compared to the others") and *absolute* (sigmoid of a participant's own
score, "how sure are we about this specific person") — because a system that
only knows "highest relative score" can't tell the difference between one
strong candidate and two people who are both weak guesses. When evidence is
genuinely symmetric, the system says **AMBIGUOUS** instead of forcing an
answer. See [ARCHITECTURE.md](ARCHITECTURE.md) for the full reasoning.

---

## Quickstart

### Option A — CLI demo (zero setup, recommended first run)

```bash
git clone <this-repo>
cd sherlock-candidate-id
python3 -m backend.main --scenario nickname
```

No dependencies required for this path — pure Python stdlib. This prints a
live, timestamped confidence table exactly like the meeting was actually
happening, including the signal-level reasoning for every update.

Run every edge case scenario and see the pass/fail summary:

```bash
python3 -m backend.main --scenario all
```

Run the formal test suite:

```bash
pip install -r requirements.txt
pytest tests/ -v
```

### Option B — Live dashboard (FastAPI + WebSocket)

```bash
pip install -r requirements.txt
python3 -m backend.main --serve
```

Then open **http://localhost:8000**, pick a scenario tab, and press **Run
Case**. The dashboard streams live confidence updates over a WebSocket,
exactly as it would during a real meeting.

### Optional — enable the LLM judge agent

```bash
export GROQ_API_KEY=gsk_...
# optional, defaults to llama-3.3-70b-versatile:
export GROQ_MODEL=llama-3.3-70b-versatile
python3 -m backend.main --scenario wrong_name_in_calendar
```

Without a key, the system runs identically but the LLM synthesis signal
falls back to a deterministic heuristic (see `backend/llm_client.py`). This
was a deliberate choice — **a working demo that needs no credentials beats
a "smarter" one that 404s on a fresh clone.**

---

## What's actually being demonstrated

| Requirement from the brief | Where it's handled |
|---|---|
| Handle wrong/incorrect names | `wrong_name_in_calendar` scenario — the *calendar* metadata itself is typo'd; system leans on behavioral + structural signals instead |
| Handle nicknames | `name_utils.py` nickname table + fuzzy + phonetic (soundex) matching |
| Handle device names ("MacBook Pro") | `name_utils.is_generic_device_name` → returns **neutral**, not negative, evidence |
| Handle display name changes mid-call | `display_name_change_midcall` — identity is anchored on `participant_id` / `face_cluster_id`, not display name |
| Multiple interviewers | `multiple_interviewers` — each is matched against the calendar invite's interviewer list and excluded |
| Silent/shadow observers | `silent_observers` — near-zero engagement is down-weighted, not zero'd out (a shy candidate shouldn't be falsely excluded) |
| Continuously updating confidence | Every event triggers a new snapshot; see the CLI's live table or the dashboard's WebSocket stream |
| Explain *why* | Every signal carries a human-readable `reason`; log-odds fusion makes "top contributing signals" a free byproduct, not a bolted-on feature |
| Confidence score | Both relative (softmax) and absolute (sigmoid) confidence, reported per participant |
| Graceful uncertainty | `ambiguous_two_speakers` — deliberately symmetric evidence resolves to `AMBIGUOUS`, not a coin-flip guess. Small-sample evidence is also shrunk toward neutral (see `EVALUATION.md`) rather than trusted at full strength. |
| Continuous learning | `feedback_store.py` — after a session, a confirmed outcome triggers a perceptron-style update to per-signal weights in `weights.json` |
| Real-time | Event-driven orchestrator + WebSocket streaming; CLI mode also supports `--speed realtime` |

---

## Project structure

```
backend/
  models.py            data classes: events, participants, signals, decision states
  name_utils.py         fuzzy/nickname/phonetic/device-name matching
  fusion_engine.py       the Bayesian log-odds core — start here to understand the system
  llm_client.py          optional Groq API layer (judge agent synthesis + natural-language explanations; transcript classification stays rule-based, see file docstring)
  signals/
    metadata_signals.py  name/email/interviewer-list signals
    behavior_signals.py  speaking pattern, silence, structural, face-continuity signals
  orchestrator.py         event loop that wires event stream -> signals -> fusion engine
  simulator.py             8 scenario generators covering every edge case in the brief
  feedback_store.py        continuous learning: recalibrates weights.json from confirmed outcomes
  server.py                 FastAPI + WebSocket server
  main.py                    CLI entrypoint (both modes)
  weights.json                editable, and rewritten by the feedback loop over time
frontend/
  index.html                  live dashboard (vanilla JS, no build step)
tests/
  test_scenarios.py            pytest suite, 14 tests across all 8 scenarios + unit tests
ARCHITECTURE.md                 system design, diagrams, and the production migration path
docs/architecture_diagram.svg     standalone architecture diagram (portable, opens in any browser)
EVALUATION.md                    testing methodology, edge cases, accuracy, limitations
docs/demo_video_script.md         storyboard for the 5-10 min walkthrough video
```

---

## Assumptions

1. **Ingestion is out of scope for this prototype, by design.** A real
   deployment receives events from a meeting bot (Meet/Teams/Zoom, e.g. via
   recall.ai or native SDK webhooks). This prototype's `simulator.py`
   produces the *exact same event shape* (`models.MeetingEvent`) that a real
   adapter would — swapping the simulator for a real adapter is a plug-in
   replacement of one module, not a rewrite. See ARCHITECTURE.md.
2. **Face recognition is stubbed, not modeled.** `face_cluster_id` stands in
   for what a real face-embedding service (e.g. a FaceNet/ArcFace-style
   model clustering webcam frames) would provide. Implementing that model is
   a separate, well-understood CV problem; the interesting design work for
   *this* challenge was how identity continuity should be *used* once
   available, which is fully implemented.
3. **Calendar/ATS metadata is a prior, not ground truth.** The
   `wrong_name_in_calendar` scenario exists specifically to prove the system
   doesn't collapse when this assumption is violated.
4. **"Interviewer" and "candidate" are mutually exclusive per meeting.**
   Co-interview panels (two candidates at once) are out of scope, though the
   architecture would extend to it (see ARCHITECTURE.md "Known limitations").
5. **One meeting = one fusion engine instance**, in-memory. Horizontal
   scaling across concurrent interviews is a stateless-service concern
   (see ARCHITECTURE.md "Scalability").

---

## Where I'd take this next

See "What I'd improve next" in [EVALUATION.md](EVALUATION.md) — short
version: real face-embedding continuity, a proper logistic-regression
calibration service trained across historical sessions instead of the
perceptron stand-in, and multilingual transcript classification.
