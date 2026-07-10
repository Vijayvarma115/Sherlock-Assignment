# Architecture

## 1. The design decision everything else follows from

Sherlock's own failure list — wrong names, nicknames, device names, renames,
multiple interviewers, silent observers — is really **one** problem stated
six ways: *no single signal is trustworthy on its own.* That rules out a
rule cascade (`if name matches -> candidate; elif email matches -> ...`),
because a cascade's accuracy is capped by its first reliable rule, and every
rule on this list has a named failure mode.

It also rules out "ask an LLM which participant is the candidate and trust
the answer" as the *primary* mechanism — an LLM given a transcript is making
exactly the same kind of single-pass judgment call a rule cascade makes,
just with better language understanding and no visibility into its own
calibration. It hallucinates confidently, same as a bad rule does.

The design used here is **Bayesian log-odds fusion**: every independent
signal casts a vote, expressed as a log-likelihood-ratio, and votes sum.

```
log_odds(participant is candidate | all evidence)
    ≈ log_odds(prior) + Σ log_LR(each independent signal)
```

This one equation is doing four jobs at once:

1. **Graceful degradation.** A missing or wrong signal contributes ~0
   (neutral), not a crash or a hard veto. A device name like "MacBook Pro"
   contributes *nothing* rather than being misread as "doesn't match, so
   probably not the candidate."
2. **Free explainability.** Because contributions are additive, the signals
   with the largest `|log_LR|` for the winning participant literally *are*
   the explanation. No separate "explain your answer" pass is needed (though
   one exists as a UX nicety — `llm_client.generate_explanation` — it's not
   load-bearing).
3. **A real confidence score**, in two flavors that answer different
   questions:
   - **Relative** (softmax across all participants): "who's most likely, of
     the people in this meeting?"
   - **Absolute** (sigmoid of one participant's own log-odds): "how sure are
     we about this specific person, independent of who else is here?"

   Both matter. A meeting with one strong candidate and one clearly-ruled-out
   interviewer has high relative *and* high absolute confidence → `CONFIRMED`.
   A meeting with two people who look equally candidate-like has high
   relative confidence for neither → `AMBIGUOUS`. Relative confidence alone
   can't distinguish "I'm sure" from "I have no idea, but this one's
   marginally less unlikely than the other" — that distinction is the whole
   ballgame for graceful uncertainty handling.
4. **A clean continuous-learning hook.** Each signal has one scalar weight.
   Recalibrating weights from a confirmed outcome is a small perceptron/
   logistic-regression update over historical log-LR contributions — see
   §5 and `feedback_store.py`. No black-box model to retrain, no feature
   engineering rework when a new signal is added — just append a weight.

---

## 2. System diagram

A standalone, portable version of this diagram (doesn't depend on a
markdown renderer supporting Mermaid) is at
[`docs/architecture_diagram.svg`](docs/architecture_diagram.svg) — open it
directly in a browser or image viewer.

```mermaid
flowchart TB
    subgraph Ingestion["Ingestion Layer"]
        MB["Meeting Bot Adapter\n(Meet / Teams / Zoom\ne.g. recall.ai)"]
        SIM["Scenario Simulator\n(this prototype's stand-in)"]
    end

    MB -. "same MeetingEvent shape" .-> EVQ
    SIM --> EVQ["Event Stream\n(join, leave, name_change,\ncamera, speech_segment, tick)"]

    EVQ --> ORCH["Orchestrator\n(event loop, participant state)"]

    ORCH --> S1["Metadata Signals\nname / email / interviewer-list"]
    ORCH --> S2["Behavioral Signals\nanswering ratio, silence,\nstructural exclusion, face continuity"]
    ORCH --> S3["Transcript Role Classifier\n(rule-based, per utterance)"]
    ORCH -. "every ~120s" .-> S4["LLM Judge Agent\n(optional, multi-signal synthesis)"]

    S1 & S2 & S3 & S4 --> FE["Fusion Engine\nlog-odds accumulation per participant"]

    FE --> SNAP["Snapshot\nrelative + absolute confidence,\ndecision state, explanation"]

    SNAP --> WS["WebSocket"] --> UI["Live Dashboard"]
    SNAP --> CLI["CLI live table"]

    SNAP -. "post-interview,\nground truth confirmed" .-> FB["Feedback Store\nperceptron weight update"]
    FB --> W["weights.json"]
    W -. "loaded at\nnext session start" .-> FE
```

## 3. Signal catalogue

| Signal | Fires on | What it captures | Failure mode it targets |
|---|---|---|---|
| `email_exact_match` | join | exact match to calendar candidate email | — |
| `name_fuzzy_match` | join, rename | fuzzy + nickname + soundex match to calendar name | nicknames, typos, device names (returns neutral) |
| `interviewer_list_exclusion` | join, rename | fuzzy match against calendar interviewer list → hard exclude | multiple interviewers |
| `email_domain_heuristic` | join | participant email domain vs. company domain | distinguishes internal staff from external candidate |
| `activity_answering_ratio` | periodic tick | share of long, self-narrative speech turns vs. group, **shrunk toward neutral when sample size is small** | works even when every name/metadata signal is wrong |
| `transcript_role_classifier` | every utterance | question-style vs. answer-style phrasing (rule-based, real-time-safe) | same as above, per-utterance granularity |
| `silent_observer_damping` | periodic tick | near-zero speech + camera off → down-weighted (not zeroed) | silent observers, without false-negativing quiet candidates |
| `sole_non_interviewer_bonus` | periodic tick | if exactly one non-excluded participant remains, that's structural evidence on its own | wrong name *and* device name at once |
| `face_continuity_bonus` | rename | display name changed but face/session identity stable | mid-call renames |
| `llm_judge_meta_signal` | periodic tick, ≥120s apart | LLM (or heuristic fallback) synthesis across all signals + transcript snippet, converted to a bounded 0..1 score | treated as **one more weak signal**, never a trump card — see §4 |

Two signal categories are fused differently (see `fusion_engine.STATE_SIGNALS`):
**one-shot** signals (email/name match, per-utterance transcript role) accumulate —
each new utterance is genuinely new evidence. **State** signals (answering ratio,
silence, LLM judge) represent a *current cumulative assessment* recomputed every
tick, and therefore **overwrite** their previous contribution rather than stack —
otherwise re-observing the same underlying fact every tick would make confidence
diverge toward 100% over a long meeting even when the true situation is
genuinely ambiguous. (This was a real bug caught during testing — see
EVALUATION.md §3.)

## 4. Why the LLM is scoped the way it is

Two temptations exist and both are wrong for a real-time fraud-detection
context:

- **LLM-per-utterance.** A 45-minute interview can produce hundreds of
  utterances. Calling an LLM for each blows both latency and cost budgets,
  and buys little — interview transcripts are formulaic enough that a
  rule-based question/answer classifier is already strong (see EVALUATION.md
  for measured accuracy). So per-utterance classification is intentionally
  rule-based.
- **LLM-as-final-arbiter.** If the judge agent could override the fused
  score, one confidently-wrong LLM call would silently discard every other
  signal. Instead its output is converted to a 0..1 score and fused through
  the *same* log-odds machinery as every rule-based signal — it gets a
  vote, not a veto. It's also the one signal explicitly capped to fire at
  most every 120 seconds, because its value is in periodic multi-signal
  *synthesis* ("given everything so far, does this still add up?"), not
  per-event reaction.

## 5. Continuous learning — how it actually works

After a session, some ground truth eventually becomes available (a
recruiter confirms the candidate in the ATS, or a hiring outcome is logged).
`feedback_store.apply_feedback` replays that session's full signal history:
for every signal event, it checks whether the signal's direction (toward
"candidate" or "not candidate") agreed with the confirmed outcome, and
nudges that signal's weight up or down proportionally
(`Δw = learning_rate × agreement × |raw_score - 0.5| × 2`), clipped to a
sane range. Updated weights are persisted to `weights.json` and loaded at
the start of the next session.

This is deliberately a small perceptron-style update, not full regularized
logistic regression — the goal for a prototype is to prove the *mechanism*
is sound and wired end-to-end (it is; `python -m backend.main --scenario
standard` prints the weight deltas after every run). In production, this
would be swapped for a proper offline/online logistic regression trained
across thousands of historical sessions, likely with per-company or
per-role weight variants (a startup interview panel behaves differently
from a big-co loop with a dedicated recruiter observer). That's a data
scale problem, not a design problem — the fusion architecture doesn't
change, only what fits the weight vector.

## 6. Ingestion layer — the part built as a plug-in boundary on purpose

`simulator.py` and a real meeting-bot adapter both produce
`models.MeetingEvent` objects. The orchestrator, signals, and fusion engine
never know or care which one is upstream. A production adapter would:

1. Connect to the meeting (recall.ai-style bot join, or native Meet/Teams/
   Zoom webhook subscription).
2. Subscribe to participant join/leave/rename/camera/screen-share events.
3. Run a streaming ASR + speaker diarization pipeline (or consume the
   platform's own speaker-attributed transcript, where available) to
   produce `SPEECH_SEGMENT` events.
4. Feed webcam frames to a face-embedding model to produce stable
   `face_cluster_id`s, replacing the stub in this prototype.
5. Pull `CalendarMetadata` from the ATS/calendar integration at meeting
   start.

None of that infrastructure is reasoning — it's plumbing this prototype
can't assume the grader has credentials for, which is why the deliverable
here focuses entirely on the reasoning layer behind that plug-in boundary.

## 7. Scalability

- **Per-meeting state is small and isolated** (a handful of participants,
  a bounded signal history) → one `Orchestrator` + `FusionEngine` per active
  meeting, held in memory for that meeting's process/pod. This is naturally
  horizontally scalable: route each meeting's events to whichever worker
  owns that meeting (consistent hashing on meeting ID), no cross-meeting
  coordination needed.
- **The LLM judge agent is the one component with real per-call cost/latency**,
  and it's already rate-limited to one call per participant-set per ~120s —
  this bounds cost regardless of meeting length or participant count.
- **The feedback/learning loop is fully decoupled from the real-time path** —
  it runs post-session, batched, and only touches a small weight vector, so
  it never sits in the critical path of a live confidence update.
- For very large deployments, `weights.json` becomes a small config service
  (or per-segment weight sets, e.g. by company/region) pulled at session
  start rather than a local file — a one-line change to `load_weights()`.

## 8. Known limitations (see EVALUATION.md for the full list)

- Face-embedding continuity is stubbed, not modeled end-to-end.
- Co-interview panels (two simultaneous real candidates) aren't handled —
  the fusion math would need a "top-N" decision mode instead of top-1.
- The rule-based transcript role classifier is English-centric; a
  multilingual interview would lean more heavily on the LLM judge signal.
- `feedback_store`'s perceptron update is a proof-of-mechanism, not a
  production-grade calibration model.
