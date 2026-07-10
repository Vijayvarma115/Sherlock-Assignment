# Evaluation

## 1. Testing methodology

Three layers, cheapest-and-fastest first:

1. **Unit tests** on the pure-function pieces with no meeting context needed
   — name matching, nickname resolution, generic-device-name detection
   (`tests/test_scenarios.py::test_generic_device_name_is_neutral_not_negative`,
   `::test_nickname_resolution`).
2. **Scenario integration tests** — 8 full synthetic interviews, each a
   direct dramatization of one edge case named in the brief, replayed
   through the real orchestrator + fusion engine + signal stack end to end,
   asserting both the *final answer* and the *decision state*
   (`CONFIRMED`/`LIKELY` for the 7 resolvable cases, `AMBIGUOUS` for the
   one deliberately-symmetric case).
3. **Manual CLI replay** (`python -m backend.main --scenario <name>`) for
   inspecting the full turn-by-turn confidence trace and signal reasoning —
   this is also how the two real bugs below were actually found, not by
   unit tests, which is worth being honest about.

Run everything:

```bash
python -m backend.main --scenario all   # 8/8 scenarios, human-readable trace
pytest tests/ -v                          # 14/14 tests, CI-friendly
```

## 2. Edge cases covered

| # | Scenario | What it tests | Result |
|---|---|---|---|
| 1 | `standard` | Baseline — everything matches | ✅ CONFIRMED, correct participant |
| 2 | `device_name_join` | Candidate joins as "MacBook Pro" | ✅ CONFIRMED, correct participant |
| 3 | `nickname` | "Robert Chen" joins as "Rob C" | ✅ CONFIRMED, correct participant |
| 4 | `wrong_name_in_calendar` | The ATS candidate name field itself is wrong | ✅ CONFIRMED via behavioral + structural signals despite bad metadata |
| 5 | `multiple_interviewers` | 3-person panel + 1 candidate | ✅ CONFIRMED, all 3 interviewers correctly excluded |
| 6 | `display_name_change_midcall` | "iPhone" → "Priya Sharma" mid-call | ✅ CONFIRMED, belief carried across the rename |
| 7 | `silent_observers` | 2 silent camera-off observers alongside the real pair | ✅ CONFIRMED, observers correctly never ranked #1 |
| 8 | `ambiguous_two_speakers` | Deliberately symmetric evidence between two participants | ✅ AMBIGUOUS — correctly refuses to force a guess |

All 8 are also exercised via `pytest` with explicit assertions (14 tests
total, including that every winning explanation carries a non-empty reason
string for each contributing signal, and that a single early signal can't
falsely trigger `CONFIRMED`).

## 3. Two real bugs this testing process actually caught

Documenting these because they're more informative than a clean pass/fail
table — they're exactly the class of bug that matters for the "reason
under uncertainty, don't just optimize the final answer" instruction in
the brief.

**Bug 1 — runaway confidence from re-accumulating periodic signals.**
The first implementation applied every signal via one code path that always
*added* to a participant's log-odds. Signals like `activity_answering_ratio`
are recomputed every ~60s tick to reflect the latest cumulative speaking
pattern — but adding that same reflected fact to log-odds *again* every
tick meant confidence diverged toward 100% over a long meeting regardless
of whether the underlying evidence actually supported it. This surfaced as
a failing test on `ambiguous_two_speakers`: a scenario designed to stay
uncertain instead resolved to `CONFIRMED` after enough ticks passed, purely
from time, not evidence. Fixed by splitting signals into **one-shot**
(genuinely new evidence each time — e.g. a new utterance) vs. **state**
(a current assessment that should *overwrite*, not stack) — see
`fusion_engine.STATE_SIGNALS` and ARCHITECTURE.md §3.

**Bug 2 — small-sample overconfidence.** After fixing bug 1, the same
scenario still failed: with only 2-3 total speech turns in the meeting so
far, a 1-vs-0 turn split produced a raw ratio (100% vs. 0%) that got fused
at full strength, again pushing confidence to an extreme the actual sample
size didn't support. Fixed by adding a sample-size shrinkage factor to
`activity_answering_signal` — the signal's effective score is pulled toward
neutral (0.5) proportionally to how few total turns have been observed,
reaching full strength only once the group has accumulated a reasonable
number of turns. This is standard practice for ratio-based signals on small
samples (the same idea as a Beta-prior/Laplace-smoothed rate estimate) and
is now the general pattern used for any future ratio-based signal added to
this codebase.

Both bugs point at the same underlying lesson: **a system that produces a
confidence score is only as trustworthy as its calibration under sparse or
repeated evidence**, not just its accuracy on clean-cut cases. Anyone can
get the standard scenario right.

## 4. Accuracy

On the 8 scenarios: **7/8 resolve to a correct, confident identification
(`CONFIRMED` or `LIKELY`)**, and **1/8 (the deliberately ambiguous case)
correctly resolves to `AMBIGUOUS`** rather than a coin-flip guess — which
is the *intended* correct answer for that case, not a failure. Treating
"correctly declined to guess" as a passing outcome, not a miss, is itself
part of the evaluation design: a system graded purely on "did it name
someone" would be incentivized to guess, which is exactly the failure mode
Sherlock is trying to avoid in production (a wrongly-identified "candidate"
means every downstream fraud detector analyzes the wrong person's audio and
video).

This is measured against **8 synthetic scenarios**, not a large real-world
dataset — see limitations below for what that does and doesn't tell you.

## 5. Limitations

- **Synthetic data, not production traffic.** 8 scenarios prove the
  mechanism handles every *named* failure mode at least once each, and
  handles them compositionally (e.g. `silent_observers` combines silence
  detection with structural exclusion). They do not establish a
  statistical accuracy rate you could quote to a customer — that requires
  either real interview data or a much larger, more varied synthetic
  corpus with adversarial cases (e.g. an interviewer who happens to talk a
  lot, a candidate who is unusually quiet, two candidates being
  interviewed back-to-back in one continuous meeting).
- **Face continuity is a stub.** `face_cluster_id` is passed through
  cleanly and used correctly by the fusion logic, but this prototype does
  not run an actual face-embedding model — that's a well-understood,
  separate CV problem, not the reasoning problem this challenge is about.
- **Rule-based transcript classifier is English-centric** and tuned on a
  small hand-written vocabulary of question-starters. It would need
  expansion (or a fully LLM-based path, accepting the latency/cost
  tradeoff discussed in ARCHITECTURE.md §4) for multilingual interviews.
- **The continuous-learning update is a perceptron, not production-grade.**
  It proves the mechanism end-to-end (weights visibly change after
  feedback — run `--scenario standard` and watch the printed deltas) but
  a real deployment needs a proper regularized model trained across many
  historical sessions, almost certainly segmented by company/interview
  format, per ARCHITECTURE.md §5.
- **No adversarial-candidate modeling.** This system identifies *who is
  probably the candidate*; it does not itself try to detect if someone is
  actively trying to spoof the identification (e.g. a proxy test-taker who
  also tries to dominate the speaking time to be misidentified as the
  legitimate candidate). That's arguably a second, related but distinct
  Sherlock problem — feeding this system's confidence trace into the
  deepfake/voice-clone detectors as *context* (e.g. "identification
  confidence dropped sharply mid-call" is itself a fraud signal) seems
  like a natural next step, not something this prototype claims to solve.

## 6. What I'd improve next, given more time

1. Real face-embedding clustering (swap the `face_cluster_id` stub for an
   actual model) — this closes the last gap between the rename-handling
   *logic* (already correct) and a fully production-grade rename-handling
   *system*.
2. A larger, adversarial scenario set — specifically cases designed to
   fool one signal at a time on purpose, to pressure-test whether the
   fusion approach's graceful-degradation claim holds under deliberate
   attack, not just naturally messy data.
3. Replace the perceptron feedback update with proper regularized logistic
   regression trained offline across historical sessions, with per-segment
   (company/region/interview-format) weight variants.
4. Feed the confidence trace itself (not just the final identification)
   into Sherlock's other fraud detectors as a real-time input — a sharp,
   unexplained mid-call confidence drop is itself worth flagging.
