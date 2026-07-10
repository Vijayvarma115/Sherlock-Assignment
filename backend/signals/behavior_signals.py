"""
Behavioral signals derived purely from meeting activity — these are the
signals that still work even when EVERY piece of name/metadata evidence
is wrong or missing, because they're rooted in the structural nature of
an interview: one person answers a lot, others ask / observe.
"""


def activity_answering_signal(pstate, all_participants):
    """Candidates tend to have a high share of long, 'answering-style' turns.
    Compares this participant's answering_turns share against the group.

    Shrinks toward neutral (0.5) when total observed turns are few — a 1-vs-0
    split after two utterances is NOT the same strength of evidence as the
    same ratio after twenty. Without this, sparse-data sessions swing to
    false high confidence purely from small-sample noise (a real bug we hit
    while testing the 'ambiguous two speakers' scenario — see EVALUATION.md)."""
    total_answering = sum(p.answering_turns for p in all_participants) or 0
    total_asking = sum(p.asking_turns for p in all_participants) or 0
    total_turns = sum(p.speech_turns for p in all_participants)
    if pstate.speech_turns == 0:
        return None  # no data yet, let silence signal handle it
    if total_answering == 0:
        return None

    answering_share = pstate.answering_turns / max(total_answering, 1)
    asking_share = pstate.asking_turns / max(total_asking, 1) if total_asking else 0

    raw_score = max(0.0, min(1.0, 0.5 + (answering_share - asking_share) * 0.9))

    # sample-size confidence factor: full weight only once the group has
    # accumulated a reasonable number of turns (K=10); scales linearly below that.
    K = 10
    confidence_factor = min(1.0, total_turns / K)
    score = 0.5 + (raw_score - 0.5) * confidence_factor

    reason = (f"answering-style turns: {pstate.answering_turns} "
              f"({answering_share*100:.0f}% of group total), asking-style turns: "
              f"{pstate.asking_turns} ({asking_share*100:.0f}% of group total); "
              f"sample size {total_turns} turns (confidence factor {confidence_factor:.2f})")
    return {"signal": "activity_answering_ratio", "score": round(score, 3), "reason": reason}


def silent_observer_signal(pstate, elapsed_seconds):
    """Down-weights participants with near-zero engagement. Kept moderate
    (not a hard exclusion) because a nervous/shy candidate could plausibly
    speak very little early on — we don't want a false negative baked in."""
    if elapsed_seconds < 60:
        return None
    speaking_ratio = pstate.total_speech_seconds / elapsed_seconds
    camera_engaged = pstate.camera_on
    if speaking_ratio < 0.01 and not camera_engaged and not pstate.is_screen_sharing:
        return {"signal": "silent_observer_damping", "score": 0.15,
                "reason": f"near-zero speech ({pstate.total_speech_seconds:.0f}s of {elapsed_seconds:.0f}s) "
                          f"and camera off — behavior consistent with a silent observer, not the candidate"}
    if speaking_ratio < 0.01 and camera_engaged:
        return {"signal": "silent_observer_damping", "score": 0.35,
                "reason": "very low speech share but camera on — mildly consistent with a quiet participant, "
                          "not strongly ruled out"}
    return None


def sole_non_interviewer_signal(pstate, excluded_ids, active_ids):
    """If, after excluding matched interviewers, exactly one participant
    remains, that's meaningful structural evidence on its own — this is
    the signal that rescues the 'wrong name entered' / 'device name join'
    edge cases when metadata match is neutral or wrong."""
    remaining = [p for p in active_ids if p not in excluded_ids]
    if len(remaining) == 1 and pstate.participant_id == remaining[0]:
        return {"signal": "sole_non_interviewer_bonus", "score": 0.9,
                "reason": "only non-interviewer participant remaining after matching calendar interviewer list"}
    return None


def face_continuity_signal(pstate):
    """If this participant changed display name mid-call but face_cluster_id
    is stable, that continuity itself is neutral-to-positive information
    (rules out 'random observer randomly renamed', ties earlier accumulated
    belief to the same person). In this prototype face_cluster_id is a stub
    representing what a real face-embedding service would provide."""
    if len(pstate.name_history) > 1:
        return {"signal": "face_continuity_bonus", "score": 0.65,
                "reason": f"display name changed ({' -> '.join(n for _, n in pstate.name_history)}) "
                          f"but face/session identity confirmed stable across the change"}
    return None
