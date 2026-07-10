"""
Signals derived from external metadata (calendar invite / ATS) fused
against join-time evidence (display name, email).

Deliberately kept separate from activity-based signals: metadata can be
WRONG (interviewer typos the candidate's name in the ATS) so it must not
dominate the fusion — it gets a meaningful but not overwhelming weight,
and is cross-checked by the interviewer-exclusion signal independently.
"""

from ..name_utils import name_match_score, best_match_against_list


def email_signal(participant_email, calendar_meta):
    if not participant_email or not calendar_meta.candidate_email:
        return None
    if participant_email.strip().lower() == calendar_meta.candidate_email.strip().lower():
        return {"signal": "email_exact_match", "score": 1.0,
                "reason": f"participant email exactly matches candidate email on file ({participant_email})"}
    return {"signal": "email_exact_match", "score": 0.2,
            "reason": f"participant email ({participant_email}) does not match candidate email on file"}


def email_domain_signal(participant_email, calendar_meta):
    if not participant_email or "@" not in participant_email or not calendar_meta.company_email_domain:
        return None
    domain = participant_email.split("@", 1)[1].lower()
    company = calendar_meta.company_email_domain.lower()
    if domain == company:
        return {"signal": "email_domain_heuristic", "score": 0.1,
                "reason": f"participant email domain ({domain}) matches the interviewing company's domain — likely internal staff, not the candidate"}
    return {"signal": "email_domain_heuristic", "score": 0.7,
            "reason": f"participant email domain ({domain}) is external to the company — consistent with an external candidate"}


def name_match_signal(display_name, calendar_meta):
    r = name_match_score(display_name, calendar_meta.candidate_name)
    return {"signal": "name_fuzzy_match", "score": r["score"], "reason": r["reason"]}


def interviewer_exclusion_signal(display_name, calendar_meta, threshold=0.78):
    r = best_match_against_list(display_name, calendar_meta.interviewer_names)
    if r["score"] >= threshold:
        return {"signal": "interviewer_list_exclusion", "score": 0.02,
                "reason": f"display name '{display_name}' strongly matches known interviewer '{r.get('matched_against')}' from the calendar invite"}
    return None
