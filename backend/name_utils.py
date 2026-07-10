"""
Name-matching utilities.

Handles the messiest part of the whole problem: display names are not
identity. This module NEVER returns a confident negative for a generic
device name ("MacBook Pro") — it returns NEUTRAL, because a device name
carries zero information either way. That distinction (neutral vs.
negative evidence) is what keeps the Bayesian fusion honest.
"""

import difflib
import re

GENERIC_DEVICE_TOKENS = {
    "macbook", "macbook pro", "macbook air", "iphone", "ipad", "windows",
    "pc", "android", "unknown", "guest", "user", "laptop", "desktop",
    "meeting room", "conference room", "room", "device", "surface",
    "chromebook", "galaxy", "pixel",
}

# Small curated nickname <-> formal-name map (bidirectional lookup built below).
NICKNAME_PAIRS = [
    ("robert", "rob"), ("robert", "bob"), ("robert", "bobby"),
    ("elizabeth", "liz"), ("elizabeth", "beth"), ("elizabeth", "eliza"),
    ("william", "will"), ("william", "bill"), ("william", "billy"),
    ("michael", "mike"), ("michael", "mikey"),
    ("james", "jim"), ("james", "jimmy"),
    ("richard", "rick"), ("richard", "dick"), ("richard", "rich"),
    ("katherine", "kate"), ("katherine", "katie"), ("katherine", "kathy"),
    ("jennifer", "jen"), ("jennifer", "jenny"),
    ("christopher", "chris"),
    ("alexander", "alex"), ("alexandra", "alex"),
    ("daniel", "dan"), ("daniel", "danny"),
    ("joseph", "joe"), ("joseph", "joey"),
    ("nicholas", "nick"),
    ("priyanka", "priya"), ("venkatesh", "venky"), ("srinivas", "srini"),
    ("abhishek", "abhi"), ("rajesh", "raj"), ("krishnan", "krish"),
    ("vijayendra", "vijay"), ("anandhi", "ananya"),
    ("samantha", "sam"), ("benjamin", "ben"), ("jonathan", "jon"),
]

_NICK_MAP = {}
for formal, nick in NICKNAME_PAIRS:
    _NICK_MAP.setdefault(formal, set()).add(nick)
    _NICK_MAP.setdefault(nick, set()).add(formal)


def _clean(s: str) -> str:
    return re.sub(r"[^a-z\s]", "", s.lower()).strip()


def is_generic_device_name(name: str) -> bool:
    n = _clean(name)
    if not n:
        return True
    tokens = n.split()
    if not tokens:
        return True
    if n in GENERIC_DEVICE_TOKENS:
        return True
    # every token is a known device/generic token (e.g. "iphone", "guest")
    return all(t in GENERIC_DEVICE_TOKENS for t in tokens)


def soundex(s: str) -> str:
    s = _clean(s).replace(" ", "")
    if not s:
        return ""
    s = s.upper()
    codes = {**dict.fromkeys("BFPV", "1"), **dict.fromkeys("CGJKQSXZ", "2"),
             **dict.fromkeys("DT", "3"), "L": "4", **dict.fromkeys("MN", "5"), "R": "6"}
    first = s[0]
    tail = []
    prev = codes.get(first, "")
    for ch in s[1:]:
        code = codes.get(ch, "")
        if code and code != prev:
            tail.append(code)
        prev = code
    return (first + "".join(tail) + "000")[:4]


def _token_best_match(tokens_a, tokens_b):
    best = 0.0
    for a in tokens_a:
        for b in tokens_b:
            r = difflib.SequenceMatcher(None, a, b).ratio()
            nick_bonus = 0.9 if (a in _NICK_MAP and b in _NICK_MAP.get(a, set())) else 0.0
            phon_bonus = 0.15 if soundex(a) == soundex(b) and soundex(a) != "" else 0.0
            best = max(best, r, nick_bonus, r + phon_bonus if r > 0.4 else 0)
    return min(best, 1.0)


def name_match_score(joined_name: str, candidate_name: str) -> dict:
    """Returns {'score': 0..1, 'reason': str}. 0.5 == neutral (no information)."""
    if not joined_name or not candidate_name:
        return {"score": 0.5, "reason": "missing name data — neutral"}

    if is_generic_device_name(joined_name):
        return {"score": 0.5, "reason": f"'{joined_name}' is a generic device/app name — carries no identity information"}

    jn, cn = _clean(joined_name), _clean(candidate_name)
    if jn == cn:
        return {"score": 1.0, "reason": f"exact match to calendar candidate name '{candidate_name}'"}

    whole_ratio = difflib.SequenceMatcher(None, jn, cn).ratio()
    tok_ratio = _token_best_match(jn.split(), cn.split())
    score = max(whole_ratio, tok_ratio)

    if score > 0.85:
        reason = f"strong fuzzy/nickname match to '{candidate_name}' (score={score:.2f})"
    elif score > 0.55:
        reason = f"partial name match to '{candidate_name}' (score={score:.2f}) — possible nickname/typo"
    else:
        reason = f"display name '{joined_name}' does not resemble calendar candidate name '{candidate_name}'"

    return {"score": round(score, 3), "reason": reason}


def best_match_against_list(joined_name: str, name_list) -> dict:
    """Used for interviewer-list matching. Returns best score across the list."""
    if not name_list:
        return {"score": 0.0, "reason": "no comparison list provided"}
    best = None
    for cand in name_list:
        r = name_match_score(joined_name, cand)
        if best is None or r["score"] > best["score"]:
            best = r
            best["matched_against"] = cand
    return best
