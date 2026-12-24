"""Shared text normalisation: strip greeting and sign-off 'envelope' from email bodies.

Rationale (Option A): 'has a greeting' and 'ends with Regards,' are not real phishing
signals, yet they separate synthetic attacks from messy real Enron mail almost perfectly.
Removing the envelope from EVERY email (attacks and legitimate alike) denies a detector that
shortcut, so the benchmark tests semantics, not surface form. Week 3 modelling uses the same
function, so attacks and real mail are treated identically.

strip_envelope() removes:
  - a leading greeting line (Hi/Hello/Dear/Hey/Good morning ...)
  - a trailing sign-off block (Regards/Thanks/Best/Sincerely ... + up to 3 short name lines)
  - collapses runs of blank lines and repeated spaces
It is conservative: it only strips clear greeting/sign-off lines, never body content.
"""
import re

_GREETING = re.compile(
    r"^\s*(?:hi|hello|hey|dear|good\s+(?:morning|afternoon|evening))\b[^\n]*\n+", re.I)
_SIGNOFF = re.compile(
    r"\n\s*(?:regards|best\s+regards|kind\s+regards|warm\s+regards|best|thanks|thank\s+you|"
    r"sincerely|cheers|respectfully|many\s+thanks)\b[^\n]*(?:\n[^\n]{0,60}){0,3}\s*$", re.I)


def strip_envelope(text):
    if not isinstance(text, str):
        return text
    t = _GREETING.sub("", text, count=1)
    t = _SIGNOFF.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def normalize_series(s):
    return s.map(strip_envelope)
