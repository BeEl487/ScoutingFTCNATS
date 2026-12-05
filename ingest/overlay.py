"""Parse broadcast overlay OCR text (match clock, scores)."""
from __future__ import annotations

import re

_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1",
                      "S": "5", "s": "5", "B": "8", ";": ":", ".": ":", ",": ":"})


def parse_clock(text) -> float:
    """'2:30' -> 150.0; '0:07' -> 7.0; '45' -> 45.0. NaN if unreadable."""
    if text is None:
        return float("nan")
    t = str(text).strip().translate(_FIX)
    t = re.sub(r"\s+", "", t)
    m = re.search(r"(\d{1,2}):(\d{2})", t)
    if m:
        mm, ss = int(m.group(1)), int(m.group(2))
        if ss < 60:
            return float(mm * 60 + ss)
        return float("nan")
    m = re.fullmatch(r"(\d{3,4})", t)       # colon dropped: 230 -> 2:30
    if m:
        s = m.group(1)
        mm, ss = int(s[:-2]), int(s[-2:])
        if ss < 60:
            return float(mm * 60 + ss)
        return float("nan")
    m = re.fullmatch(r"(\d{1,2})", t)
    if m:
        return float(int(m.group(1)))
    return float("nan")


def parse_score(text) -> float:
    """First integer in the text (after common OCR letter->digit fixes); NaN if none."""
    if text is None:
        return float("nan")
    t = str(text).strip().translate(_FIX).replace(":", "")
    m = re.search(r"-?\d+", t)
    return float(int(m.group(0))) if m else float("nan")
