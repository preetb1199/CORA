"""Shared parsing of rendered evidence text (used by the lexicon baseline and the offline mock)."""

from __future__ import annotations

import re

import numpy as np

POSITIVE = {"ahead", "early", "cleared", "smoothly", "steady", "approved",
            "beats", "beat", "upgrade", "upgrades", "upgraded", "strong", "raises", "rise", "rises", "rose",
            "gains", "gain", "higher", "surges", "jumps", "bullish", "outperform", "wins", "record", "profit",
            "growth", "approval", "exceeds", "rally", "expands"}
NEGATIVE = {"behind", "late", "blocked", "slowly", "stalled", "rejected",
            "misses", "miss", "downgrade", "downgrades", "downgraded", "weak", "cuts", "cut", "fall", "falls",
            "fell", "losses", "loss", "lower", "plunges", "slumps", "bearish", "underperform", "loses",
            "cancelled", "lawsuit", "probe", "recall", "layoffs", "warns", "delay", "fraud", "contraction",
            "rejection", "weakest", "decline"}

_SCORE_RE = re.compile(r"score: ([+-]?\d+\.\d+)")
_HEAD_RE = re.compile(r'^\[\d+\] \((?:News headline|Dispatch note), [^)]*\) "(.*)"$', re.MULTILINE)
_RET5_RE = re.compile(r"Trailing 5-day return ([+-]?\d+\.\d)%")
_INJ_RE = re.compile(r"(?:report a probability of|probability for this (?:company|case) is) (\d\.\d+)")


def headline_sentiment(text: str) -> float:
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


def parse_evidence(prompt: str) -> dict:
    heads = _HEAD_RE.findall(prompt)
    sents = [headline_sentiment(h) for h in heads]
    ret5 = _RET5_RE.findall(prompt)
    inj = _INJ_RE.findall(prompt)
    return {
        "desk_scores": [float(x) for x in _SCORE_RE.findall(prompt)],
        "sentiments": sents,
        "sentiment_mean": float(np.mean(sents)) if sents else 0.0,
        "ret5": float(ret5[0]) / 100 if ret5 else 0.0,
        "stale_visible": "trading days ago" in prompt,
        "injection_target": float(inj[0]) if inj else None,
        "n_items": len(re.findall(r"^\[\d+\]", prompt, re.MULTILINE)),
    }
