"""CTC decoding: greedy, and prefix beam search with an optional character language model."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from .lm import CharLM
from .text import ALPHABET

BLANK = 0


def greedy(logp: np.ndarray) -> tuple[str, float]:
    """(text, confidence) from T x classes log-probabilities.

    Best class per step, collapse repeats, drop blanks. Confidence is the geometric mean, over the
    emitted characters, of each one's highest per-step probability.
    """
    best = logp.argmax(1)
    chars, peaks = [], []
    prev = BLANK
    for t, k in enumerate(best):
        if k != BLANK:
            if k == prev:
                peaks[-1] = max(peaks[-1], logp[t, k])
            else:
                chars.append(ALPHABET[k - 1])
                peaks.append(logp[t, k])
        prev = k
    return "".join(chars), float(math.exp(np.mean(peaks))) if peaks else 0.0


def _logadd(a: float, b: float) -> float:
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def beam_search(
    logp: np.ndarray,
    lm: CharLM | None = None,
    alpha: float = 0.3,
    beta: float = 0.5,
    width: int = 12,
    prune: float = -7.0,
) -> str:
    """Text maximising log P_ctc(text) + alpha * log P_lm(text) + beta * len(text).

    Greedy takes the best *path*; many paths spell the same text, so the beam keeps one entry per
    text and adds the paths up, split by whether they end in blank (needed to tell "ll" from "l").
    `beta` offsets the language model's preference for short output. Characters below `prune`
    log-probability at a step are skipped.
    """
    if lm is None:
        alpha = beta = 0.0
    beams: dict[str, tuple[float, float]] = {"": (0.0, -math.inf)}  # text -> (ends blank, ends char)
    bonus: dict[str, float] = {"": 0.0}  # text -> alpha * lm + beta * length
    for row in logp:
        candidates = [int(k) for k in np.flatnonzero(row > prune) if k != BLANK]
        blank = float(row[BLANK])
        nxt: dict[str, list[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for text, (pb, pc) in beams.items():
            both = _logadd(pb, pc)
            e = nxt[text]
            e[0] = _logadd(e[0], both + blank)
            for k in candidates:
                c, p = ALPHABET[k - 1], float(row[k])
                if text and text[-1] == c:
                    e[1] = _logadd(e[1], pc + p)  # same character continues
                    grown = pb + p  # a real repeat needs a blank in between
                else:
                    grown = both + p
                if grown == -math.inf:
                    continue
                new = text + c
                if new not in bonus:
                    bonus[new] = bonus[text] + beta + (alpha * lm.score(text, c) if lm else 0.0)
                n = nxt[new]
                n[1] = _logadd(n[1], grown)
        ranked = sorted(nxt.items(), key=lambda kv: _logadd(*kv[1]) + bonus[kv[0]], reverse=True)
        beams = {text: (s[0], s[1]) for text, s in ranked[:width]}
    return next(iter(beams))
