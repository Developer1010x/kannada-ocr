"""A character n-gram language model with Witten-Bell smoothing, for beam search."""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

BOS = "\x02"


class CharLM:
    """P(c | up to order-1 previous characters).

    Witten-Bell: P(c|h) = (count(hc) + distinct(h) * P(c|h')) / (count(h) + distinct(h)), where h' is
    h without its oldest character. A context followed by many different characters trusts the
    shorter context more.
    """

    def __init__(self, order: int, counts: dict[str, dict[str, int]], vocab: int):
        self.order, self.counts, self.vocab = order, counts, vocab
        self._totals = {h: (sum(c.values()), len(c)) for h, c in counts.items()}
        self.logprob = lru_cache(maxsize=500_000)(self._logprob)

    @classmethod
    def train(cls, lines: Iterable[str], order: int, vocab: int, min_count: int = 1) -> CharLM:
        grams: Counter[str] = Counter()
        for line in lines:
            s = BOS + line
            for i in range(1, len(s)):
                for k in range(min(order, i + 1)):
                    grams[s[i - k : i + 1]] += 1
        counts: dict[str, dict[str, int]] = defaultdict(dict)
        for g, n in grams.items():
            if n >= min_count or len(g) <= 2:
                counts[g[:-1]][g[-1]] = n
        return cls(order, dict(counts), vocab)

    def _p(self, h: str, c: str) -> float:
        shorter = self._p(h[1:], c) if h else 1 / self.vocab
        if h not in self._totals:
            return shorter
        total, distinct = self._totals[h]
        return (self.counts[h].get(c, 0) + distinct * shorter) / (total + distinct)

    def _logprob(self, h: str, c: str) -> float:
        return math.log(self._p(h, c))

    def score(self, prefix: str, c: str) -> float:
        return self.logprob((BOS + prefix)[-(self.order - 1) :], c)

    def save(self, path: Path) -> None:
        payload = {"order": self.order, "vocab": self.vocab, "counts": self.counts}
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()
        path.write_bytes(gzip.compress(raw, 9, mtime=0))

    @classmethod
    def load(cls, path: Path) -> CharLM:
        d = json.loads(gzip.decompress(path.read_bytes()))
        return cls(d["order"], d["counts"], d["vocab"])
