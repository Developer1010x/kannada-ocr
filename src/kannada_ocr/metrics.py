"""Error rates: edit distance over code points, aksharas and words."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .text import aksharas, for_scoring


def edit_distance(a: Sequence, b: Sequence) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def align(ref: Sequence, hyp: Sequence) -> list[tuple]:
    """Minimum-cost alignment as (ref item or None, hyp item or None) pairs."""
    n, m = len(ref), len(hyp)
    d = [[i + j if i * j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    out, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            out.append((ref[i], hyp[j]))
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            out.append((ref[i], None))
        else:
            j -= 1
            out.append((None, hyp[j]))
    return out[::-1]


def error_rates(pairs: Iterable[tuple[str, str]]) -> dict[str, float | int]:
    """Corpus-level rates for (reference, hypothesis) pairs: total edits / total reference length.

    `akshara_cer` is the stricter character rate: one wrong vowel sign spoils the whole akshara.
    `exact` is the share of items reproduced perfectly.
    """
    n = exact = 0
    edits = {"cer": 0, "akshara_cer": 0, "wer": 0}
    total = dict.fromkeys(edits, 0)
    for ref, hyp in pairs:
        ref, hyp = for_scoring(ref), for_scoring(hyp)
        n += 1
        exact += ref == hyp
        for name, split in (("cer", list), ("akshara_cer", aksharas), ("wer", str.split)):
            r, h = split(ref), split(hyp)
            edits[name] += edit_distance(r, h)
            total[name] += len(r)
    out: dict[str, float | int] = {k: edits[k] / max(1, total[k]) for k in edits}
    return out | {"exact": exact / max(1, n), "n": n, "ref_chars": total["cer"]}
