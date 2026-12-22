"""Split a deskewed page into text lines using its horizontal projection profile."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int

    def crop(self, a: np.ndarray) -> np.ndarray:
        return a[self.top : self.bottom, self.left : self.right]


def _runs(mask: np.ndarray) -> list[list[int]]:
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2], strict=True)]


def _despeckle(ink: np.ndarray) -> np.ndarray:
    """Drop ink pixels with fewer than 3 ink pixels in their 3x3 neighbourhood (self included)."""
    p = np.pad(ink.astype(np.uint8), 1)
    count = sum(np.roll(np.roll(p, dy, 0), dx, 1) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    return ink & (count[1:-1, 1:-1] >= 3)


def segment_lines(ink: np.ndarray) -> list[Box]:
    """Line boxes, top to bottom, for a single-column page. `ink` is True where there is ink.

    1. Rows whose ink exceeds a small share of a typical text row form runs.
    2. Kannada prints subscript consonants below the baseline, often with a clear gap, so a thin run
       is usually part of a line rather than a line: it is merged into the nearer neighbour.
    3. A run much taller than the median holds touching lines and is cut at its emptiest rows.
    """
    ink = _despeckle(ink)
    profile = ink.sum(1).astype(np.float64)
    if profile.max(initial=0) == 0:
        return []
    busy = profile[profile > 0]
    runs = _runs(profile > max(1.0, 0.04 * np.percentile(busy, 90)))
    runs = [r for r in runs if r[1] - r[0] >= 3]
    if not runs:
        return []
    heights = np.array([b - a for a, b in runs])
    typical = float(np.median(heights[heights >= 0.4 * heights.max()]))
    if len(runs) > 2:
        # Weighted by height, so many slivers or one giant block do not define "typical".
        order = np.argsort(heights)
        cum = np.cumsum(heights[order])
        weighted = float(heights[order][np.searchsorted(cum, cum[-1] / 2)])
        typical = min(typical, weighted) if weighted > 0.4 * typical else typical

    merged: list[list[int]] = []
    for i, (a, b) in enumerate(runs):
        thin = b - a < 0.45 * typical
        gap_before = a - merged[-1][1] if merged else np.inf
        gap_after = runs[i + 1][0] - b if i + 1 < len(runs) else np.inf
        if thin and min(gap_before, gap_after) < 0.3 * typical:
            if gap_before <= gap_after:
                merged[-1][1] = b
            else:
                runs[i + 1][0] = a
        else:
            merged.append([a, b])

    lines: list[list[int]] = []
    for a, b in merged:
        parts = max(1, round((b - a) / (1.25 * typical))) if b - a > 1.7 * typical else 1
        cuts = [a]
        for k in range(1, parts):
            centre, slack = a + (b - a) * k / parts, 0.3 * (b - a) / parts
            lo, hi = int(centre - slack), int(centre + slack) + 1
            cuts.append(lo + int(np.argmin(profile[lo:hi])))
        cuts.append(b)
        lines += [[p, q] for p, q in zip(cuts, cuts[1:], strict=False)]

    boxes, pad = [], max(2, round(0.08 * typical))
    for a, b in lines:
        cols = np.flatnonzero(ink[a:b].any(0))
        # Skip rules, page-edge shadows and specks: too short, too narrow or solid.
        if len(cols) == 0 or b - a < 0.25 * typical or cols[-1] - cols[0] < 0.3 * typical:
            continue
        if ink[a:b, cols[0] : cols[-1] + 1].mean() > 0.7:
            continue
        boxes.append(
            Box(
                max(0, int(cols[0]) - pad),
                max(0, a - pad),
                min(ink.shape[1], int(cols[-1]) + 1 + pad),
                min(ink.shape[0], b + pad),
            )
        )
    return boxes
