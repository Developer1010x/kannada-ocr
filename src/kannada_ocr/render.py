"""Render text to images with correct complex-script shaping (training and tests only).

HarfBuzz turns text into positioned glyph ids; FreeType rasterises each glyph id. The pair is used
directly because Pillow silently falls back to unshaped text when its Raqm layout engine is missing,
and unshaped Kannada (visible viramas, no below-base conjuncts) would poison the training data.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import freetype
import numpy as np
import uharfbuzz as hb

from .text import ZWNJ, is_kannada

FONT_DIR = Path(__file__).resolve().parents[2] / "fonts"
_DOTTED_CIRCLE = 0x25CC


class UnrenderableText(ValueError):
    """The font has no glyph for a character, or the sequence is not valid Kannada orthography."""


def script_runs(text: str) -> list[tuple[str, str]]:
    """Split into (script, run). HarfBuzz picks one shaper per buffer, so a buffer that starts with
    Latin would not apply Kannada shaping to the rest."""
    runs: list[list[str]] = []
    for ch in text:
        if is_kannada(ch):
            script = "Knda"
        elif ch.isascii() and ch.isalpha():
            script = "Latn"
        else:  # digits, punctuation, spaces and ZWNJ join whatever precedes them
            script = runs[-1][0] if runs else "Latn"
        if runs and runs[-1][0] == script:
            runs[-1][1] += ch
        else:
            runs.append([script, ch])
    return [(s, r) for s, r in runs]


class Font:
    """One font file at one size and weight."""

    def __init__(self, path: Path, size: int, weight: int = 400):
        self.size = size
        self._ft = freetype.Face(str(path))
        self._hb = hb.Font(hb.Face(hb.Blob.from_file_path(str(path))))
        if self._ft.has_multiple_masters:
            axes = self._ft.get_variation_info().axes
            wght = next((a for a in axes if a.tag == "wght"), None)
            if wght is not None:
                weight = int(min(max(weight, wght.minimum), wght.maximum))
                self._ft.set_var_design_coords([weight if a.tag == "wght" else a.default for a in axes])
                self._hb.set_variations({"wght": weight})
        self._ft.set_pixel_sizes(0, size)
        self._hb.scale = (size * 64, size * 64)
        self._glyphs: dict[int, tuple[np.ndarray | None, int, int]] = {}
        self._dotted = self._hb.get_nominal_glyph(_DOTTED_CIRCLE)

    def shape(self, text: str) -> list[tuple[int, int, int, int]]:
        """(glyph id, x advance, x offset, y offset) in 1/64 px, in visual order."""
        out = []
        for script, run in script_runs(text):
            buf = hb.Buffer()
            buf.add_str(run)
            buf.direction, buf.script, buf.language = "ltr", script, "kn" if script == "Knda" else "en"
            hb.shape(self._hb, buf)
            for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
                if info.codepoint == 0 and run[info.cluster] != ZWNJ:
                    raise UnrenderableText(f"no glyph for U+{ord(run[info.cluster]):04X}")
                if self._dotted and info.codepoint == self._dotted:
                    raise UnrenderableText(f"invalid sequence in {run!r}")
                out.append((info.codepoint, pos.x_advance, pos.x_offset, pos.y_offset))
        return out

    def _glyph(self, gid: int) -> tuple[np.ndarray | None, int, int]:
        """(coverage bitmap or None if blank, left bearing, top bearing), rasterised once per glyph."""
        if gid not in self._glyphs:
            self._ft.load_glyph(gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING)
            slot, bmp, a = self._ft.glyph, self._ft.glyph.bitmap, None
            if bmp.rows and bmp.width:
                a = np.array(bmp.buffer, dtype=np.uint8).reshape(bmp.rows, bmp.pitch)[:, : bmp.width]
            self._glyphs[gid] = (a, slot.bitmap_left, slot.bitmap_top)
        return self._glyphs[gid]

    def glyph_names(self, text: str) -> list[str]:
        return [self._hb.glyph_to_string(g[0]) for g in self.shape(text)]

    def render(self, text: str, margin: int = 4, tracking: float = 0.0) -> np.ndarray:
        """Ink coverage as float32 in [0, 1] (1 = ink), cropped to the font's line box or the ink,
        whichever is larger vertically. `tracking` adds pixels after every advancing glyph, like
        loosely set metal type."""
        placed, pen = [], 0
        for gid, advance, dx, dy in self.shape(text):
            bitmap, left, top = self._glyph(gid)
            if bitmap is not None:
                placed.append((round((pen + dx) / 64) + left, -round(dy / 64) - top, bitmap))
            pen += advance + (round(tracking * 64) if advance else 0)
        if not placed:
            raise UnrenderableText("no ink")
        left = min(x for x, _, _ in placed)
        right = max(x + a.shape[1] for x, _, a in placed)
        top = min(-int(0.75 * self.size), min(y for _, y, _ in placed))
        bottom = max(int(0.2 * self.size), max(y + a.shape[0] for _, y, a in placed))
        canvas = np.zeros((bottom - top + 2 * margin, right - left + 2 * margin), np.uint8)
        for x, y, a in placed:
            r, c = y - top + margin, x - left + margin
            view = canvas[r : r + a.shape[0], c : c + a.shape[1]]
            np.maximum(view, a, out=view)
        return canvas.astype(np.float32) / 255


@lru_cache(maxsize=256)
def load_font(relative_path: str, size: int, weight: int = 400) -> Font:
    return Font(FONT_DIR / relative_path, size, weight)


def font_paths(split: str, script: str) -> list[str]:
    """Paths of the fonts recorded in fonts/fonts.json for one split ("train" or "heldout")."""
    manifest = json.loads((FONT_DIR / "fonts.json").read_text())
    return [f["path"] for f in manifest if f["split"] == split and f["script"] == script]
