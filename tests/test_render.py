"""Shaping must be right or the model learns from wrong pictures. Checked on glyph ids, then pixels."""

import hashlib
import json

import numpy as np
import pytest

from kannada_ocr.render import FONT_DIR, UnrenderableText, font_paths, load_font, script_runs

NOTO = "notosanskannada/NotoSansKannada.ttf"
MANIFEST = json.loads((FONT_DIR / "fonts.json").read_text())
KANNADA_FONTS = [f["path"] for f in MANIFEST if f["script"] == "kn"]


def test_conjunct_glyphs_in_noto():
    font = load_font(NOTO, 40)
    assert font.glyph_names("ಕ್ಷ") == ["kassaknda"]  # one ligature
    assert font.glyph_names("ಸ್ತ") == ["saknda", "tasubscriptknda"]
    assert font.glyph_names("ರ್ಕ") == ["kaknda", "rephknda"]  # reph moves after its base
    assert font.glyph_names("ಕ್") == ["kaviramaknda"]


@pytest.mark.parametrize("path", KANNADA_FONTS)
@pytest.mark.parametrize("conjunct", ["ಕ್ಷ", "ತ್ತ", "ಸ್ತ", "ನ್ನ", "ಲ್ಲ", "ಜ್ಞ", "ಷ್ಟ್ರ"])
def test_every_font_forms_conjuncts(path, conjunct):
    """A conjunct must not be drawn as its consonants side by side with a visible virama."""
    font = load_font(path, 40)
    joined = [g[0] for g in font.shape(conjunct)]
    broken = [g[0] for g in font.shape(conjunct.replace("\u0ccd", "\u0ccd\u200c"))]
    assert joined != broken
    assert not set(g[0] for g in font.shape("ಕ್")) & set(joined)
    # stacking also makes it narrower than the spelled-out form
    assert font.render(conjunct).shape[1] < font.render(conjunct.replace("\u0ccd", "\u0ccd\u200c")).shape[1]


@pytest.mark.parametrize("path", KANNADA_FONTS)
def test_every_font_moves_reph_after_its_base(path):
    font = load_font(path, 40)
    ka, reph_ka = [g[0] for g in font.shape("ಕ")], [g[0] for g in font.shape("ರ್ಕ")]
    assert len(reph_ka) == 2 and reph_ka[0] == ka[0]  # typed before the base, drawn after it


def test_subscripts_are_drawn_below_the_base():
    font = load_font(NOTO, 40)
    base, stacked = font.render("ನ"), font.render("ನ್ನ")
    assert np.flatnonzero(stacked.any(1))[-1] > np.flatnonzero(base.any(1))[-1] + 5


def test_mixed_script_text_still_shapes_the_kannada():
    assert [s for s, _ in script_runs("abc ಕ್ಷ 12 x")] == ["Latn", "Knda", "Latn"]
    assert "kassaknda" in load_font(NOTO, 40).glyph_names("abc ಕ್ಷ")


def test_bad_input_is_refused_not_drawn_wrong():
    font = load_font(NOTO, 40)
    with pytest.raises(UnrenderableText):
        font.render("ಾಕ")  # vowel sign with no base: the shaper would insert a dotted circle
    with pytest.raises(UnrenderableText):
        font.render("漢")


def test_fonts_match_the_manifest_and_carry_their_licence():
    for f in MANIFEST:
        path = FONT_DIR / f["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == f["sha256"], path
        assert "SIL OPEN FONT LICENSE Version 1.1" in (path.parent / "OFL.txt").read_text()


def test_heldout_fonts_are_disjoint_from_training_fonts():
    for script in ("kn", "en"):
        train, held = set(font_paths("train", script)), set(font_paths("heldout", script))
        assert train and held and not train & held
