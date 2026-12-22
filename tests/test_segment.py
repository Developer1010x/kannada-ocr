from pathlib import Path

import numpy as np
import pytest

from kannada_ocr.imaging import binarise
from kannada_ocr.render import load_font
from kannada_ocr.segment import segment_lines

LINES = (Path(__file__).resolve().parent.parent / "data" / "text" / "test.kn.txt").read_text().splitlines()


def _page(texts: list[str], pitch: int, font: str = "tirokannada/TiroKannada-Regular.ttf") -> np.ndarray:
    page = np.full((pitch * len(texts) + 80, 1200), 255, np.uint8)
    for i, t in enumerate(texts):
        ink = (load_font(font, 32).render(t) * 255).astype(np.uint8)[:, :1100]
        view = page[40 + i * pitch :, 40:][: ink.shape[0], : ink.shape[1]]
        np.minimum(view, 255 - ink[: view.shape[0]], out=view)
    return page


@pytest.mark.parametrize("pitch", [52, 64, 90])
def test_finds_every_line_in_order(pitch):
    page = _page(LINES[:12], pitch)
    boxes = segment_lines(binarise(page))
    assert len(boxes) == 12
    assert [b.top for b in boxes] == sorted(b.top for b in boxes)
    for i, b in enumerate(boxes):
        assert abs(b.top - (40 + i * pitch)) < 0.45 * pitch


def test_subscript_consonants_do_not_become_lines_of_their_own():
    # below-base forms separated from the baseline by blank rows
    texts = ["ಅಪ್ಪ ಅಮ್ಮ ಅಣ್ಣ ಅಕ್ಕ", "ಹಳ್ಳಿ ಬೆಟ್ಟ ಕಲ್ಲು", "ನನ್ನ ಅನ್ನ"]
    assert len(segment_lines(binarise(_page(texts, 90, "benne/Benne-Regular.ttf")))) == 3


def test_blank_page_specks_and_solid_bars_give_no_lines():
    ink = np.zeros((400, 600), bool)
    assert segment_lines(ink) == []
    ink[np.random.default_rng(0).integers(0, 400, 40), np.random.default_rng(1).integers(0, 600, 40)] = True
    assert segment_lines(ink) == []
    bar = np.zeros((400, 600), bool)
    bar[100:140, 50:550] = True
    assert segment_lines(bar) == []
