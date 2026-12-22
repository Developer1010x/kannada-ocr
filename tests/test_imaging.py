import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from kannada_ocr.imaging import (
    LINE_HEIGHT,
    ImageRejected,
    binarise,
    estimate_skew,
    load_gray,
    normalise_line,
    otsu,
    rotate,
)


def _png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _bomb(width: int, height: int) -> bytes:
    """A tiny PNG whose header declares a huge image."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    pixels = zlib.compress(b"\0" * 1000)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")


@pytest.mark.parametrize("size", [(6000, 6000), (60_000, 60_000)])
def test_decompression_bomb_is_refused_from_its_header(size):
    data = _bomb(*size)
    assert len(data) < 200
    with pytest.raises(ImageRejected):
        load_gray(data)


def test_byte_limit_and_bad_files(tmp_path):
    with pytest.raises(ImageRejected, match="larger than"):
        load_gray(b"x" * 101, max_bytes=100)
    big = tmp_path / "big.png"
    big.write_bytes(b"x" * 101)
    with pytest.raises(ImageRejected, match="larger than"):
        load_gray(big, max_bytes=100)
    for bad in (b"", b"not an image", _png(Image.new("L", (50, 50)))[:60], b"GIF89a" + b"\0" * 50):
        with pytest.raises(ImageRejected):
            load_gray(bad)


def test_transparency_becomes_white_paper():
    assert load_gray(_png(Image.new("RGBA", (4, 4), (0, 0, 0, 0)))).min() == 255


def test_16_bit_grey_is_scaled_not_clipped():
    a = np.linspace(0, 65535, 256, dtype=np.uint16).reshape(16, 16)
    out = load_gray(_png(Image.fromarray(a)))
    assert out[0, 0] == 0 and out[-1, -1] == 255 and 100 < out[8, 0] < 155


def test_binarise_survives_a_shadow_that_defeats_one_threshold():
    paper = np.tile(np.linspace(250, 90, 400), (120, 1))
    truth = np.zeros((120, 400), bool)
    truth[50:56, 20:380:12] = truth[40:70, 24:380:24] = True
    gray = np.where(truth, paper - 60, paper).astype(np.uint8)
    local, single = binarise(gray), gray <= otsu(gray)
    assert (local != truth).mean() < 0.03
    assert (single != truth).mean() > 0.2


@pytest.mark.parametrize("angle", [-3.0, 0.0, 1.5, 4.0])
def test_skew_is_recovered(angle):
    page = np.full((500, 700), 255, np.uint8)
    for y in range(60, 440, 40):
        page[y : y + 14, 60:640:9] = 0
        page[y + 5 : y + 9, 60:640] = 0
    skewed = rotate(page, -angle)
    assert estimate_skew(binarise(skewed)) == pytest.approx(angle, abs=0.25)


def test_normalise_line_removes_margins_and_contrast():
    rng = np.random.default_rng(0)
    word = np.where(rng.random((40, 120)) < 0.5, 0, 255).astype(np.uint8)
    tight = normalise_line(word)
    faded = normalise_line(np.pad(word, 30, constant_values=255) // 4 + 150)
    assert tight.shape[0] == faded.shape[0] == LINE_HEIGHT
    assert abs(tight.shape[1] - faded.shape[1]) <= 12
    assert 0 <= faded.min() and faded.max() > 0.9


def test_a_lone_dash_is_not_blown_up():
    crop = np.full((48, 60), 255, np.uint8)
    crop[22:26, 10:50] = 0
    out = normalise_line(crop)
    assert (out > 0.5).any(1).sum() < LINE_HEIGHT / 4


def test_blank_and_tiny_crops_do_not_crash():
    for shape in ((1, 1), (3, 500), (48, 48)):
        assert normalise_line(np.full(shape, 200, np.uint8)).shape[0] == LINE_HEIGHT
