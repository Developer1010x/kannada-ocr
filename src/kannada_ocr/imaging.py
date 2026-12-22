"""Image loading with limits, binarisation, deskew and line normalisation. NumPy and Pillow only."""

from __future__ import annotations

import io
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

LINE_HEIGHT = 48
MAX_LINE_WIDTH = 2400
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 25_000_000
FORMATS = ("PNG", "JPEG", "TIFF", "BMP", "WEBP")


class ImageRejected(ValueError):
    """The input is not an acceptable image. The message is safe to show to a client."""


def load_gray(
    source: bytes | str | Path, max_bytes: int = MAX_BYTES, max_pixels: int = MAX_PIXELS
) -> np.ndarray:
    """Decode to a uint8 grey array, checking the byte size and then the header's pixel count before
    any pixel is decompressed. A 1 MB PNG can declare gigapixels, so the order matters."""
    if isinstance(source, bytes):
        data = source
    else:
        with open(source, "rb") as f:
            data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ImageRejected(f"image file is larger than {max_bytes} bytes")
    try:
        with warnings.catch_warnings():
            # Our own, lower limit is applied on the next line; Pillow's hard error still raises.
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            img = Image.open(io.BytesIO(data), formats=FORMATS)
        if img.width * img.height > max_pixels:
            raise ImageRejected(f"image has more than {max_pixels} pixels")
        img = ImageOps.exif_transpose(img)
        if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
            rgba = img.convert("RGBA")
            img = Image.new("RGBA", rgba.size, "white")
            img.alpha_composite(rgba)
        if img.mode.startswith("I"):  # 16-bit greyscale: convert("L") would clip, not scale
            a = np.asarray(img, dtype=np.float32)
            return (a / max(1.0, float(a.max())) * 255).astype(np.uint8)
        return np.asarray(img.convert("L"), dtype=np.uint8)
    except ImageRejected:
        raise
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ImageRejected("not a readable PNG, JPEG, TIFF, BMP or WebP image") from e


def output_steps(width: int) -> int:
    """Recogniser steps for an image width: its strided convolution rounds up, the pooling after it down."""
    return (width + 1) // 2 // 2


def otsu(gray: np.ndarray) -> int:
    """Global threshold maximising between-class variance; ink is `gray <= threshold`."""
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m = np.cumsum(hist * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        between = w0 * w1 * (m / w0 - (m[-1] - m) / w1) ** 2
    return int(np.nanargmax(np.where(np.isfinite(between), between, -1)))


def _box_sum(a: np.ndarray, r: int) -> np.ndarray:
    """Sum over a (2r+1)^2 window, clipped at the borders, from an integral image."""
    s = np.pad(a.astype(np.float64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    h, w = a.shape
    y0, y1 = np.clip(np.arange(h) - r, 0, h), np.clip(np.arange(h) + r + 1, 0, h)
    x0, x1 = np.clip(np.arange(w) - r, 0, w), np.clip(np.arange(w) + r + 1, 0, w)
    return s[y1][:, x1] - s[y0][:, x1] - s[y1][:, x0] + s[y0][:, x0]


def binarise(gray: np.ndarray, radius: int | None = None, k: float = 0.2) -> np.ndarray:
    """Sauvola local threshold. True = ink. Handles shadows and stains that defeat one threshold.

    T = mean * (1 + k * (std / 128 - 1)): on flat paper std is small, so T falls well below the paper
    tone and nothing is marked; near a stroke std is large and T approaches the local mean.
    """
    if radius is None:
        radius = max(12, min(gray.shape) // 60)
    g = gray.astype(np.float64)
    n = _box_sum(np.ones_like(g), radius)
    mean = _box_sum(g, radius) / n
    std = np.sqrt(np.maximum(_box_sum(g * g, radius) / n - mean * mean, 0))
    return g < mean * (1 + k * (std / 128 - 1))


def rotate(gray: np.ndarray, degrees: float, fill: int = 255) -> np.ndarray:
    img = Image.fromarray(gray)
    return np.asarray(img.rotate(degrees, Image.Resampling.BICUBIC, expand=True, fillcolor=fill))


def estimate_skew(ink: np.ndarray, limit: float = 5.0) -> float:
    """Rotation in degrees that makes text lines horizontal, within +-limit.

    Text lines give a spiky row profile when level, so the angle maximising the summed squared
    difference between adjacent rows wins. Rows are computed by shearing ink coordinates, which is
    far cheaper than rotating the image for each candidate.
    """
    step = max(1, max(ink.shape) // 1200)
    ys, xs = np.nonzero(ink[::step, ::step])
    if len(ys) < 50:
        return 0.0
    if len(ys) > 200_000:
        pick = np.random.default_rng(0).choice(len(ys), 200_000, replace=False)
        ys, xs = ys[pick], xs[pick]

    def score(deg: float) -> float:
        rows = ys - xs * np.tan(np.radians(deg))
        rows = np.round(rows - rows.min()).astype(np.int64)
        return float((np.diff(np.bincount(rows).astype(np.float64)) ** 2).sum())

    best = max(np.arange(-limit, limit + 1e-9, 0.5), key=score)
    best = max(np.arange(best - 0.4, best + 0.41, 0.1), key=score)
    # Without a clear gain over level, leave the page alone.
    return float(best) if score(best) > 1.05 * score(0.0) else 0.0


def normalise_line(gray: np.ndarray) -> np.ndarray:
    """Turn a line or word crop into the recogniser's input: float32, 48 rows, 0 = paper, 1 = ink.

    Training and inference both go through this function, so they cannot drift apart.
    """
    if gray.size == 0:
        raise ValueError("empty crop")
    lo, hi = np.percentile(gray, (1, 99))
    ink = np.clip((hi - gray.astype(np.float32)) / max(hi - lo, 16.0), 0, 1)
    mask = gray <= otsu(gray)
    rows, cols = np.flatnonzero(mask.sum(1) >= 2), np.flatnonzero(mask.any(0))
    if len(rows) and len(cols):
        h = gray.shape[0]
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        if bottom - top < 0.4 * h:  # a lone dash or full stop: keep the height as the scale cue
            top, bottom = 0, h
        pad = max(1, round(0.06 * (bottom - top)))
        ink = ink[max(0, top - pad) : bottom + pad, max(0, cols[0] - pad) : cols[-1] + 1 + pad]
    width = int(np.clip(round(ink.shape[1] * LINE_HEIGHT / ink.shape[0]), 16, MAX_LINE_WIDTH))
    img = Image.fromarray((ink * 255).astype(np.uint8)).resize(
        (width, LINE_HEIGHT), Image.Resampling.BILINEAR
    )
    return np.asarray(img, dtype=np.float32) / 255
