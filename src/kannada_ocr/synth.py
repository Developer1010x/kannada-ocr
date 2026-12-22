"""Synthetic training lines: corpus text -> shaped rendering -> print and scan damage -> input tensor."""

from __future__ import annotations

import io
import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from .imaging import normalise_line, output_steps
from .render import UnrenderableText, font_paths, load_font
from .text import encode, normalise

SIZES = (28, 36, 44)
WEIGHTS = (300, 400, 400, 500, 600, 700)
_KN_DIGITS = str.maketrans("0123456789", "೦೧೨೩೪೫೬೭೮೯")


@dataclass
class Sample:
    image: np.ndarray  # float32, 48 x width, 1 = ink
    text: str


def degrade(ink: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Clean ink coverage in [0, 1] -> uint8 grey scan with random damage."""
    img = Image.fromarray((ink * 255).astype(np.uint8))
    w, h = img.size
    if rng.random() < 0.5:  # shear (slant) plus a slight residual rotation
        s, r = rng.normal(0, 0.08), np.tan(np.radians(rng.normal(0, 0.5)))
        img = img.transform(
            (w + 8, h + 8),
            Image.Transform.AFFINE,
            (1, s, -s * h / 2 - 4, r, 1, -r * w / 2 - 4),
            Image.Resampling.BILINEAR,
        )
    if rng.random() < 0.4:  # ink spread or worn type
        # MinFilter erases thin strokes, so blend it with the original instead of applying it whole
        thin = Image.blend(img, img.filter(ImageFilter.MinFilter(3)), 0.5)
        img = img.filter(ImageFilter.MaxFilter(3)) if rng.random() < 0.6 else thin
    if rng.random() < 0.5:  # horizontal stretch: fonts differ in set width
        img = img.resize((max(8, int(img.width * rng.uniform(0.8, 1.25))), img.height))
    if rng.random() < 0.6:  # scan resolution
        f = rng.uniform(0.45, 0.9)
        img = img.resize((max(8, int(img.width * f)), max(12, int(img.height * f))), Image.Resampling.BOX)
    if rng.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    a = np.asarray(img, dtype=np.float32) / 255
    if rng.random() < 0.3:  # broken strokes: ink fades in blotches
        blotch = rng.random((a.shape[0] // 8 + 2, a.shape[1] // 8 + 2)).astype(np.float32)
        field = Image.fromarray((blotch * 255).astype(np.uint8)).resize(
            a.shape[::-1], Image.Resampling.BICUBIC
        )
        a = a * np.clip(np.asarray(field, dtype=np.float32) / 255 * 1.2 + 0.4, 0, 1)
    paper, dark = rng.uniform(190, 255), rng.uniform(0, 90)
    out = paper - a * (paper - dark)
    if rng.random() < 0.3:  # uneven lighting
        out = out - np.linspace(0, rng.uniform(-25, 25), out.shape[1], dtype=np.float32)
    if rng.random() < 0.6:
        out = out + rng.normal(0, rng.uniform(1, 11), out.shape)
    if rng.random() < 0.15:  # specks
        out = np.where(rng.random(out.shape) < rng.uniform(0.0005, 0.004), rng.uniform(0, 255), out)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        buf = io.BytesIO()
        Image.fromarray(out).save(buf, "JPEG", quality=int(rng.integers(25, 80)))
        out = np.asarray(Image.open(buf))
    return out


def render_scan(text: str, font: str, size: int, weight: int, rng: np.random.Generator | None) -> np.ndarray:
    """uint8 grey line image; `rng=None` gives a clean one. Raises UnrenderableText if the font cannot
    set the text."""
    tracking = rng.uniform(0, 0.15) * size if rng is not None and rng.random() < 0.3 else 0.0
    ink = load_font(font, size, weight).render(text, tracking=tracking)
    return degrade(ink, rng) if rng is not None else (255 - ink * 255).astype(np.uint8)


class TextSource:
    """Random word spans from the training paragraphs, plus synthetic numbers and rare characters."""

    def __init__(self, paragraphs: dict[str, list[str]], kannada_share: float = 0.8):
        self.paragraphs = paragraphs
        self.kannada_share = kannada_share

    @classmethod
    def from_dir(cls, folder: Path, **kw) -> TextSource:
        return cls({s: (folder / f"train.{s}.txt").read_text().splitlines() for s in ("kn", "en")}, **kw)

    def draw(self, rng: random.Random) -> tuple[str, str]:
        script = "kn" if rng.random() < self.kannada_share else "en"
        words = rng.choice(self.paragraphs[script]).split()
        # Half the samples are one to three words, half are line-length.
        n = rng.randint(1, 3) if rng.random() < 0.5 else rng.randint(4, 7)
        start = rng.randrange(max(1, len(words) - n + 1))
        text = " ".join(words[start : start + n])
        roll = rng.random()
        if roll < 0.05:  # dates, amounts, list numbers: scarce in running text
            number = rng.choice(
                [
                    str(rng.randrange(10 ** rng.randint(1, 6))),
                    f"{rng.randint(1, 31)}-{rng.randint(1, 12)}-{rng.randint(1800, 2030)}",
                ]
            )
            text = rng.choice([number, f"{number}. {text}", f"{text} {number}", f"({number})"])
        elif roll < 0.10:  # punctuation around a word
            pair = rng.choice(['""', "''", "()", " !", " ?", " ;", " :", "-,", " |"])
            text = f"{pair[0]}{text}{pair[1]}".strip()
        if script == "kn" and rng.random() < 0.35:
            text = text.translate(_KN_DIGITS)
        return script, normalise(text)


class SynthDataset(torch.utils.data.IterableDataset):
    """Endless stream of batches. Samples are pooled and sorted by width so batches pad little."""

    def __init__(self, source: TextSource, batch_size: int, seed: int, pool: int = 16, max_width: int = 1100):
        self.source, self.batch_size, self.seed = source, batch_size, seed
        self.pool, self.max_width = pool, max_width
        self.fonts = {s: font_paths("train", s) for s in ("kn", "en")}

    def sample(self, rng: random.Random, nprng: np.random.Generator) -> Sample | None:
        script, text = self.source.draw(rng)
        # Kannada fonts carry their own Latin letters, so they set some of the English too.
        fonts = self.fonts["kn"] if script == "kn" or rng.random() < 0.3 else self.fonts["en"]
        try:
            gray = render_scan(text, rng.choice(fonts), rng.choice(SIZES), rng.choice(WEIGHTS), nprng)
        except UnrenderableText:
            return None
        s = Sample(normalise_line(gray), text)
        return s if s.image.shape[1] <= self.max_width and fits_ctc(s) else None

    def __iter__(self) -> Iterator[tuple]:
        info = torch.utils.data.get_worker_info()
        seed = self.seed * 1000 + (info.id if info else 0)
        rng, nprng = random.Random(seed), np.random.default_rng(seed)
        while True:
            pool: list[Sample] = []
            while len(pool) < self.batch_size * self.pool:
                s = self.sample(rng, nprng)
                if s is not None:
                    pool.append(s)
            pool.sort(key=lambda s: s.image.shape[1])
            batches = [pool[i : i + self.batch_size] for i in range(0, len(pool), self.batch_size)]
            rng.shuffle(batches)
            for b in batches:
                yield collate(b)


def fits_ctc(s: Sample) -> bool:
    """CTC needs one step per label plus a blank between equal neighbours."""
    repeats = sum(a == b for a, b in zip(s.text, s.text[1:], strict=False))
    return 0 < len(s.text) + repeats <= output_steps(s.image.shape[1])


def collate(samples: list[Sample]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(images B x 1 x 48 x W, output steps per image, concatenated labels, label lengths).

    W is rounded up to a multiple of 32 so MPS compiles few distinct shapes."""
    width = -(-max(s.image.shape[1] for s in samples) // 32) * 32
    images = np.zeros((len(samples), 1, samples[0].image.shape[0], width), np.float32)
    for i, s in enumerate(samples):
        images[i, 0, :, : s.image.shape[1]] = s.image
    labels = [encode(s.text) for s in samples]
    return (
        torch.from_numpy(images),
        torch.tensor([output_steps(s.image.shape[1]) for s in samples]),
        torch.tensor([i for y in labels for i in y]),
        torch.tensor([len(y) for y in labels]),
    )


def evaluation_scans(lines: list[str], split: str, script: str, seed: int) -> list[tuple[str, np.ndarray]]:
    """Fixed damaged (text, grey image) pairs: each line once, cycling through the split's fonts."""
    fonts, rng, out = font_paths(split, script), np.random.default_rng(seed), []
    for i, line in enumerate(lines):
        try:
            out.append((line, render_scan(line, fonts[i % len(fonts)], 36, 400, rng)))
        except UnrenderableText:
            continue
    return out
