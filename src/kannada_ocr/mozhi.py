"""Mozhi-Kannada: real scanned word images with human transcriptions (IIIT Hyderabad, CC BY 4.0).

File names look like `0214-0078_6_25_1.jpeg`; the part before the dash identifies the book. The
official splits are random crops from the *same* pages, so a model tuned on one split has seen the
typefaces, paper and vocabulary of the others. Books in HELDOUT_BOOKS are therefore excluded from
fine-tuning and scored separately.
"""

from __future__ import annotations

import hashlib
import random
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image

from .imaging import load_gray, normalise_line
from .synth import Sample, SynthDataset, collate, fits_ctc
from .text import is_encodable, normalise

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "mozhi"
MAX_IMAGE_BYTES = 2_000_000


def book_of(name: str) -> str:
    return PurePosixPath(name).name.split("-")[0]


def is_heldout(book: str) -> bool:
    """About a third of the books, chosen by hash rather than by hand."""
    return int(hashlib.sha256(book.encode()).hexdigest(), 16) % 3 == 0


def read_split(split: str) -> list[tuple[str, str, np.ndarray]]:
    """(name, transcription, grey image) for "val" or "test". Read from the zip without unpacking, with
    each entry's declared size checked first."""
    out = []
    with zipfile.ZipFile(RAW / f"{split}.zip") as z:
        for line in z.read(f"{split}/{split}_gt.txt").decode("utf-8").splitlines():
            name, _, text = line.partition("\t")
            info = z.getinfo(f"{split}/{name}")
            if info.file_size > MAX_IMAGE_BYTES:
                raise ValueError(f"{name}: unexpectedly large image")
            out.append((name, normalise(text), load_gray(z.read(info))))
    return out


def tuning_split(items: list[tuple]) -> tuple[list[tuple], list[tuple]]:
    """Mozhi's val split without the held-out books, as (fine-tuning, decoder tuning) at 9:1."""
    seen = [it for it in items if not is_heldout(book_of(it[0]))]
    random.Random(0).shuffle(seen)
    cut = len(seen) // 10
    return seen[cut:], seen[:cut]


class MixedDataset(torch.utils.data.IterableDataset):
    """Synthetic batches with a share of batches made of lightly augmented real words."""

    def __init__(self, synth: SynthDataset, real: list[tuple], share: float, seed: int):
        self.synth, self.share, self.seed = synth, share, seed
        self.real = [(text, gray) for _, text, gray in real if text and is_encodable(text)]

    def __iter__(self) -> Iterator[tuple]:
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 7919 + (info.id if info else 0))
        nprng = np.random.default_rng(rng.randrange(2**32))
        synthetic = iter(self.synth)
        while True:
            if rng.random() >= self.share:
                yield next(synthetic)
                continue
            batch: list[Sample] = []
            while len(batch) < self.synth.batch_size:
                text, gray = rng.choice(self.real)
                s = Sample(normalise_line(jitter(gray, nprng)), text)
                if fits_ctc(s):
                    batch.append(s)
            yield collate(batch)


def jitter(gray: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Small changes only: these are real scans already."""
    img = Image.fromarray(gray)
    fx, fy = rng.uniform(0.85, 1.15), rng.uniform(0.6, 1.0)
    img = img.resize((max(8, int(img.width * fx)), max(12, int(img.height * fy))), Image.Resampling.BILINEAR)
    img = img.rotate(rng.normal(0, 0.7), Image.Resampling.BILINEAR, fillcolor=int(np.percentile(gray, 95)))
    a = np.asarray(img, dtype=np.float32) + rng.normal(0, rng.uniform(0, 8), (img.height, img.width))
    return np.clip(a, 0, 255).astype(np.uint8)
