"""The full pipeline: image -> binarise -> deskew -> lines -> recognise -> decode. Needs no PyTorch."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .decode import beam_search, greedy
from .imaging import binarise, estimate_skew, load_gray, normalise_line, output_steps, rotate
from .lm import CharLM
from .segment import Box, segment_lines
from .text import normalise

MODEL_DIR = Path(__file__).resolve().parent / "weights"
RIGHT_PAD = 16  # columns


@dataclass(frozen=True)
class Line:
    text: str
    confidence: float
    box: Box  # pixels in the deskewed page


@dataclass(frozen=True)
class Page:
    lines: list[Line]
    skew: float  # degrees the page was rotated by before segmentation; box coordinates are after it
    width: int
    height: int

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)

    def to_dict(self) -> dict:
        d = asdict(self)
        for line in d["lines"]:
            line["confidence"] = round(line["confidence"], 4)
        return d | {"text": self.text}


class Recogniser:
    """ONNX model plus decoder. `decoder` is "greedy" or "beam"."""

    def __init__(
        self,
        model: Path = MODEL_DIR / "crnn.onnx",
        decoder: str = "beam",
        lm: Path | None = MODEL_DIR / "charlm.json.gz",
        threads: int = 2,
    ):
        if decoder not in ("greedy", "beam"):
            raise ValueError(f"unknown decoder {decoder!r}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads, opts.inter_op_num_threads = threads, 1
        self._session = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self.decoder = decoder
        self.lm = CharLM.load(lm) if decoder == "beam" and lm is not None else None

    def log_probs(self, image: np.ndarray) -> np.ndarray:
        """T x classes for one normalised 48 x W line.

        Training batches pad short lines on the right, so the backward LSTM learned to start on blank
        paper; without padding it misreads last letters. The loss never covered the padded steps, so
        their output is meaningless and must be cut off again.
        """
        padded = np.pad(image, ((0, 0), (0, RIGHT_PAD))).astype(np.float32)
        logp = self._session.run(None, {"image": padded[None, None]})[0][0]
        return logp[: output_steps(image.shape[1])]

    def read(self, crop: np.ndarray) -> tuple[str, float]:
        """(text, confidence) for a grey crop holding one line or one word."""
        logp = self.log_probs(normalise_line(crop))
        text, confidence = greedy(logp)
        if self.decoder == "beam":
            text = beam_search(logp, self.lm)
        return normalise(text), confidence

    def read_page(self, gray: np.ndarray) -> Page:
        ink = binarise(gray)
        skew = estimate_skew(ink)
        if skew:
            gray = rotate(gray, skew)
            ink = binarise(gray)
        lines = []
        for box in segment_lines(ink):
            text, confidence = self.read(box.crop(gray))
            if text:
                lines.append(Line(text, confidence, box))
        return Page(lines, skew, gray.shape[1], gray.shape[0])

    def read_image(self, source: bytes | str | Path) -> Page:
        return self.read_page(load_gray(source))
