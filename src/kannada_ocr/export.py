"""Export a checkpoint to ONNX and build the character language model used by beam search.

python -m kannada_ocr.export runs/finetune/last.pt
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .engine import MODEL_DIR
from .imaging import LINE_HEIGHT
from .lm import CharLM
from .model import CRNN
from .text import NUM_CLASSES
from .train import ROOT, load_model


def export_onnx(model: CRNN, path: Path) -> None:
    """Weights go inside the .onnx file; batch size and width stay dynamic."""
    path.parent.mkdir(parents=True, exist_ok=True)
    batch, width = torch.export.Dim("batch"), torch.export.Dim("width")
    program = torch.onnx.export(
        model.cpu().eval(),
        (torch.zeros(2, 1, LINE_HEIGHT, 320),),
        input_names=["image"],
        output_names=["log_probs"],
        dynamic_shapes={"x": {0: batch, 3: width}},
        dynamo=True,
        verbose=False,
    )
    program.save(str(path), external_data=False)


def max_difference(model: CRNN, path: Path, widths: tuple[int, ...] = (16, 101, 320, 1500)) -> float:
    """Largest absolute difference in log-probability between PyTorch and ONNX Runtime."""
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng, worst = np.random.default_rng(0), 0.0
    for w in widths:
        x = rng.random((1, 1, LINE_HEIGHT, w), dtype=np.float32)
        with torch.no_grad():
            a = model.cpu().eval()(torch.from_numpy(x)).numpy()
        worst = max(worst, float(np.abs(a - session.run(None, {"image": x})[0]).max()))
    return worst


def build_lm(path: Path, order: int, lines: int, min_count: int) -> CharLM:
    """N-gram counts from the training text only: 85% Kannada, 15% English."""
    rng, text = random.Random(0), []
    for script, share in (("kn", 0.85), ("en", 0.15)):
        paragraphs = (ROOT / "data" / "text" / f"train.{script}.txt").read_text().splitlines()
        rng.shuffle(paragraphs)
        text += paragraphs[: int(lines * share)]
    lm = CharLM.train(text, order, NUM_CLASSES - 1, min_count)
    lm.save(path)
    return lm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, default=MODEL_DIR)
    args = ap.parse_args()
    model = load_model(args.checkpoint)
    onnx_path, lm_path = args.out / "crnn.onnx", args.out / "charlm.json.gz"
    export_onnx(model, onnx_path)
    build_lm(lm_path, order=6, lines=30_000, min_count=4)
    print(f"{onnx_path}: {onnx_path.stat().st_size / 1e6:.1f} MB")
    print(f"{lm_path}: {lm_path.stat().st_size / 1e6:.1f} MB")
    print(f"largest log-probability difference from PyTorch: {max_difference(model, onnx_path):.2e}")


if __name__ == "__main__":
    main()
