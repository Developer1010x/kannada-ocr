"""Score the engine and Tesseract on the same images; write results/results.json and predictions.

    uv run python scripts/evaluate.py [--no-tesseract] [--reuse]

--reuse keeps predictions already in runs/predictions.json and only runs systems missing from it.
Tesseract is run with its installed models and, if scripts/fetch_data.py has downloaded them, with the
larger "best" models. The engine's weights are runs/synthetic/onnx (synthetic data only) and
src/kannada_ocr/weights (the shipped model).
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from kannada_ocr.decode import beam_search, greedy
from kannada_ocr.engine import MODEL_DIR, Recogniser
from kannada_ocr.imaging import normalise_line
from kannada_ocr.lm import CharLM
from kannada_ocr.metrics import error_rates
from kannada_ocr.mozhi import book_of, is_heldout, read_split
from kannada_ocr.synth import evaluation_scans

ROOT = Path(__file__).resolve().parent.parent
BEST = ROOT / "data" / "raw" / "tessdata_best"
Items = list[tuple[str, np.ndarray]]


def test_sets() -> dict[str, tuple[bool, Items]]:
    """name -> (images are single words, (reference, grey image) pairs)."""
    sets: dict[str, tuple[bool, Items]] = {}
    for i, script in enumerate(("kn", "en")):
        lines = (ROOT / "data" / "text" / f"test.{script}.txt").read_text().splitlines()
        for j, split in enumerate(("train", "heldout")):
            name = f"synthetic {script}, {'training' if split == 'train' else 'held-out'} fonts"
            sets[name] = False, evaluation_scans(lines, split, script, seed=200 + 10 * i + j)
    words = read_split("test")
    held = [(t, g) for n, t, g in words if is_heldout(book_of(n))]
    rest = [(t, g) for n, t, g in words if not is_heldout(book_of(n))]
    sets["REAL words, held-out books"] = True, held
    sets["REAL words, other books"] = True, rest
    return sets


def run_engine(recogniser: Recogniser, lm: CharLM, items: Items) -> dict[str, list]:
    out: dict[str, list] = {"greedy": [], "beam": [], "confidence": []}
    for _, gray in items:
        logp = recogniser.log_probs(normalise_line(gray))
        text, confidence = greedy(logp)
        out["greedy"].append(text)
        out["confidence"].append(round(confidence, 4))
        out["beam"].append(beam_search(logp, lm))
    return out


def tesseract_batch(paths: list[str], psm: int, tessdata: Path | None) -> list[str]:
    """One process for all images; its output separates them with form feeds. If it crashes, the batch is
    halved until the image responsible is alone, and that image counts as read empty."""
    listing = Path(paths[0]).parent / "list.txt"
    listing.write_text("\n".join(paths) + "\n")
    cmd = ["tesseract", str(listing), "stdout", "-l", "kan+eng", "--psm", str(psm), "--dpi", "300"]
    if tessdata:
        cmd += ["--tessdata-dir", str(tessdata)]
    done = subprocess.run(cmd, capture_output=True, env=os.environ | {"OMP_THREAD_LIMIT": "1"})
    if done.returncode < 0:  # killed by a signal
        if len(paths) == 1:
            print(f"  Tesseract crashed on image {Path(paths[0]).stem}; scored as empty")
            return [""]
        half = len(paths) // 2
        return tesseract_batch(paths[:half], psm, tessdata) + tesseract_batch(paths[half:], psm, tessdata)
    done.check_returncode()
    texts = done.stdout.decode("utf-8").split("\f")[: len(paths)]
    if len(texts) != len(paths):
        raise RuntimeError(f"Tesseract returned {len(texts)} results for {len(paths)} images")
    return [" ".join(t.split()) for t in texts]


def run_tesseract(items: Items, psm: int, border: int, tessdata: Path | None) -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for i, (_, gray) in enumerate(items):
            fill = int(np.percentile(gray, 95))
            image = np.pad(gray, border, constant_values=fill) if border else gray
            paths.append(f"{tmp}/{i:05d}.png")
            Image.fromarray(image).save(paths[-1])
        out: list[str] = []
        for start in range(0, len(paths), 500):  # small batches, so that a crash costs little to isolate
            out += tesseract_batch(paths[start : start + 500], psm, tessdata)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tesseract", action="store_true")
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    use_tesseract = not args.no_tesseract and shutil.which("tesseract") is not None
    lm = CharLM.load(MODEL_DIR / "charlm.json.gz")
    models = {
        "synthetic-only": Recogniser(ROOT / "runs" / "synthetic" / "onnx" / "crnn.onnx", "greedy"),
        "fine-tuned": Recogniser(decoder="greedy"),
    }
    tesseracts: dict[str, Path | None] = {"tesseract fast": None}
    if (BEST / "kan.traineddata").exists():
        tesseracts["tesseract best"] = BEST
    saved = ROOT / "runs" / "predictions.json"
    predictions: dict[str, dict] = json.loads(saved.read_text()) if args.reuse else {}
    scores: dict[str, dict] = {}
    for name, (words, items) in test_sets().items():
        refs = [t for t, _ in items]
        hyps = predictions.setdefault(name, {"reference": refs})
        if hyps["reference"] != refs:
            raise RuntimeError(f"{name}: saved predictions are for different test data")
        for model, recogniser in models.items():
            if f"{model} beam" not in hyps:
                for key, values in run_engine(recogniser, lm, items).items():
                    hyps[f"{model} {key}"] = values
        for system, tessdata in tesseracts.items() if use_tesseract else ():
            for border in (0, 12):
                key = f"{system}{', white border' if border else ''}"
                if key not in hyps:
                    hyps[key] = run_tesseract(items, 8 if words else 7, border, tessdata)
        saved.write_text(json.dumps(predictions, ensure_ascii=False))
        systems = [k for k in hyps if k != "reference" and "confidence" not in k]
        scores[name] = {k: error_rates(zip(refs, hyps[k], strict=True)) for k in systems}
        print(f"\n{name} (n={len(items)})")
        for k, r in scores[name].items():
            print(
                f"  {k:32} CER {r['cer']:6.2%}  akshara {r['akshara_cer']:6.2%}  "
                f"WER {r['wer']:6.2%}  exact {r['exact']:6.2%}",
                flush=True,
            )
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    version = "not run"
    if use_tesseract:
        version = subprocess.run(["tesseract", "--version"], capture_output=True, text=True).stdout.split(
            "\n"
        )[0]
    meta = {"platform": platform.platform(), "tesseract": version}
    (out / "results.json").write_text(json.dumps({"meta": meta, "scores": scores}, indent=2) + "\n")


if __name__ == "__main__":
    main()
