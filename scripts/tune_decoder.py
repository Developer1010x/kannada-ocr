"""Grid-search the beam decoder's two weights on validation data only.

    uv run python scripts/tune_decoder.py

Data: real words from Mozhi's val split that were kept out of fine-tuning, and synthetic validation
lines in training fonts. No test image is read.
"""

import itertools
from pathlib import Path

from kannada_ocr.decode import beam_search, greedy
from kannada_ocr.engine import MODEL_DIR, Recogniser
from kannada_ocr.imaging import normalise_line
from kannada_ocr.lm import CharLM
from kannada_ocr.metrics import error_rates
from kannada_ocr.mozhi import read_split, tuning_split
from kannada_ocr.synth import evaluation_scans

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    recogniser, lm = Recogniser(decoder="greedy"), CharLM.load(MODEL_DIR / "charlm.json.gz")
    lines = (ROOT / "data" / "text" / "val.kn.txt").read_text().splitlines()[:150]
    _, real = tuning_split(read_split("val"))
    sets = {
        "real": [(t, g) for _, t, g in real],
        "synthetic": evaluation_scans(lines, "train", "kn", seed=100),
    }
    logps = {n: [(t, recogniser.log_probs(normalise_line(g))) for t, g in s] for n, s in sets.items()}

    def show(label: str, decode) -> None:
        rates = {n: error_rates((t, decode(lp)) for t, lp in s) for n, s in logps.items()}
        cells = "  ".join(f"{n} CER {r['cer']:.2%} akshara {r['akshara_cer']:.2%}" for n, r in rates.items())
        print(f"{label:24} {cells}", flush=True)

    print({n: len(s) for n, s in sets.items()})
    show("greedy", lambda lp: greedy(lp)[0])
    show("beam, no LM", lambda lp: beam_search(lp))
    for alpha, beta in itertools.product((0.15, 0.3, 0.5, 0.7), (0.0, 0.5, 1.0, 1.5)):
        show(f"alpha={alpha} beta={beta}", lambda lp, a=alpha, b=beta: beam_search(lp, lm, a, b))


if __name__ == "__main__":
    main()
