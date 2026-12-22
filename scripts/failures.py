"""Write docs/FAILURES.md and docs/failures.png: what the shipped model gets wrong on real scans.

    uv run python scripts/failures.py     # after scripts/evaluate.py

Uses the held-out books only. The gallery is a seeded random sample of the errors, not a selection.
"""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from kannada_ocr.metrics import align
from kannada_ocr.mozhi import book_of, is_heldout, read_split
from kannada_ocr.text import aksharas, for_scoring

ROOT = Path(__file__).resolve().parent.parent
SET = "REAL words, held-out books"
SYSTEM = "fine-tuned beam"
SHOWN = 24


def label(akshara: str | None) -> str:
    return {None: "(nothing)", " ": "(space)"}.get(akshara, akshara)


def main() -> None:
    pred = json.loads((ROOT / "runs" / "predictions.json").read_text())[SET]
    images = [(t, g) for n, t, g in read_split("test") if is_heldout(book_of(n))]
    assert [t for t, _ in images] == pred["reference"]
    refs = [for_scoring(t) for t in pred["reference"]]
    hyps = [for_scoring(t) for t in pred[SYSTEM]]
    tess = [for_scoring(t) for t in pred.get("tesseract best, white border", [""] * len(refs))]
    wrong = [i for i, (r, h) in enumerate(zip(refs, hyps, strict=True)) if r != h]

    confusions: Counter[tuple[str, str]] = Counter()
    seen: Counter[str] = Counter()
    missed: Counter[str] = Counter()
    for r, h in zip(refs, hyps, strict=True):
        for a, b in align(aksharas(r), aksharas(h)):
            if a is not None:
                kind = (
                    "conjunct" if "\u0ccd" in a[:-1] else "Kannada, no conjunct" if a >= "\u0c80" else "other"
                )
                seen[kind] += 1
                missed[kind] += a != b
            if a != b:
                confusions[(label(a), label(b))] += 1

    out = [
        "# What it gets wrong",
        "",
        f"Shipped model, beam decoder, {len(refs)} real words from held-out books; {len(wrong)} are wrong.",
        "Written by `uv run python scripts/failures.py`.",
        "",
        "## Error rate by akshara type",
        "",
        "| type | in reference | wrong | rate |",
        "|---|---|---|---|",
    ]
    out += [f"| {k} | {n} | {missed[k]} | {missed[k] / n:.1%} |" for k, n in seen.most_common()]
    out += ["", "## Most frequent confusions", "", "| printed | read as | count |", "|---|---|---|"]
    out += [
        f"| {a.replace('|', chr(92) + '|')} | {b.replace('|', chr(92) + '|')} | {n} |"
        for (a, b), n in confusions.most_common(20)
    ]

    out += ["", "## Is the confidence useful?", "", "| confidence | words | exactly right |", "|---|---|---|"]
    conf = np.array(pred["fine-tuned confidence"])
    right = np.array([r == h for r, h in zip(refs, hyps, strict=True)])
    for lo, hi in ((0.99, 1.01), (0.95, 0.99), (0.9, 0.95), (0.8, 0.9), (0.0, 0.8)):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            out.append(f"| {lo:.2f} to {min(hi, 1.0):.2f} | {m.sum()} | {right[m].mean():.1%} |")

    sample = sorted(random.Random(0).sample(wrong, min(SHOWN, len(wrong))))
    out += [
        "",
        "## Random sample of the errors",
        "",
        "Images: Mozhi-Kannada (IIIT Hyderabad), CC BY 4.0, scaled and arranged in a grid,",
        "numbered left to right, top to bottom. The transcriptions have mistakes of their own, so compare",
        "with the picture: some rows are errors in the reference, not in the reading.",
        "",
        "![failed words](failures.png)",
        "",
        "| # | printed | this engine | Tesseract (best models) |",
        "|---|---|---|---|",
    ]
    cell_w, cell_h, columns = 300, 72, 4
    sheet = Image.new("L", (cell_w * columns, cell_h * -(-len(sample) // columns)), 255)
    for k, i in enumerate(sample):
        img = Image.fromarray(images[i][1])
        img.thumbnail((cell_w - 20, cell_h - 16))
        sheet.paste(img, (k % columns * cell_w + 10, k // columns * cell_h + 8))
        cells = [c.replace("|", "\\|") or "(empty)" for c in (refs[i], hyps[i], tess[i])]
        out.append(f"| {k + 1} | {' | '.join(cells)} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    sheet.save(ROOT / "docs" / "failures.png", optimize=True)
    (ROOT / "docs" / "FAILURES.md").write_text("\n".join(out) + "\n")
    print(f"{len(wrong)} of {len(refs)} wrong; wrote docs/FAILURES.md")


if __name__ == "__main__":
    main()
