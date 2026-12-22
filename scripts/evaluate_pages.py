"""Full pipeline on scanned book pages: segmentation errors count here, not only misread characters.

    uv run python scripts/evaluate_pages.py [--no-tesseract]

Scores ignore white space, because the transcriptions join or keep line breaks inconsistently.
Running headers and page numbers are printed on the scans but absent from the reference, so every
system is charged for reading them.
"""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

from kannada_ocr.engine import Recogniser
from kannada_ocr.metrics import edit_distance
from kannada_ocr.text import aksharas, for_scoring

ROOT = Path(__file__).resolve().parent.parent
BEST = ROOT / "data" / "raw" / "tessdata_best"


def squash(text: str) -> str:
    return for_scoring(text).replace(" ", "")


def tesseract(path: Path, psm: int, tessdata: Path | None = None) -> str:
    cmd = ["tesseract", str(path), "stdout", "-l", "kan+eng", "--psm", str(psm)]
    if tessdata:
        cmd += ["--tessdata-dir", str(tessdata)]
    env = os.environ | {"OMP_THREAD_LIMIT": "1"}
    return subprocess.run(cmd, capture_output=True, check=True, env=env).stdout.decode("utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tesseract", action="store_true")
    args = ap.parse_args()
    pages = json.loads((ROOT / "data" / "pages" / "pages.json").read_text())
    greedy, beam = Recogniser(decoder="greedy"), Recogniser()
    systems = {
        "engine, greedy": lambda p: greedy.read_image(p).text,
        "engine, beam": lambda p: beam.read_image(p).text,
    }
    if not args.no_tesseract and shutil.which("tesseract"):
        systems["tesseract fast, psm 3"] = lambda p: tesseract(p, 3)
        systems["tesseract fast, psm 6"] = lambda p: tesseract(p, 6)
        if (BEST / "kan.traineddata").exists():
            systems["tesseract best, psm 3"] = lambda p: tesseract(p, 3, BEST)
            systems["tesseract best, psm 6"] = lambda p: tesseract(p, 6, BEST)
    rows, totals = [], {s: [0, 0, 0, 0] for s in systems}
    for page in pages:
        ref = squash(page["text"])
        row = {"id": page["id"], "title": page["title"]}
        for name, read in systems.items():
            hyp = squash(read(ROOT / "data" / "raw" / "wikisource" / f"{page['id']}.jpg"))
            counts = (
                edit_distance(ref, hyp),
                len(ref),
                edit_distance(aksharas(ref), aksharas(hyp)),
                len(aksharas(ref)),
            )
            totals[name] = [a + b for a, b in zip(totals[name], counts, strict=True)]
            row[name] = {"cer": counts[0] / counts[1], "akshara_cer": counts[2] / counts[3]}
        rows.append(row)
        cells = "  ".join(f"{s}: {row[s]['cer']:.1%}" for s in systems)
        print(page["id"], cells, page["title"], flush=True)
    summary = {s: {"cer": t[0] / t[1], "akshara_cer": t[2] / t[3]} for s, t in totals.items()}
    for s, r in summary.items():
        print(f"{s:18} CER {r['cer']:.2%}  akshara CER {r['akshara_cer']:.2%}  ({len(pages)} pages)")
    (ROOT / "results").mkdir(exist_ok=True)
    out = {"summary": summary, "pages": rows}
    (ROOT / "results" / "pages.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
