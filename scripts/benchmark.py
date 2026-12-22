"""CPU time on real scans, two ONNX Runtime threads: the engine per word and per page, Tesseract per page.

    uv run python scripts/benchmark.py

Prints medians. Tesseract is timed as a fresh process per page, which includes loading its models; the
engine is timed after its model is loaded, and its load time is printed separately.
"""

import json
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

from kannada_ocr.engine import Recogniser
from kannada_ocr.imaging import load_gray
from kannada_ocr.mozhi import read_split

ROOT = Path(__file__).resolve().parent.parent


def median_ms(function, items) -> float:
    times = []
    for item in items:
        t = time.perf_counter()
        function(item)
        times.append((time.perf_counter() - t) * 1000)
    return statistics.median(times)


def tesseract(path: Path) -> None:
    cmd = ["tesseract", str(path), "stdout", "-l", "kan+eng", "--psm", "3"]
    subprocess.run(cmd, capture_output=True, check=True, env=os.environ | {"OMP_THREAD_LIMIT": "2"})


def main() -> None:
    words = [g for _, _, g in read_split("test")[::50]]
    ids = [p["id"] for p in json.loads((ROOT / "data" / "pages" / "pages.json").read_text())]
    paths = [ROOT / "data" / "raw" / "wikisource" / f"{i}.jpg" for i in ids]
    pages = [load_gray(p) for p in paths]
    for decoder in ("greedy", "beam"):
        t = time.perf_counter()
        r = Recogniser(decoder=decoder)
        load = time.perf_counter() - t
        r.read(words[0])  # warm-up
        word, page = median_ms(r.read, words), median_ms(r.read_page, pages)
        print(f"{decoder}: load {load:.2f} s")
        print(f"  word {word:.1f} ms (n={len(words)}), page {page:.0f} ms (n={len(pages)})")
    if shutil.which("tesseract"):
        print(f"tesseract process, 2 threads: page {median_ms(tesseract, paths):.0f} ms (n={len(paths)})")


if __name__ == "__main__":
    main()
