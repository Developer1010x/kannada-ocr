"""Download text dumps, real word images and Tesseract's "best" models into data/raw/.

    uv run python scripts/fetch_data.py            # everything the results need
    uv run python scripts/fetch_data.py mozhi      # only the scanned words

Transfers resume after a dropped connection. Sizes and SHA-256 sums are checked against the files
the published results were made from. Nothing is unpacked: the archives are read in place.
"""

import hashlib
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
MOZHI = "https://cdn.iiit.ac.in/cdn/ilocr.iiit.ac.in/public/printed/phase-0/v0.5/kannada/akshara"
DUMPS = "https://dumps.wikimedia.org"
# Apache-2.0; only used as a baseline in the evaluation scripts
TESSDATA = "https://github.com/tesseract-ocr/tessdata_best/raw/e12c65a915945e4c28e237a9b52bc4a8f39a0cec"

# path -> (url, bytes wanted, SHA-256). Only the start of each Wikipedia dump is needed.
FILES = {
    "knwiki/knwiki.xml.bz2": (
        f"{DUMPS}/knwiki/20261201/knwiki-20261201-pages-articles.xml.bz2",
        10_000_000,
        "709f18c42689844a4edbe5ead45fe58a9fec8879aceff33da007f6e4b10cbd55",
    ),
    "simplewiki/simplewiki.part.bz2": (
        f"{DUMPS}/simplewiki/20261201/simplewiki-20261201-pages-articles.xml.bz2",
        20_000_000,
        "d10949e7b295603e538425670a49b92cceb7f90d5f4bf48b2afffd48d99deebb",
    ),
    "mozhi/test.zip": (
        f"{MOZHI}/test.zip",
        45_595_591,
        "3867c2f1205c8165b2a7c8197cc38d668447decccfc1444ab643c9ef6caed0bf",
    ),
    "tessdata_best/kan.traineddata": (
        f"{TESSDATA}/kan.traineddata",
        10_233_763,
        "6f195e0f33f0ec5118c97eff777ed70ac453d67c32bf06a43f79dab875f8ebfe",
    ),
    "tessdata_best/eng.traineddata": (
        f"{TESSDATA}/eng.traineddata",
        15_400_601,
        "8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba",
    ),
    "mozhi/val.zip": (
        f"{MOZHI}/val.zip",
        46_728_973,
        "3155f8b0bb6f628e8f66d1e01791a163cf9e357233f1ca330e1453c3873023b9",
    ),
}


def download(url: str, path: Path, size: int, attempts: int = 60) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for _ in range(attempts):
        have = path.stat().st_size if path.exists() else 0
        if have >= size:
            return
        headers = {"Range": f"bytes={have}-{size - 1}", "User-Agent": "ocr-dataset-builder/0.1"}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as r:
                if have and r.status != 206:
                    raise SystemExit(f"{url}: server ignored the range request; delete {path} and retry")
                with open(path, "ab") as f:
                    while chunk := r.read(1 << 16):
                        f.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            print(f"  {e}; retrying")
            time.sleep(5)
    raise SystemExit(f"gave up on {url}")


def sha256(path: Path, size: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while size and (chunk := f.read(min(1 << 20, size))):
            h.update(chunk)
            size -= len(chunk)
    return h.hexdigest()


def main() -> None:
    wanted = sys.argv[1:]
    for name, (url, size, digest) in FILES.items():
        if wanted and name.split("/")[0] not in wanted:
            continue
        print(name, flush=True)
        download(url, RAW / name, size)
        if sha256(RAW / name, size) != digest:
            raise SystemExit(f"{name}: checksum mismatch, the source has changed")


if __name__ == "__main__":
    main()
