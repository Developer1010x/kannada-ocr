"""Download scanned book pages with proofread text from Kannada Wikisource, one page per book.

    uv run python scripts/fetch_pages.py            # fetch what data/pages/pages.json lists
    uv run python scripts/fetch_pages.py --select   # choose pages again and rewrite the manifest

Only pages marked "validated" (checked by two people) from files with a recorded open licence are
chosen. The manifest pins each text revision; images go to data/raw/wikisource/.
"""

import argparse
import html
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from kannada_ocr.text import is_encodable, normalise

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "pages" / "pages.json"
IMAGES = ROOT / "data" / "raw" / "wikisource"
API = "https://kn.wikisource.org/w/api.php"
VALIDATED = "ವರ್ಗ:ಪ್ರಕಟಿಸಿದವು"
OPEN_LICENCES = ("Public domain", "CC BY-SA 3.0", "CC BY-SA 4.0", "CC BY 3.0", "CC BY 4.0", "CC0")
WIDTH = 1400
MIN_WIDTH = 960  # Wikimedia serves some scans only at 500 px, about 8 px per letter: too coarse


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ocr-dataset-builder/0.1"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                return r.read(20_000_000)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            if isinstance(e, urllib.error.HTTPError) and e.code not in (429, 500, 502, 503, 504):
                raise
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"gave up on {url}")


def api(**params) -> dict:
    query = urllib.parse.urlencode(params | {"action": "query", "format": "json", "formatversion": 2})
    return json.loads(get(f"{API}?{query}"))


def plain_text(wikitext: str) -> str:
    """Body text of a Page: wikitext. Running headers sit in <noinclude> and are dropped."""
    t = wikitext.replace("\ufeff", "").replace("\u200b", "")
    t = re.sub(r"<noinclude>.*?</noinclude>|<!--.*?-->|<ref.*?</ref>", " ", t, flags=re.S)
    for _ in range(5):  # keep the last argument of formatting templates such as {{center|text}}
        t = re.sub(r"\{\{[^{}|]*\}\}", " ", t)
        t = re.sub(r"\{\{[^{}]*\|(?:\w+=)?([^{}|]*)\}\}", r"\1", t)
    t = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", t)
    t = re.sub(r"<[^>]+>|'{2,}|__\w+__", " ", t)
    return normalise(html.unescape(t))


def select(count: int, seed: int) -> list[dict]:
    books: dict[str, list[str]] = {}
    params = {"list": "categorymembers", "cmtitle": VALIDATED, "cmlimit": 500, "cmnamespace": 104}
    more: dict = {}
    while True:
        reply = api(**params, **more)
        for m in reply["query"]["categorymembers"]:
            books.setdefault(m["title"].rsplit("/", 1)[0], []).append(m["title"])
        if "continue" not in reply:
            break
        more = reply["continue"]
        time.sleep(2)
    rng, chosen = random.Random(seed), []
    for book in sorted(b for b, pages in books.items() if len(pages) >= 50):
        for title in rng.sample(sorted(books[book]), 4):
            page = api(titles=title, prop="revisions", rvprop="content|ids", rvslots="main")["query"][
                "pages"
            ][0]
            revision = page["revisions"][0]
            source = revision["slots"]["main"]["content"]
            text = plain_text(source)
            # running prose only: tables, verse layouts and near-empty pages test layout, not reading
            layout = re.search(r"\{\||\{\{[^{}]*(table|dhr|gap)|<poem", source)
            if (
                500 <= len(text) <= 2500
                and is_encodable(text)
                and not layout
                and not re.search(r"\dem\b", text)
            ):
                break
        else:
            continue
        number = int(title.rsplit("/", 1)[1])
        info = api(
            titles="File:" + book.split(":", 1)[1],
            prop="imageinfo",
            iiprop="url|size|extmetadata",
            iiurlwidth=WIDTH,
            iiurlparam=f"page{number}-{WIDTH}px",
        )["query"]["pages"][0].get("imageinfo", [{}])[0]
        licence = info.get("extmetadata", {}).get("LicenseShortName", {}).get("value")
        if licence not in OPEN_LICENCES or info.get("width", 0) < MIN_WIDTH:
            continue
        chosen.append(
            {
                "id": f"{len(chosen):02d}",
                "title": title,
                "revision": revision["revid"],
                "scan_licence": licence,
                "scan_page": info["descriptionurl"],
                "image_url": info["thumburl"],
                "text": text,
            }
        )
        print(len(chosen), licence, title, len(text), flush=True)
        if len(chosen) == count:
            break
        time.sleep(1)
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()
    if args.select:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        pages = select(args.count, seed=0)
        MANIFEST.write_text(json.dumps(pages, ensure_ascii=False, indent=1) + "\n")
    IMAGES.mkdir(parents=True, exist_ok=True)
    for page in json.loads(MANIFEST.read_text()):
        path = IMAGES / f"{page['id']}.jpg"
        if not path.exists():
            path.write_bytes(get(page["image_url"]))
            time.sleep(1)


if __name__ == "__main__":
    main()
