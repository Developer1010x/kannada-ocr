"""Turn Wikipedia dumps into line-length training and test text with no overlap.

    uv run python scripts/build_corpus.py

Reads the start of the Kannada and Simple English Wikipedia dumps saved by scripts/fetch_data.py.
Text: CC BY-SA 4.0.

Split rule: whole articles go to train, val or test by a hash of their title, then any val/test line
is dropped if any 5-word sequence in it occurs in the training text (or, for val, in the test text).
Boilerplate repeats across Wikipedia articles, so splitting by article alone would leak.
"""

import argparse
import bz2
import hashlib
import html
import random
import re
from collections.abc import Iterator
from pathlib import Path

from kannada_ocr.text import aksharas, is_encodable, is_kannada, normalise

ROOT = Path(__file__).resolve().parent.parent
NGRAM = 5
# compressed bytes read from each dump, so that a longer download gives the same corpus
SOURCES = {"kn": ("knwiki", 10_000_000), "en": ("simplewiki", 20_000_000)}


def pages(path: Path, max_bytes: int) -> Iterator[tuple[str, str]]:
    """(title, wikitext) of main-namespace pages. The XML is scanned with regexes on purpose: no
    entity expansion happens, so a hostile dump cannot trigger an XML bomb."""
    decoder, buf = bz2.BZ2Decompressor(), b""
    with open(path, "rb") as f:
        while chunk := f.read(min(1 << 20, max_bytes - f.tell())):
            while chunk:
                buf += decoder.decompress(chunk)
                chunk = decoder.unused_data if decoder.eof else b""
                if decoder.eof:
                    decoder = bz2.BZ2Decompressor()
            *done, buf = buf.split(b"</page>")
            for raw in done:
                page = raw.decode("utf-8", "replace")
                title = re.search(r"<title>(.*?)</title>", page)
                body = re.search(r"<text[^>]*>(.*?)</text>", page, re.DOTALL)
                if title and body and "<ns>0</ns>" in page:
                    yield html.unescape(title[1]), html.unescape(body[1])


def strip_markup(t: str) -> str:
    t = re.sub(
        r"<!--.*?-->|<ref[^>/]*/>|<ref.*?</ref>|<(math|gallery|table|code).*?</\1>", " ", t, flags=re.S
    )
    for _ in range(6):  # innermost templates and tables first
        t, n = re.subn(r"\{\{[^{}]*\}\}|\{\|[^{}]*?\|\}", " ", t)
        if not n:
            break
    t = re.sub(r"\[\[[^\[\]|]*:[^\[\]]*\]\]", " ", t)  # files, categories, interwiki
    t = re.sub(r"\[\[(?:[^\[\]|]*\|)?([^\[\]|]*)\]\]", r"\1", t)
    t = re.sub(r"\[https?://\S+\s*([^\]]*)\]|https?://\S+", r"\1", t)
    t = re.sub(r"<[^>]+>|'{2,}|__\w+__", "", t)
    return t


def paragraphs(wikitext: str) -> Iterator[str]:
    for line in strip_markup(wikitext).split("\n"):
        line = line.strip()
        if line and line[0] not in "=*#|!:;{}<" and "{{" not in line and "|" not in line:
            text = normalise(line)
            if len(text) >= 20:
                yield text


def split_of(title: str) -> str:
    h = int(hashlib.sha256(title.encode()).hexdigest(), 16) % 100
    return "test" if h < 4 else "val" if h < 6 else "train"


def shingles(words: list[str]) -> set[int]:
    return {hash(tuple(words[i : i + NGRAM])) for i in range(len(words) - NGRAM + 1)}


def plausible(line: str, script: str) -> bool:
    if not is_encodable(line):
        return False
    letters = [c for c in line if c.isalpha() or is_kannada(c)]
    share = sum(map(is_kannada, letters)) / max(1, len(letters))
    if (share < 0.5) if script == "kn" else (share > 0):
        return False
    # a vowel sign or virama with nothing to attach to is a typing error in the source
    return not any("\u0cbe" <= a[0] <= "\u0ccd" or a[0] in "\u0c82\u0c83" for a in aksharas(line))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-paragraphs", type=int, default=60_000, help="per language")
    ap.add_argument("--eval-lines", type=int, default=1000, help="per language, for val and for test")
    args = ap.parse_args()
    out = ROOT / "data" / "text"
    out.mkdir(parents=True, exist_ok=True)
    for script, (folder, max_bytes) in SOURCES.items():
        path = next((ROOT / "data" / "raw" / folder).glob("*.bz2"))
        found: dict[str, list[str]] = {"train": [], "val": [], "test": []}
        for title, body in pages(path, max_bytes):
            found[split_of(title)] += [p for p in paragraphs(body) if plausible(p, script)]
        rng = random.Random(0)
        train = list(dict.fromkeys(found["train"]))
        rng.shuffle(train)
        train = train[: args.train_paragraphs]
        seen = set().union(*(shingles(p.split()) for p in train))
        (out / f"train.{script}.txt").write_text("\n".join(train) + "\n")
        print(script, "train paragraphs", len(train), "words", sum(len(p.split()) for p in train))
        for split in ("test", "val"):
            lines = {}
            for p in found[split]:
                words = p.split()
                while words:
                    n = rng.randint(5, 9)
                    chunk, words = words[:n], words[n:]
                    line = " ".join(chunk)
                    if len(chunk) >= NGRAM and len(line) <= 90 and not shingles(chunk) & seen:
                        lines[line] = None
            picked = rng.sample(list(lines), min(args.eval_lines, len(lines)))
            seen |= set().union(*(shingles(line.split()) for line in picked))  # val avoids test too
            (out / f"{split}.{script}.txt").write_text("\n".join(picked) + "\n")
            print(script, split, "candidates", len(lines), "kept", len(picked))


if __name__ == "__main__":
    main()
