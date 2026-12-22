"""Command line: ocr image.png [--json] [--decoder beam|greedy] [--word]"""

from __future__ import annotations

import argparse
import json
import sys

from .engine import Recogniser
from .imaging import ImageRejected, load_gray


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ocr", description="Read printed Kannada and English from an image.")
    ap.add_argument("image")
    ap.add_argument("--json", action="store_true", help="line boxes and confidences as JSON")
    ap.add_argument("--decoder", choices=("beam", "greedy"), default="beam")
    ap.add_argument("--line", action="store_true", help="the image is a single line or word: skip layout")
    args = ap.parse_args(argv)
    try:
        gray = load_gray(args.image)
    except (ImageRejected, OSError) as e:
        print(f"ocr: {args.image}: {e}", file=sys.stderr)
        return 1
    recogniser = Recogniser(decoder=args.decoder)
    if args.line:
        text, confidence = recogniser.read(gray)
        result = {"text": text, "confidence": round(confidence, 4)}
    else:
        result = recogniser.read_page(gray).to_dict()
    print(json.dumps(result, ensure_ascii=False, indent=2) if args.json else result["text"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
