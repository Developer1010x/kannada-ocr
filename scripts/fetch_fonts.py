"""Download the fonts at pinned commits into fonts/ and record source, licence and SHA-256.

    uv run python scripts/fetch_fonts.py

Every font is under the SIL Open Font License 1.1; its OFL.txt is stored beside it.
"""

import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GF = "google/fonts", "ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9"

# (directory, split, scripts it is used for, file). Held-out fonts are never seen in training.
FONTS = [
    ("notosanskannada", "train", "kn", "NotoSansKannada[wdth,wght].ttf"),
    ("notoserifkannada", "train", "kn", "NotoSerifKannada[wght].ttf"),
    ("balootamma2", "train", "kn", "BalooTamma2[wght].ttf"),
    ("benne", "train", "kn", "Benne-Regular.ttf"),
    ("anekkannada", "train", "kn", "AnekKannada[wdth,wght].ttf"),
    ("akayakanadaka", "train", "kn", "AkayaKanadaka-Regular.ttf"),
    ("ebgaramond", "train", "en", "EBGaramond[wght].ttf"),
    ("crimsontext", "train", "en", "CrimsonText-Regular.ttf"),
    ("tirokannada", "heldout", "kn", "TiroKannada-Regular.ttf"),
    ("hubballi", "heldout", "kn", "Hubballi-Regular.ttf"),
    ("lora", "heldout", "en", "Lora[wght].ttf"),
]


def fetch(repo: str, commit: str, path: str) -> bytes:
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def main() -> None:
    repo, commit = GF
    manifest = []
    for name, split, script, file in FONTS:
        out = ROOT / "fonts" / name
        out.mkdir(parents=True, exist_ok=True)
        data = fetch(repo, commit, f"ofl/{name}/{file}")
        local = file.split("[")[0].removesuffix(".ttf") + ".ttf"
        (out / local).write_bytes(data)
        (out / "OFL.txt").write_bytes(fetch(repo, commit, f"ofl/{name}/OFL.txt"))
        manifest.append(
            {
                "path": f"{name}/{local}",
                "split": split,
                "script": script,
                "licence": "OFL-1.1",
                "source": f"https://github.com/{repo}/tree/{commit}/ofl/{name}",
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        print(name, len(data), flush=True)
    (ROOT / "fonts" / "fonts.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
