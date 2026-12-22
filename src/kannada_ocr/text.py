"""Unicode handling: normalisation, aksharas (Kannada grapheme clusters) and the output alphabet.

Python has no akshara segmenter, and the usual substitute, UAX #29 extended grapheme clusters
(`\\X`), is wrong for Kannada: its conjunct rule (GB9c) lists the scripts it applies to and Kannada is
not one of them, so it cuts "ಕ್ಷ" into "ಕ್" + "ಷ". The segmenter here follows the orthographic
syllable structure instead: consonants joined by viramas, then vowel signs, then modifiers.
"""

from __future__ import annotations

import re
import unicodedata

VIRAMA = "\u0ccd"
NUKTA = "\u0cbc"
ZWNJ = "\u200c"
ZWJ = "\u200d"

_CONSONANT = "[\u0c95-\u0cb9\u0cdd\u0cde]"
_VOWEL_SIGN = "[\u0cbe-\u0ccc\u0cd5\u0cd6\u0ce2\u0ce3]"
_MODIFIER = "[\u0c81-\u0c83]"

_AKSHARA = re.compile(
    # consonant (+ nukta), any number of virama-joined consonants, then a final virama or vowel signs
    f"{_CONSONANT}{NUKTA}?(?:{VIRAMA}{ZWJ}?{_CONSONANT}{NUKTA}?)*"
    f"(?:{VIRAMA}[{ZWNJ}{ZWJ}]?|{_VOWEL_SIGN}*){_MODIFIER}*"
    # anything else: one character plus combining marks attached to it
    f"|.[\u0300-\u036f{NUKTA}{VIRAMA}\u0cbe-\u0ccc\u0cd5\u0cd6\u0ce2\u0ce3\u0c81-\u0c83{ZWNJ}{ZWJ}]*",
    re.DOTALL,
)

_PUNCT_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00a0": " ",
        "\u0965": "\u0964\u0964",
        "\u2026": "...",
    }
)

_KANNADA = (
    [chr(c) for c in range(0x0C82, 0x0C84)]
    + [chr(c) for c in range(0x0C85, 0x0CBA) if unicodedata.category(chr(c)) != "Cn"]
    + [chr(c) for c in range(0x0CBD, 0x0CCE) if unicodedata.category(chr(c)) != "Cn"]
    + ["\u0cde"]  # the obsolete letter "\u0cde", still found in books that quote old Kannada
    + [chr(c) for c in range(0x0CE6, 0x0CF0)]
)
_ASCII = [chr(c) for c in range(0x20, 0x7F)]

# Index 0 is the CTC blank; character i of ALPHABET has class id i + 1.
ALPHABET: str = "".join(_ASCII + _KANNADA + ["\u0964", ZWNJ])
CHAR_TO_ID = {c: i + 1 for i, c in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1


def normalise(text: str) -> str:
    """Canonical form used for labels, for output and for scoring.

    NFC gives each two-part vowel sign one spelling (0CC6 + 0CC2 -> 0CCA). Curly quotes and long
    dashes are folded to ASCII. ZWJ is dropped, and ZWNJ is kept only where it changes the printed
    shape, i.e. between a virama and a consonant.
    """
    text = unicodedata.normalize("NFC", text).translate(_PUNCT_MAP).replace(ZWJ, "")
    text = re.sub(f"(?<!{VIRAMA}){ZWNJ}|{ZWNJ}(?!{_CONSONANT})", "", text)
    return re.sub(r"\s+", " ", text).strip()


def for_scoring(text: str) -> str:
    """`normalise`, minus every ZWNJ: whether transcribers type it is a convention, not a glyph."""
    return normalise(text).replace(ZWNJ, "")


def aksharas(text: str) -> list[str]:
    """Split text into aksharas; characters outside Kannada come out one by one."""
    return _AKSHARA.findall(text)


def encode(text: str) -> list[int]:
    """Class ids for already normalised text. Raises KeyError on a character outside the alphabet."""
    return [CHAR_TO_ID[c] for c in text]


def is_encodable(text: str) -> bool:
    return all(c in CHAR_TO_ID for c in text)


def is_kannada(ch: str) -> bool:
    return "\u0c80" <= ch <= "\u0cff"
