import itertools
import math

import numpy as np
import pytest

from kannada_ocr.decode import beam_search, greedy
from kannada_ocr.lm import CharLM
from kannada_ocr.text import ALPHABET, CHAR_TO_ID, NUM_CLASSES


def _logp(rows: list[dict[str, float]]) -> np.ndarray:
    """Rows of {character: probability}; "" is the blank; the rest of the mass is spread thinly."""
    p = np.full((len(rows), NUM_CLASSES), 1e-9)
    for t, row in enumerate(rows):
        for c, v in row.items():
            p[t, CHAR_TO_ID[c] if c else 0] = v
    return np.log(p / p.sum(1, keepdims=True))


def test_greedy_collapses_repeats_and_keeps_doubles_split_by_blank():
    rows = [{"l": 0.9}, {"l": 0.8}, {"": 0.9}, {"l": 0.9}, {"ಕ": 0.5, "": 0.4}]
    text, confidence = greedy(_logp(rows))
    assert text == "llಕ"
    assert 0 < confidence < 1
    assert greedy(_logp([{"": 1.0}] * 3)) == ("", 0.0)


def test_beam_sums_paths_where_greedy_takes_one():
    # the best single path is blank-blank (0.36), but "a" has 0.24 + 0.24 + 0.16 = 0.64
    logp = _logp([{"a": 0.4, "": 0.6}] * 2)
    assert greedy(logp)[0] == ""
    assert beam_search(logp) == "a"


def _exact(logp: np.ndarray, chars: str) -> str:
    """Most probable text by enumerating every path over `chars` and blank."""
    ids = [0] + [CHAR_TO_ID[c] for c in chars]
    totals: dict[str, float] = {}
    for path in itertools.product(ids, repeat=len(logp)):
        text = "".join(ALPHABET[k - 1] for k, _ in itertools.groupby(path) if k)
        totals[text] = totals.get(text, 0.0) + math.exp(sum(logp[t, k] for t, k in enumerate(path)))
    return max(totals, key=totals.get)


@pytest.mark.parametrize("seed", range(8))
def test_wide_beam_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    rows = [dict(zip(["", "a", "ಕ"], rng.dirichlet([1, 1, 1]), strict=True)) for _ in range(6)]
    logp = _logp(rows)
    assert beam_search(logp, width=200, prune=-15) == _exact(logp, "aಕ")


def test_lm_probabilities_sum_to_one_and_prefer_seen_text():
    lm = CharLM.train(["ಕನ್ನಡ ನಾಡು", "ಕನ್ನಡ ನುಡಿ"] * 5, order=4, vocab=len(ALPHABET))
    for prefix in ("", "ಕನ್", "zzz"):
        assert sum(math.exp(lm.score(prefix, c)) for c in ALPHABET) == pytest.approx(1, abs=1e-6)
    assert lm.score("ಕನ್", "ನ") > lm.score("ಕನ್", "ಮ")


def test_lm_round_trips_and_settles_an_ambiguous_character(tmp_path):
    lm = CharLM.train(["ಕನ್ನಡ ನಾಡು"] * 20, order=5, vocab=len(ALPHABET))
    lm.save(tmp_path / "lm.gz")
    lm = CharLM.load(tmp_path / "lm.gz")
    rows = [{"ಕ": 0.9}, {"ನ": 0.9}, {"್": 0.9}, {"": 0.9}, {"ನ": 0.45, "ಸ": 0.5}, {"ಡ": 0.9}]
    logp = _logp(rows)
    assert greedy(logp)[0] == "ಕನ್ಸಡ"
    assert beam_search(logp, lm, alpha=0.5, beta=1.0) == "ಕನ್ನಡ"
