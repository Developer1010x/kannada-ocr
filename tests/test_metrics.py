import pytest

from kannada_ocr.metrics import align, edit_distance, error_rates


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == edit_distance("abc", "") == 3
    assert edit_distance(["a", "b"], ["a", "b"]) == 0


def test_akshara_rate_is_stricter_than_code_point_rate():
    # one wrong vowel sign: 1 of 6 code points, but 1 of 2 aksharas
    r = error_rates([("ಷ್ಟಿಕಿ", "ಷ್ಟೀಕಿ")])
    assert r["cer"] == pytest.approx(1 / 6)
    assert r["akshara_cer"] == pytest.approx(1 / 2)
    assert r["wer"] == 1 and r["exact"] == 0


def test_rates_are_pooled_over_the_corpus_not_averaged():
    r = error_rates([("a", "b"), ("abcdefghi", "abcdefghi")])
    assert r["cer"] == pytest.approx(1 / 10)
    assert r["exact"] == 0.5 and r["n"] == 2


def test_equivalent_spellings_are_not_errors():
    assert error_rates([("ಕ\u0cca", "ಕ\u0cc6\u0cc2")])["cer"] == 0


def test_align():
    assert align("abc", "axcd") == [("a", "a"), ("b", "x"), ("c", "c"), (None, "d")]
    assert align("ab", "b") == [("a", None), ("b", "b")]
