import unicodedata

from kannada_ocr.text import (
    ALPHABET,
    CHAR_TO_ID,
    NUM_CLASSES,
    aksharas,
    encode,
    for_scoring,
    is_encodable,
    normalise,
)


def test_two_part_vowel_signs_get_one_spelling():
    assert normalise("ಕ\u0cc6\u0cc2") == "ಕ\u0cca"  # ಕೊ
    assert normalise("ಕ\u0cc6\u0cc2\u0cd5") == "ಕ\u0ccb"  # ಕೋ
    assert normalise("ಕ\u0cbf\u0cd5") == "ಕ\u0cc0"  # ಕೀ
    assert unicodedata.is_normalized("NFC", normalise("ಕ\u0cc6\u0cd6"))


def test_joiners_survive_only_where_they_change_the_shape():
    assert normalise("ಎಮ್\u200cಎನ್") == "ಎಮ್ಎನ್"  # before a vowel letter: no effect
    assert normalise("ಸ್ಟ್ರೀಟ್\u200cನಲ್ಲಿ") == "ಸ್ಟ್ರೀಟ್\u200cನಲ್ಲಿ"  # keeps the virama visible
    assert normalise("ಕನ್ನಡ\u200c ") == "ಕನ್ನಡ"
    assert for_scoring("ಸ್ಟ್ರೀಟ್\u200cನಲ್ಲಿ") == "ಸ್ಟ್ರೀಟ್ನಲ್ಲಿ"


def test_aksharas_keep_conjuncts_and_signs_together():
    assert aksharas("ಕ್ಷ") == ["ಕ್ಷ"]
    assert aksharas("ರಾಷ್ಟ್ರೀಯ") == ["ರಾ", "ಷ್ಟ್ರೀ", "ಯ"]
    assert aksharas("ಸಂಸ್ಕೃತ") == ["ಸಂ", "ಸ್ಕೃ", "ತ"]
    assert aksharas("ಅಂತಃ") == ["ಅಂ", "ತಃ"]
    assert aksharas("ಮನ್") == ["ಮ", "ನ್"]
    assert aksharas("ಟ್\u200cನ") == ["ಟ್\u200c", "ನ"]  # ZWNJ blocks the conjunct
    assert aksharas("ab ೧") == ["a", "b", " ", "೧"]


def test_aksharas_lose_nothing():
    text = "ಾಕ್ಷ್ಮಿ, ಶ್ರೀ abc ೧೨ \u0ccd ಃ é"
    assert "".join(aksharas(text)) == text


def test_alphabet_is_unique_and_encodes_kannada():
    assert len(set(ALPHABET)) == len(ALPHABET) == NUM_CLASSES - 1
    assert 0 not in CHAR_TO_ID.values()  # class 0 is the CTC blank
    text = normalise("ಜ್ಞಾನಪೀಠ ಪ್ರಶಸ್ತಿ ೧೯೬೭ (Jnanpith)")
    assert "".join(ALPHABET[i - 1] for i in encode(text)) == text
    assert not is_encodable("漢")
