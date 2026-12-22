from pathlib import Path

import pytest

TEXT = Path(__file__).resolve().parent.parent / "data" / "text"


def _lines(name: str) -> list[str]:
    return (TEXT / name).read_text().splitlines()


def _fivegrams(line: str) -> set[tuple[str, ...]]:
    w = line.split()
    return {tuple(w[i : i + 5]) for i in range(len(w) - 4)}


@pytest.mark.parametrize("script", ["kn", "en"])
def test_val_and_test_text_do_not_overlap(script):
    val, test = _lines(f"val.{script}.txt"), _lines(f"test.{script}.txt")
    assert len(val) == len(test) == 1000
    assert not set().union(*map(_fivegrams, val)) & set().union(*map(_fivegrams, test))


@pytest.mark.parametrize("script", ["kn", "en"])
def test_no_five_word_sequence_is_shared_with_training(script):
    path = TEXT / f"train.{script}.txt"
    if not path.exists():
        pytest.skip("training text not built: run scripts/fetch_data.py and scripts/build_corpus.py")
    held = set().union(*map(_fivegrams, _lines(f"val.{script}.txt") + _lines(f"test.{script}.txt")))
    assert held
    for line in _lines(path.name):
        assert not _fivegrams(line) & held
