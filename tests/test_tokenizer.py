import numpy as np
import pytest

from tinytransformer import CharTokenizer


def test_vocab_is_sorted_unique_characters():
    tokenizer = CharTokenizer.from_text("cabba")

    assert tokenizer.chars == ("a", "b", "c")
    assert tokenizer.vocab_size == 3


def test_encode_decode_round_trip():
    text = "hello world\n"
    tokenizer = CharTokenizer.from_text(text)

    ids = tokenizer.encode(text)

    assert ids == [tokenizer.encode(char)[0] for char in text]
    assert tokenizer.decode(ids) == text


def test_decode_accepts_numpy_integers():
    tokenizer = CharTokenizer.from_text("abc")

    assert tokenizer.decode(np.array([0, 1, 2])) == "abc"


def test_rejects_unknown_character():
    tokenizer = CharTokenizer.from_text("abc")

    with pytest.raises(ValueError, match="unknown character"):
        tokenizer.encode("abd")


def test_rejects_empty_text_and_empty_chars():
    with pytest.raises(ValueError):
        CharTokenizer.from_text("")
    with pytest.raises(ValueError):
        CharTokenizer([])


def test_rejects_multi_character_strings():
    with pytest.raises(ValueError, match="single characters"):
        CharTokenizer(["ab"])


def test_rejects_non_string_and_unhashable_chars():
    for chars in ([1], ["a", 1], [["a"]]):
        with pytest.raises(ValueError, match="single characters"):
            CharTokenizer(chars)


def test_decode_rejects_bad_ids():
    tokenizer = CharTokenizer.from_text("abc")

    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([0, 3])
    with pytest.raises(ValueError, match="out of range"):
        tokenizer.decode([-1])
    with pytest.raises(TypeError):
        tokenizer.decode([1.5])
    with pytest.raises(TypeError):
        tokenizer.decode([True])
