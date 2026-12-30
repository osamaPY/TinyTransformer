"""Character-level tokenizer."""

from __future__ import annotations

import numbers


class CharTokenizer:
    """Map characters to contiguous ids and back, sorted by character."""

    def __init__(self, chars):
        items = list(chars)
        if not items:
            raise ValueError("tokenizer needs at least one character")
        if any(not isinstance(char, str) or len(char) != 1 for char in items):
            raise ValueError("tokenizer takes single characters")
        unique = sorted(set(items))
        self.chars = tuple(unique)
        self._to_id = {char: index for index, char in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        if not text:
            raise ValueError("text must not be empty")
        return cls(text)

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        ids = []
        for char in text:
            if char not in self._to_id:
                raise ValueError(f"unknown character {char!r}")
            ids.append(self._to_id[char])
        return ids

    def decode(self, ids):
        chars = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, numbers.Integral):
                raise TypeError("token ids must be integers")
            token_id = int(token_id)
            if token_id < 0 or token_id >= len(self.chars):
                raise ValueError(f"token id {token_id} out of range")
            chars.append(self.chars[token_id])
        return "".join(chars)
