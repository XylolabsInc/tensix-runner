# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The tokenizers API the runner calls: a saved tokenizer.json loads through generate.tokenizer and
round-trips text through encode, decode and token_to_id (tokenizers 1.0 removes all three)."""

from types import SimpleNamespace

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from tensix_runner import generate


def test_tokenizer_round_trip(tmp_path):
    vocab = {"<unk>": 0, "<bos>": 1, "hello": 2, "tensix": 3, "world": 4}
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))

    loaded = generate.tokenizer(SimpleNamespace(root=tmp_path))
    ids = loaded.encode("hello tensix world", add_special_tokens=False).ids
    assert ids == [2, 3, 4]
    assert loaded.decode(ids) == "hello tensix world"
    assert loaded.token_to_id("<bos>") == 1


def test_saved_truncation_and_padding_are_off(tmp_path):
    saved = Tokenizer(WordLevel({"[UNK]": 0, "a": 1}, unk_token="[UNK]"))
    saved.pre_tokenizer = Whitespace()
    saved.enable_truncation(max_length=4)
    saved.enable_padding(length=16)
    saved.save(str(tmp_path / "tokenizer.json"))
    loaded = generate.tokenizer(SimpleNamespace(root=tmp_path))
    assert loaded.encode("a " * 9).ids == [1] * 9
