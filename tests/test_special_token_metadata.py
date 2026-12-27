# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from types import SimpleNamespace

from tokenizers import Tokenizer as HfTokenizer
from tokenizers import models

from tensix_runner.generate import chat_prompt, stop_ids, template_bos, tokenizer


class Tokenizer:
    def token_to_id(self, token):
        return {"<s>": 1, "</s>": 2}.get(token)


def test_added_token_objects_in_tokenizer_config(tmp_path):
    (tmp_path / "tokenizer_config.json").write_text(
        '{"bos_token":{"content":"<s>"},"eos_token":{"content":"</s>"},'
        '"chat_template":"{{ bos_token }}{{ messages[0].content }}{{ eos_token }}"}'
    )
    export = SimpleNamespace(root=tmp_path, config={"eos_token_id": 4}, text_config={})
    tokenizer = Tokenizer()

    assert chat_prompt(export, [{"role": "user", "content": "hello"}]) == "<s>hello</s>"
    assert template_bos(export, tokenizer) == [1]
    assert stop_ids(export, tokenizer) == {2, 4}


def test_flung_restores_declared_text_markers_at_their_published_ids(tmp_path):
    raw = HfTokenizer(models.BPE({"a": 0}, []))
    raw.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "tokenizer_config.json").write_text(
        '{"added_tokens_decoder":{"2":{"content":"</think>"},"1":{"content":"<think>"}}}'
    )
    export = SimpleNamespace(root=tmp_path, model_type="flung")
    loaded = tokenizer(export)
    assert loaded.encode("<think>a</think>", add_special_tokens=False).ids == [1, 0, 2]
