# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from types import SimpleNamespace

from tensix_runner.generate import chat_prompt, stop_ids, template_bos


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
