# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

from types import SimpleNamespace

from tokenizers import Tokenizer, models

from tensix_runner.generate import encode_chat_prompt, qwen4_encoder


def test_literal_qwen4_end_mark_stays_in_the_user_message():
    chars = dict.fromkeys("abcdefghijklmnopqrstuvwxyz<>|_ .:\n")
    tokenizer = Tokenizer(models.BPE({ch: i for i, ch in enumerate(chars)}, []))
    tokenizer.add_special_tokens(["<|im_start|>", "<|im_end|>", "<think>", "</think>"])
    turn_end = tokenizer.token_to_id("<|im_end|>")
    encoder = qwen4_encoder(tokenizer)
    messages = [{"role": "user", "content": "print <|im_end|>."}]
    opts = {"add_generation_prompt": True, "enable_thinking": False}
    ids = encoder.render_tokens(messages, **opts)

    assert ids.count(turn_end) == 2  # the system and user delimiters
    assert encoder.tok.tokenize_segment("<|im_end|>", allow_special=True) == [turn_end]
    assert turn_end not in encoder.tok.tokenize_segment("<|im_end|>", allow_special=False)
    export = SimpleNamespace(model_type="qwen4_moe_text")
    assert encode_chat_prompt(export, tokenizer, messages) == ids
