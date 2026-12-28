# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host tests for Cohere-Transcribe-2.0, GR00T-Eagle, Kandinsky-ImageSR-2.0, and LemonDecider-4B."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensix_runner.models import (
    FAMILIES,
    check_modes,
    gr00t_eagle,
    kandinsky_sr2,
    lemondecider,
)
from tensix_runner.models import cohere_transcribe_v2 as ct2


def test_families_and_mode_guards():
    assert FAMILIES["cohere_asr_v2"] == "cohere_transcribe_v2"
    assert FAMILIES["cohere_transcribe_v2"] == "cohere_transcribe_v2"
    for mt in (
        "Gr00tN1d6",
        "gr00t_n1_6",
        "Gr00tN1d5",
        "gr00t_n1_5",
        "GR00T_N1",
        "Gr00tN1",
        "gr00t_n1",
    ):
        assert FAMILIES[mt] == "gr00t_eagle"
    assert FAMILIES["kandinsky_sr2"] == "kandinsky_sr2"
    assert FAMILIES["kandinsky_imagesr_2"] == "kandinsky_sr2"
    assert FAMILIES["lemondecider"] == "lemondecider"
    assert FAMILIES["lemon_decider"] == "lemondecider"

    # Cohere v2 and GR00T Eagle support trace (via SingleBucketTrace / DiT trace) but refuse speculative
    for mt in ("cohere_asr_v2", "Gr00tN1d6", "Gr00tN1d5", "GR00T_N1"):
        check_modes(SimpleNamespace(model_type=mt), trace=True, speculative=False)
        with pytest.raises(NotImplementedError):
            check_modes(SimpleNamespace(model_type=mt), trace=False, speculative=True)

    # Kandinsky-ImageSR-2.0 and LemonDecider refuse trace/speculative CLI modes
    for mt in ("kandinsky_sr2", "lemondecider"):
        for kw in ({"trace": True}, {"speculative": True}):
            with pytest.raises(NotImplementedError):
                check_modes(SimpleNamespace(model_type=mt), **kw)


def test_cohere_transcribe_v2_config_and_helpers():
    cfg = ct2.CohereV2Config.from_dict(
        {
            "encoder_config": {
                "hidden_size": 512,
                "num_attention_heads": 8,
                "intermediate_size": 2048,
                "num_hidden_layers": 24,
                "conv_kernel_size": 9,
                "rms_norm_eps": 2.44140625e-10,
                "rope_parameters": {"rope_theta": 10000.0},
            },
            "decoder_config": {
                "hidden_size": 512,
                "num_attention_heads": 8,
                "num_key_value_heads": 4,
                "intermediate_size": 2048,
                "num_hidden_layers": 4,
                "vocab_size": 16384,
            },
            "alignment_head_config": {
                "word_timestamp_layer": 20,
                "vocab_size": 64,
                "word_boundary_layer": 22,
                "hidden_size": 128,
                "kernel_size": 5,
                "word_boundary_dilations": [1, 2],
            },
        }
    )
    assert cfg.d == 512 and cfg.dk == 64 and cfg.ddk == 64
    assert cfg.has_align and cfg.bnd_dilations == (1, 2)

    assert ct2.bucket_of(16000) == 32
    assert ct2.bucket_of(16000 * 6) == 96
    assert ct2.bucket_of(16000 * 40) == 512

    rows = ct2.rows_of(torch.ones(400), 32)
    assert rows.shape == (8 * 32 + 3, ct2.HOP)
    assert float(rows[:2].abs().max()) == 0.0
    assert float(rows[2, 0]) == 1.0

    dft = ct2.dft_matrix()
    assert dft.shape == (1280, 2 * ct2.NB)
    mel = ct2.mel_matrix()
    assert mel.shape == (ct2.NB, ct2.NMEL)
    assert float(mel.min()) >= 0.0 and float(mel.sum()) > 0.0

    perm = ct2.neox_to_llama_perm(8)
    assert perm.tolist() == [0, 4, 1, 5, 2, 6, 3, 7]
    cos, sin = ct2.llama_rope_cos_sin(16, 64)
    assert cos.shape == (16, 64) and sin.shape == (16, 64)
    assert torch.allclose(cos[0], torch.ones(64))
    assert torch.allclose(sin[0], torch.zeros(64))

    shift = ct2.shift_matrix(32, kconv=9)
    assert shift.shape == (32, 9 * 32)
    assert float(shift[16].sum()) == 9.0
    assert float(shift[0].sum()) == 5.0


def test_cohere_v2_timestamps_prompt_and_single_bucket_lifecycle():
    logits = torch.full((20, 2), -5.0)
    logits[2, 0] = 5.0
    logits[5, 1] = 5.0
    logits[10, 0] = 5.0
    logits[12, 1] = 5.0
    spans = ct2.extract_word_timestamps_10ms(logits, 15)
    assert spans == [(0.02, 0.06), (0.1, 0.13)]

    vocab = {
        "<|startoftranscript|>": 2,
        "<|autolang|>": 10,
        "<|en|>": 11,
        "<|verbatim|>": 20,
        "<|clean|>": 21,
        "<|transcribe|>": 30,
    }
    assert ct2.build_prompt_ids(vocab, language="auto", mode="verbatim") == [2, 10, 20, 30]
    assert ct2.build_prompt_ids(vocab, language="en", mode="clean") == [2, 11, 21, 30]

    v2_vocab = {
        "\u2581": 13764,
        "<|startofcontext|>": 7,
        "<|startoftranscript|>": 4,
        "<|pnc|>": 5,
        "<|verbatim|>": 221,
        "<|clean|>": 222,
        "<|unklang|>": 21,
        "<|en|>": 62,
        "<|ko|>": 110,
    }
    assert ct2.build_prompt_ids(v2_vocab, language="en", mode="verbatim") == [
        13764,
        7,
        4,
        5,
        221,
        62,
    ]
    assert ct2.build_prompt_ids(v2_vocab, language="auto", mode="clean") == [
        13764,
        7,
        4,
        5,
        222,
        21,
    ]
    assert hasattr(ct2.CohereTranscribeV2, "subsample")

    freed = []
    fake_model = SimpleNamespace(
        ttnn=SimpleNamespace(deallocate=lambda t: freed.append(t)),
        device="fake",
    )
    sbt = ct2.SingleBucketTrace(fake_model, 32, capture=False)
    calls = []
    sbt.bind(lambda: calls.append("ran") or "out", "buf_a", "buf_b")
    assert sbt.run() == "out"
    assert calls == ["ran"]
    sbt.release()
    assert freed == ["buf_a", "buf_b"]


def test_cohere_v2_transcribe_splits_at_the_quietest_place(tmp_path):
    rate = 16000
    audio = np.ones((70 * rate, 2), np.float32) * 0.5
    audio[27 * rate : 27 * rate + 1600] = 0.0
    parts = ct2.split_audio(audio.mean(-1))
    assert len(parts[0]) == 27 * rate + 800
    assert sum(map(len, parts)) == 70 * rate and max(map(len, parts)) <= 30 * rate
    assert ct2.split_audio(np.zeros(100, np.float32)) == []

    seen, shown = [], []
    vocab = {"\u2581": 13764, "<|startofcontext|>": 7, "<|startoftranscript|>": 4}
    vocab |= {"<|pnc|>": 5, "<|verbatim|>": 221, "<|unklang|>": 21, "<|ko|>": 110}
    tok = SimpleNamespace(
        get_vocab=lambda: vocab, decode=lambda ids, skip_special_tokens: f" part\n{ids[0]} "
    )

    class Model:
        def transcribe_ids(self, part, prompt, *, check_canceled=None):
            seen.append((len(part), prompt[-1]))
            return [len(seen)]

    args = ("x.wav", "ko", lambda: (Model(), tok), shown.append)
    assert ct2.transcribe(*args, read_audio=lambda path: (audio, rate)) == 70
    assert shown == ["part 1", "part 2", "part 3"] and {p for _, p in seen} == {110}
    with pytest.raises(ValueError, match="--language"):
        ct2.transcribe("x.wav", "xx", None, None)


def test_gr00t_eagle_specs_and_head_padding():
    for variant in ("n1.6-3b", "n1.5-3b", "n1-2b"):
        spec = gr00t_eagle.VARIANT_SPECS[variant]
        assert spec.vis_head_dim == 72 and spec.vis_head_dim_pad == 96
        assert spec.dit_head_dim == 48 and spec.dit_head_dim_pad == 64
        assert spec.sa_pad % 32 == 0

    assert gr00t_eagle.resolve_spec({"model_type": "Gr00tN1d6"}).variant == "n1.6-3b"
    assert gr00t_eagle.resolve_spec({"model_type": "Gr00tN1d5"}).variant == "n1.5-3b"
    assert gr00t_eagle.resolve_spec({"model_type": "GR00T_N1"}).variant == "n1-2b"

    tiny = gr00t_eagle.resolve_spec(
        {
            "model_type": "Gr00tN1d6",
            "eagle_overrides": {
                "dit_layers": 2,
                "dit_hidden": 96,
                "dit_heads": 2,
                "dit_head_dim": 48,
            },
        }
    )
    assert tiny.dit_layers == 2 and tiny.dit_head_dim_pad == 64

    with pytest.raises(ValueError):
        gr00t_eagle.resolve_spec({"model_type": "unknown"})

    t_emb = gr00t_eagle.sinusoidal_timestep_embedding(0.25, dim=64)
    assert t_emb.shape == (1, 1, 64) and torch.isfinite(t_emb).all()

    # Zero-padding head_dim 48 -> 64 preserves exact dot products and output projections
    w_q = torch.randn(2 * 48, 32)
    w_o = torch.randn(32, 2 * 48)
    x = torch.randn(4, 32)
    q_ref = (x @ w_q.t()).reshape(4, 2, 48)
    q_pad = (x @ gr00t_eagle.pad_head_out_weight(w_q, 2, 48, 64).t()).reshape(4, 2, 64)
    assert torch.allclose(q_pad[..., :48], q_ref)
    assert float(q_pad[..., 48:].abs().max()) == 0.0
    o_ref = q_ref.reshape(4, 96) @ w_o.t()
    o_pad = q_pad.reshape(4, 128) @ gr00t_eagle.pad_head_in_weight(w_o, 2, 48, 64).t()
    assert torch.allclose(o_pad, o_ref, atol=1e-5)


def test_kandinsky_sr2_config_rope_and_output_perm():
    cfg = kandinsky_sr2.KandinskySR2Config.from_dict(
        {
            "model_dim": 256,
            "ff_dim": 512,
            "num_visual_blocks": 4,
            "axes_dims": [16, 24, 24],
            "baked_timesteps": [0.05, 0.15, 0.244],
            "patch_size": [1, 2, 2],
            "in_visual_dim": 16,
        }
    )
    assert cfg.head_dim == 64 and cfg.num_heads == 4 and cfg.patch_size == 2 and cfg.patch_dim == 64

    with pytest.raises(ValueError):
        kandinsky_sr2.KandinskySR2Config.from_dict(
            {
                "model_dim": 100,
                "ff_dim": 128,
                "num_visual_blocks": 1,
                "axes_dims": [16, 24, 24],
                "baked_timesteps": [0.05],
            }
        )

    cos, sin = kandinsky_sr2.build_rope_3d_cos_sin(4, 8, axes_dims=(16, 24, 24))
    assert cos.shape == (1, 1, 32, 64) and sin.shape == (1, 1, 32, 64)
    assert torch.allclose(cos[..., :16], torch.ones(1, 1, 32, 16))
    assert torch.allclose(sin[..., :16], torch.zeros(1, 1, 32, 16))

    perm = kandinsky_sr2.out_layer_cphw_to_phwc_perm(patch=2, latent_c=16)
    assert perm.shape == (64,) and sorted(perm.tolist()) == list(range(64))
    # Verify (C, ph, pw) -> (ph, pw, C) reshape equivalence
    src = torch.arange(64).reshape(16, 2, 2)
    expected = src.permute(1, 2, 0).reshape(64)
    assert torch.equal(src.reshape(64)[perm], expected)

    assert kandinsky_sr2.resolve_timestep("x1") == pytest.approx(0.05)
    assert kandinsky_sr2.resolve_timestep("x2") == pytest.approx(0.15)
    assert kandinsky_sr2.resolve_timestep("x4") == pytest.approx(0.244)
    with pytest.raises(ValueError):
        kandinsky_sr2.resolve_timestep("x8")


def test_lemondecider_config_rope_and_option_masking():
    cfg = lemondecider.LemonDeciderConfig.from_dict(
        {
            "max_options": 255,
            "temperature": 1.0,
            "text_config": {
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "intermediate_size": 512,
                "vocab_size": 1024,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "partial_rotary_factor": 0.5,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 32,
                "linear_value_head_dim": 32,
            },
        }
    )
    assert cfg.readout_pad == 256
    assert cfg.rotary_dim == 32
    assert cfg.layer_types == (
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    )
    assert cfg.gdn_qkv_dim == 2 * 64 + 128

    assert lemondecider.pad_to_tile(1) == 32
    assert lemondecider.pad_to_tile(33) == 64

    cos, sin = lemondecider.build_split_half_rope(32, rotary_dim=32)
    assert cos.shape == (1, 1, 32, 32) and sin.shape == (1, 1, 32, 32)
    assert cos.dtype == torch.bfloat16 and sin.dtype == torch.bfloat16

    masked, probs, best = lemondecider.mask_option_logits([0.2, 2.5, -1.0, 99.0], option_count=3)
    assert best == 1
    assert masked[3] == pytest.approx(-1e9)
    assert probs.shape == (3,)
    assert float(probs.sum()) == pytest.approx(1.0, abs=1e-5)

    with pytest.raises(ValueError):
        lemondecider.mask_option_logits([0.1, 0.2], option_count=0)
