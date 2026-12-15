# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Granite Speech's config, export layout, formats, prompt and windows, and its packed weights."""

import json
from argparse import Namespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import cli
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.generate import sampling_options
from tensix_runner.granite_speech_reference import _cut, _state_name
from tensix_runner.models import FAMILIES, check_modes
from tensix_runner.models import granite_speech as gs

TEXT = {
    "architectures": ["GraniteForCausalLM"],
    "model_type": "granite",
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 2,
    "vocab_size": 70,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 10000, "rope_type": "default"},
    "max_position_embeddings": 256,
    "embedding_multiplier": 12.0,
    "residual_multiplier": 0.22,
    "attention_multiplier": 0.0078125,
    "logits_scaling": 8.0,
    "eos_token_id": 3,
    "tie_word_embeddings": False,
}
CONFIG = {
    "architectures": ["GraniteSpeechForConditionalGeneration"],
    "model_type": "granite_speech",
    "audio_token_index": 69,
    "downsample_rate": 5,
    "window_size": 15,
    "has_lora_adapter": False,
    "encoder_config": {
        "model_type": "granite_speech_encoder",
        "input_dim": 160,
        "hidden_dim": 64,
        "num_heads": 2,
        "dim_head": 32,
        "feedforward_mult": 4,
        "conv_kernel_size": 15,
        "conv_expansion_factor": 2,
        "context_size": 200,
        "max_pos_emb": 512,
        "num_layers": 2,
        "output_dim": 20,
    },
    "projector_config": {
        "model_type": "blip_2_qformer",
        "hidden_act": "gelu",
        "hidden_size": 64,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 128,
        "cross_attention_frequency": 1,
        "encoder_hidden_size": 64,
        "use_qformer_text_input": False,
        "layer_norm_eps": 1e-12,
    },
    "text_config": TEXT,
}
PREPROCESSOR = {
    "feature_extractor_type": "GraniteSpeechFeatureExtractor",
    "melspec_kwargs": gs.MELSPEC,
}


def _tensors(lm="language_model.model.", audio="", head="language_model.lm_head.weight"):
    """A random checkpoint in the upstream (default) or transformers 5 names; the head and the
    CTC matrices are zero-padded to whole tiles as the Tensix export stores them."""
    g = torch.Generator().manual_seed(0)

    def r(*shape):
        return torch.randn(*shape, generator=g).to(torch.bfloat16)

    t = {lm + "embed_tokens.weight": r(70, 64), lm + "norm.weight": r(64)}
    for i in range(2):
        p = f"{lm}layers.{i}."
        for proj, shape in {
            "self_attn.q_proj": (64, 64),
            "self_attn.k_proj": (32, 64),
            "self_attn.v_proj": (32, 64),
            "self_attn.o_proj": (64, 64),
            "mlp.gate_proj": (96, 64),
            "mlp.up_proj": (96, 64),
            "mlp.down_proj": (64, 96),
        }.items():
            t[p + proj + ".weight"] = r(*shape)
        t[p + "input_layernorm.weight"] = r(64)
        t[p + "post_attention_layernorm.weight"] = r(64)
    t[head] = torch.cat([r(70, 64), torch.zeros(26, 64, dtype=torch.bfloat16)])
    t[audio + "encoder.input_linear.weight"] = r(64, 160)
    t[audio + "encoder.input_linear.bias"] = r(64)
    t[audio + "encoder.out.bias"] = r(20)
    t[audio + "encoder.out_mid.bias"] = r(64)
    t[audio + "encoder.out.weight"] = torch.cat([r(20, 64), torch.zeros(12, 64).bfloat16()])
    t[audio + "encoder.out_mid.weight"] = torch.cat([r(64, 20), torch.zeros(64, 12).bfloat16()], 1)
    return t


def _write(root, tensors, extra=None, config=CONFIG):
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config))
    (root / "preprocessor_config.json").write_text(json.dumps(PREPROCESSOR))
    save_file(tensors, root / "model.safetensors")
    if extra is not None:
        manifest = {"default_format": "bf16", "extra": {k: {"format": f} for k, f in extra.items()}}
        (root / "quant4.json").write_text(json.dumps(manifest))
    return root


def test_config_reads_upstream_sizes():
    c = gs.SpeechConfig.read(CONFIG)
    assert (c.dim, c.ff, c.inner, c.kernel, c.context, c.max_pos) == (64, 256, 128, 15, 200, 512)
    assert (c.queries, c.window, c.q_dim, c.q_heads, c.mid, c.audio_token) == (3, 15, 64, 2, 1, 69)


@pytest.mark.parametrize(
    "change",
    [
        {"has_lora_adapter": True},
        {"projector_config": {**CONFIG["projector_config"], "hidden_act": "relu"}},
        {"projector_config": {**CONFIG["projector_config"], "cross_attention_frequency": 2}},
        {"encoder_config": {**CONFIG["encoder_config"], "hidden_dim": 60}},
        {"encoder_config": {**CONFIG["encoder_config"], "context_size": 600}},
        {"window_size": 16},
    ],
)
def test_config_refuses_unsupported(change):
    with pytest.raises(NotImplementedError):
        gs.SpeechConfig.read({**CONFIG, **change})


def test_staged_layout_formats_and_head(tmp_path):
    t = _tensors()
    lm = {k: "bfp8" for k in t if ".layers." in k and k.endswith("proj.weight")}
    root = _write(tmp_path / "x", t, {**lm, "language_model.lm_head.weight": "bfp8"})
    ex = Export(root)
    assert ex.model_type == "granite_speech" and FAMILIES[ex.model_type] == "granite_speech"
    assert ex.prefix == "language_model.model."
    assert ex.head_name == "language_model.lm_head.weight" and ex.head_format == "bfp8"
    assert ex.formats[1, "mlp.down_proj"] == "bfp8" and len(ex.formats) == 14
    with pytest.raises(NotImplementedError, match="trace"):
        check_modes(ex, trace=True)


def test_transformers5_names(tmp_path):
    t = _tensors(lm="model.language_model.", audio="model.", head="lm_head.weight")
    ex = Export(_write(tmp_path / "x", t))
    assert ex.prefix == "model.language_model." and ex.head_name == "lm_head.weight"
    assert gs.tensor_names(ex.weight_map)[0] == "model."


def test_matrix_format_declared_then_grid(tmp_path):
    on_grid = bfp(torch.randn(64, 160).T.contiguous(), 7).T.contiguous().to(torch.bfloat16)
    t = {**_tensors(), "encoder.input_linear.weight": on_grid}
    lm = "language_model.model.layers.0.mlp.up_proj.weight"
    ex = Export(_write(tmp_path / "x", t, {"encoder.out.weight": "bfp4", lm: "bfp8"}))
    assert gs.matrix_format(ex, "encoder.out.weight") == "bfp4"
    assert gs.matrix_format(ex, "encoder.input_linear.weight") == "bfp8"
    assert gs.matrix_format(ex, "encoder.out_mid.weight") == "bf16"
    assert ex.formats == {(0, "mlp.up_proj"): "bfp8"}
    with pytest.raises(ExportError, match="no decoder matrices"):
        Export(_write(tmp_path / "y", t, {"encoder.out.weight": "bfp4"}))


@pytest.mark.parametrize("samples", [257, 400, 16000, 93680, 480000])
def test_audio_count_matches_the_feature_extractor(samples):
    c = gs.SpeechConfig.read(CONFIG)
    encoder = (samples // 160 + 1) // 2
    assert gs.GraniteSpeech.audio_count(samples, c) == -(-encoder // 15) * 3


def test_windows_split_without_padding():
    audio = np.zeros((70 * 16000, 2), np.float32)
    assert [len(w) for w in gs.windows(audio, 16000)] == [480000, 480000, 160000]
    audio = np.zeros((60 * 16000 + 100, 1), np.float32)  # a tail too short to frame is dropped
    assert [len(w) for w in gs.windows(audio, 16000)] == [480000, 480000]
    assert [len(w) for w in gs.windows(np.zeros((300, 1), np.float32), 16000)] == [300]


def test_prompt_expands_one_placeholder(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {w: i for i, w in enumerate(["[UNK]", "USER", ":", "ASSISTANT", "hi"])}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.add_special_tokens(["<|audio|>"])
    root = _write(tmp_path / "x", _tensors(), config={**CONFIG, "audio_token_index": 5})
    tok.save(str(root / "tokenizer.json"))
    (root / "tokenizer_config.json").write_text("{}")
    (root / "chat_template.jinja").write_text(
        "{% for m in messages %}USER : {{ m['content'] }}\n ASSISTANT :{% endfor %}"
    )
    ids, start = gs.prompt_ids(Export(root), tok, 6, " hi")
    assert ids == [1, 2] + [5] * 6 + [4, 3, 2] and start == 2


def test_reference_names_and_padding():
    upstream = {"language_model.model.norm.weight", "language_model.lm_head.weight", "encoder.x"}
    assert _state_name("model.language_model.norm.weight", upstream) == next(
        iter(k for k in upstream if k.endswith("norm.weight"))
    )
    assert _state_name("lm_head.weight", upstream) == "language_model.lm_head.weight"
    assert _state_name("model.encoder.x", upstream) == "encoder.x"
    padded = torch.cat([torch.ones(3, 2), torch.zeros(1, 2)])
    assert torch.equal(_cut("w", padded, (3, 2)), torch.ones(3, 2))
    assert _cut("w", torch.ones(4, 2), (4, 2, 1)).shape == (4, 2, 1)
    with pytest.raises(ValueError, match="not zero"):
        _cut("w", torch.ones(4, 2), (3, 2))


def test_sampling_and_transcribe_options(tmp_path):
    ex = Namespace(model_type="granite_speech", root=tmp_path, text_config={"vocab_size": 70})
    assert sampling_options(ex, 0.7, 50, 3).top_k == 50
    root = _write(tmp_path / "x", _tensors())
    with pytest.raises(NotImplementedError, match="--prompt"):
        cli.main(["transcribe", str(root), "a.wav", "--language", "en"])
    with pytest.raises(ValueError, match="require --do-sample"):
        cli.main(["transcribe", str(root), "a.wav", "--top-k", "5"])
    with pytest.raises(ValueError, match="max_new"):
        gs.transcribe_window(Namespace(), None, np.zeros((400, 1), np.float32), max_new=0)


@pytest.mark.device
def test_linears_pack_the_stored_values(device, tmp_path):
    """The padded CTC matrices and an unpadded one pack exactly as stored; padding is zero."""
    import ttnn

    t = _tensors()
    ex = Export(_write(tmp_path / "x", t))
    model = Namespace(export=ex, device=device, fmt=lambda name: "bf16")
    out = gs.Linear(model, ["encoder.out"], columns=32, fill=gs.NEG)
    back = gs.Linear(model, ["encoder.out_mid"], inputs=32)
    first = gs.Linear(model, ["encoder.input_linear"])
    assert torch.equal(ttnn.to_torch(out.weight).float(), t["encoder.out.weight"].T.float())
    assert torch.equal(ttnn.to_torch(back.weight).float(), t["encoder.out_mid.weight"].T.float())
    assert torch.equal(
        ttnn.to_torch(first.weight).float(), t["encoder.input_linear.weight"].T.float()
    )
    bias = ttnn.to_torch(out.bias).float().reshape(-1)
    assert torch.equal(bias[:20], t["encoder.out.bias"].float())
    assert (bias[20:32] == torch.tensor(gs.NEG).bfloat16().float()).all()
