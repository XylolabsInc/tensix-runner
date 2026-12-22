# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host unit tests and transformers CPU parity for Gemma 4 Vision, Audio and Omni."""

import json
import math
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from tensix_runner import ops, pcc, serve_worker
from tensix_runner.gemma4_input import (
    Gemma4AudioPrompt,
    Gemma4ImagePrompt,
    audio_frame_counts,
    gemma4_audio_waveform,
    gemma4_image_patches,
    gemma4_multimodal_prompt,
)
from tensix_runner.models.gemma4 import Gemma4
from tensix_runner.models.gemma4_audio import (
    Gemma4AudioConfig,
    Gemma4AudioFeatures,
    Gemma4AudioTower,
)
from tensix_runner.models.gemma4_vision import Gemma4VisionConfig, Gemma4VisionTower

NEEDS_TRANSFORMERS = "needs transformers; install the ref extra (uv sync --extra test --extra ref)"

PNG = Path(__file__).parent / "data/tensor.png"
GEMMA4_IDS = {
    "boi_token_id": 200,
    "image_token_id": 201,
    "eoi_token_id": 202,
    "boa_token_id": 203,
    "audio_token_id": 204,
    "eoa_token_id": 205,
    "video_token_id": 206,
}


def _write_wav(path, samples, rate=16000):
    arr = np.clip(samples, -1.0, 1.0)
    if arr.ndim == 1:
        channels = 1
        pcm = (arr * 32767.0).astype("<i2").tobytes()
    else:
        channels = arr.shape[1]
        pcm = (arr * 32767.0).astype("<i2").tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return path


def _make_fake_ttnn():
    from torch.nn import functional as F

    def _slice(x, starts, ends):
        idx = tuple(slice(s, e) for s, e in zip(starts, ends, strict=True))
        return x[idx]

    def _layer_norm(x, epsilon=1e-6, weight=None, bias=None, **kw):
        w = weight.flatten().to(x.dtype) if weight is not None else None
        b = bias.flatten().to(x.dtype) if bias is not None else None
        return F.layer_norm(
            x.float(),
            (x.shape[-1],),
            w.float() if w is not None else None,
            b.float() if b is not None else None,
            epsilon,
        ).to(x.dtype)

    def _matmul(a, b, transpose_b=False, **kw):
        if transpose_b:
            b = b.transpose(-2, -1)
        out = torch.matmul(a.float(), b.float())
        return out.to(kw.get("dtype", a.dtype))

    def _sdpa(q, k, v, *, scale, is_causal, attn_mask=None, sliding_window_size=None, **kw):
        # Support GQA broadcast cleanly in pure torch.
        if k.shape[1] != q.shape[1]:
            rep = q.shape[1] // k.shape[1]
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        if attn_mask is not None:
            return F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=attn_mask.float(), scale=scale
            ).to(q.dtype)
        if is_causal and sliding_window_size is not None:
            n = q.shape[-2]
            qi = torch.arange(n)[:, None]
            ki = torch.arange(n)[None, :]
            allow = (ki <= qi) & (ki > qi - sliding_window_size)
            m = torch.where(allow, 0.0, -1e9).reshape(1, 1, n, n)
            return F.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=m, scale=scale
            ).to(q.dtype)
        return F.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), is_causal=is_causal, scale=scale
        ).to(q.dtype)

    def _rms_norm(x, weight, eps, *args, **kw):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        if weight is not None:
            y = y * weight.flatten().float()
        return y.to(x.dtype)

    return SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        uint32=torch.int32,
        int32=torch.int32,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram",
        L1_MEMORY_CONFIG="l1",
        from_torch=lambda x, dtype, **kw: x.to(dtype),
        as_tensor=lambda x, dtype, **kw: x.to(dtype),
        to_torch=lambda x: x,
        zeros=lambda shape, dtype=torch.float32, **kw: torch.zeros(shape, dtype=dtype),
        embedding=lambda idx, table, **kw: table[idx.long()],
        where=lambda cond, x, y: torch.where(cond.bool(), x, y),
        concat=lambda tensors, dim=0, **kw: torch.cat(tensors, dim=dim),
        reshape=lambda x, shape, *args: x.reshape(shape),
        slice=_slice,
        typecast=lambda x, dtype, **kw: x.to(dtype),
        neg=torch.neg,
        add=lambda a, b, **kw: torch.add(a, b),
        subtract=torch.subtract,
        multiply=lambda a, b, **kw: torch.mul(a, b),
        cos=torch.cos,
        sin=torch.sin,
        sqrt=torch.sqrt,
        rsqrt=torch.rsqrt,
        log=torch.log,
        tanh=torch.tanh,
        sigmoid=torch.sigmoid,
        silu=F.silu,
        relu=F.relu,
        softmax=lambda x, dim=-1: F.softmax(x.float(), dim=dim).to(x.dtype),
        sum=lambda x, dim=-1, keepdim=False: x.sum(dim=dim, keepdim=keepdim),
        mean=lambda x, dim=0, keepdim=False: x.mean(dim=dim, keepdim=keepdim),
        clamp=lambda x, min=None, max=None: torch.clamp(x, min=min, max=max),
        maximum=lambda x, v: torch.maximum(x, torch.as_tensor(v, dtype=x.dtype)),
        minimum=lambda x, v: torch.minimum(x, torch.as_tensor(v, dtype=x.dtype)),
        transpose=torch.transpose,
        permute=lambda x, dims: x.permute(*dims),
        to_layout=lambda x, layout: x,
        to_memory_config=lambda x, mc: x,
        pad=lambda x, pads, value: F.pad(
            x, [p for pair in reversed(pads) for p in pair], value=value
        ),
        layer_norm=_layer_norm,
        matmul=_matmul,
        linear=lambda x, w, **kw: torch.matmul(x.float(), w.float()).to(kw.get("dtype", x.dtype)),
        GeluVariant=SimpleNamespace(Tanh="tanh", Accurate="none"),
        gelu=lambda x, variant: F.gelu(x, approximate=variant),
        transformer=SimpleNamespace(scaled_dot_product_attention=_sdpa),
        deallocate=lambda *args: None,
        _rms_norm=_rms_norm,
    )


@pytest.fixture
def fake_ttnn(monkeypatch):
    fake = _make_fake_ttnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt="bf16", **kw: w.bfloat16().T)
    monkeypatch.setattr(
        ops, "linear", lambda x, w, *a, **kw: torch.matmul(x.float(), w.float()).to(x.dtype)
    )
    monkeypatch.setattr(ops, "rms_norm", fake._rms_norm)
    monkeypatch.setattr(ops, "norm_weight", lambda dev, w: w.bfloat16())
    monkeypatch.setattr(ops, "fidelity_for", lambda fmt, **kw: "hifi4")
    monkeypatch.setattr(ops, "compute_config", lambda *a, **kw: None)
    monkeypatch.setattr(ops, "sdpa_config", lambda dev: None)
    monkeypatch.setattr(ops, "bf16_matmul", lambda dev: False)
    from tensix_runner.models import gemma4_audio

    monkeypatch.setattr(
        gemma4_audio, "fp32_product", lambda x, w, **kw: torch.matmul(x.float(), w.float())
    )
    return fake


def _write_gemma4_tokenizer(root):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<|turn>": 3,
        "<turn|>": 4,
        "user": 5,
        "model": 6,
        "Describe": 7,
        "this": 8,
        "<|image>": 200,
        "<|image|>": 201,
        "<image|>": 202,
        "<|audio>": 203,
        "<|audio|>": 204,
        "<audio|>": 205,
        "<|video|>": 206,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.save(str(root / "tokenizer.json"))
    template = (
        "{{ bos_token }} "
        "{% for m in messages %}<|turn> {{ m['role'] }} "
        "{% if m['content'] is string %}{{ m['content'] }} "
        "{% else %}"
        "{% for c in m['content'] %}"
        "{% if c['type'] == 'image' %}<|image|> "
        "{% elif c['type'] == 'audio' %}<|audio|> "
        "{% else %}{{ c['text'] }} {% endif %}"
        "{% endfor %}{% endif %}<turn|> {% endfor %}<|turn> model"
    )
    (root / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<bos>", "eos_token": "<turn|>", "chat_template": template})
    )


def _mock_export(tmp_path, *, has_vision=True, has_audio=True):
    _write_gemma4_tokenizer(tmp_path)
    cfg = {
        "model_type": "gemma4",
        **GEMMA4_IDS,
        "text_config": {"hidden_size": 128, "pad_token_id": 0, "eos_token_id": [4]},
    }
    wmap = {}
    if has_vision:
        cfg["vision_config"] = {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "patch_size": 16,
            "pooling_kernel_size": 3,
            "position_embedding_size": 256,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
            "standardize": False,
            "use_clipped_linears": True,
            "default_output_length": 70,
        }
        wmap["model.vision_tower.patch_embedder.input_proj.weight"] = "m.safetensors"
    if has_audio:
        cfg["audio_config"] = {
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "attention_invalid_logits_value": -1e9,
            "conv_kernel_size": 5,
            "residual_weight": 0.5,
            "output_proj_dims": 192,
            "subsampling_conv_channels": [128, 32],
            "rms_norm_eps": 1e-6,
            "use_clipped_linears": True,
        }
        wmap["model.audio_tower.subsample_conv_projection.layer0.conv.weight"] = "m.safetensors"
    return SimpleNamespace(
        root=tmp_path,
        model_type="gemma4",
        config=cfg,
        text_config=cfg["text_config"],
        weight_map=wmap,
        close=lambda: None,
    )


def test_gemma4_image_patches_match_transformers_processor():
    pytest.importorskip("transformers", reason=NEEDS_TRANSFORMERS)
    from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil

    proc = Gemma4ImageProcessorPil(patch_size=16, pooling_kernel_size=3, max_soft_tokens=280)
    for size in ((96, 96), (120, 300), (640, 360), (48, 96)):
        rng = np.random.default_rng(size[0] * 1000 + size[1])
        arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
        img = Image.fromarray(arr, mode="RGB")
        hf = proc.preprocess(img, return_tensors="pt")
        n_soft = hf["num_soft_tokens_per_image"][0]
        n_real = n_soft * 9
        pixels, positions, grid = gemma4_image_patches(img, max_soft_tokens=280)
        assert (grid[0] // 3) * (grid[1] // 3) == n_soft
        assert grid[0] * grid[1] == n_real
        assert torch.equal(positions, hf["image_position_ids"][0, :n_real].to(torch.int32))
        diff = float((pixels - hf["pixel_values"][0, :n_real].float()).abs().max())
        assert diff < 1e-6, f"size {size}: max pixel diff {diff}"


def test_gemma4_audio_features_match_transformers_extractor(fake_ttnn, tmp_path):
    pytest.importorskip("transformers", reason=NEEDS_TRANSFORMERS)
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor

    fe = Gemma4AudioFeatureExtractor()
    dev_fe = Gemma4AudioFeatures(device="dev")
    rng = np.random.default_rng(7)
    for n in (500, 16000, 24000, 32050):
        wav = (rng.standard_normal(n).astype(np.float32) * 0.25).clip(-0.99, 0.99)
        path = _write_wav(tmp_path / f"a_{n}.wav", wav, rate=16000)
        # Re-read the PCM16-quantized samples so both sides see identical inputs.
        padded, orig, mel_frames, valid_mel, t2, valid_t2 = gemma4_audio_waveform(path)
        mono = padded[:orig, 0]
        hf = fe([mono], return_tensors="pt")
        hf_feat = hf["input_features"][0].float()
        hf_mask = hf["input_features_mask"][0]
        assert hf_feat.shape == (mel_frames, 128)
        assert int(hf_mask.sum()) == valid_mel
        m_sub = hf_mask
        for _ in range(2):
            t_out = (len(m_sub) + 2 - 3) // 2 + 1
            m_sub = m_sub[::2][:t_out]
        assert len(m_sub) == t2 and int(m_sub.sum()) == valid_t2

        got = dev_fe(padded, mel_frames, valid_mel).float()
        assert got.shape == hf_feat.shape
        r = pcc.pcc(got, hf_feat)
        assert r >= 0.9999, f"n={n}: mel features pcc={r}"


def test_gemma4_multimodal_prompt_expansion_and_refusals(tmp_path):
    ex = _mock_export(tmp_path, has_vision=True, has_audio=True)
    wav = _write_wav(tmp_path / "clip.wav", np.zeros(16000, dtype=np.float32))

    # Image only
    ids, img_req, aud_req = gemma4_multimodal_prompt(ex, "Describe this", images=[PNG])
    assert isinstance(img_req, Gemma4ImagePrompt) and aud_req is None
    assert ids[img_req.start - 1] == 200 and ids[img_req.start + img_req.count] == 202
    assert ids[img_req.start : img_req.start + img_req.count] == [201] * img_req.count

    # Audio only
    ids, img_req, aud_req = gemma4_multimodal_prompt(ex, "Describe this", audios=[wav])
    assert img_req is None and isinstance(aud_req, Gemma4AudioPrompt)
    assert ids[aud_req.start - 1] == 203 and ids[aud_req.start + aud_req.count] == 205
    assert ids[aud_req.start : aud_req.start + aud_req.count] == [204] * aud_req.count

    # Omni: image + audio simultaneously
    ids, img_req, aud_req = gemma4_multimodal_prompt(
        ex, "Describe this", images=[PNG], audios=[wav]
    )
    assert img_req is not None and aud_req is not None
    assert img_req.start + img_req.count < aud_req.start
    img_req.validate(ex.config, ids)
    aud_req.validate(ex.config, ids)

    # Raw wrapped placeholder
    raw_ids, raw_img, _ = gemma4_multimodal_prompt(
        ex, "<|image> <|image|> <image|> Describe", images=[PNG], raw=True
    )
    assert raw_ids[raw_img.start - 1] == 200 and raw_ids[raw_img.start + raw_img.count] == 202

    # Refusals
    vis_only = _mock_export(tmp_path, has_vision=True, has_audio=False)
    with pytest.raises(NotImplementedError, match="no audio tower"):
        gemma4_multimodal_prompt(vis_only, "Describe", audios=[wav])
    text_only = _mock_export(tmp_path, has_vision=False, has_audio=False)
    with pytest.raises(NotImplementedError, match="no vision tower"):
        gemma4_multimodal_prompt(text_only, "Describe", images=[PNG])
    with pytest.raises(NotImplementedError, match="at most one image"):
        gemma4_multimodal_prompt(ex, "Describe", images=[PNG, PNG])
    with pytest.raises(NotImplementedError, match="at most one audio"):
        gemma4_multimodal_prompt(ex, "Describe", audios=[wav, wav])
    with pytest.raises(ValueError, match="samples at 16 kHz"):
        audio_frame_counts(100)


@pytest.mark.parametrize(
    ("width", "heads", "head_dim", "inter", "clipped", "standardize"),
    [
        (128, 2, 64, 256, True, False),  # E2B/E4B regime (d=64, clipped, unstandardized)
        (
            288,
            4,
            72,
            272,
            False,
            True,
        ),  # 26B/31B/MedGemma-2 regime (d=72, unaligned MLP, standardized)
    ],
)
def test_gemma4_vision_tower_matches_transformers(
    fake_ttnn, width, heads, head_dim, inter, clipped, standardize
):
    pytest.importorskip("transformers", reason=NEEDS_TRANSFORMERS)
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    torch.manual_seed(42)
    text_dim = 128
    vc_dict = {
        "hidden_size": width,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "head_dim": head_dim,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"},
        "standardize": standardize,
        "use_clipped_linears": clipped,
        "default_output_length": 70,
    }
    tc_dict = {
        "hidden_size": text_dim,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 64,
        "vocab_size": 256,
        "sliding_window": 32,
        "layer_types": ["sliding_attention"],
        "hidden_size_per_layer_input": 0,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    }
    cfg = Gemma4Config(text_config=tc_dict, vision_config=vc_dict, audio_config=None, **GEMMA4_IDS)
    ref = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).eval()

    # Populate non-trivial clip bounds and standardization stats to exercise those exact paths.
    with torch.no_grad():
        for name, buf in ref.named_buffers():
            if name.endswith(".input_min"):
                buf.fill_(-1.5)
            elif name.endswith(".input_max"):
                buf.fill_(1.5)
            elif name.endswith(".output_min"):
                buf.fill_(-2.0)
            elif name.endswith(".output_max"):
                buf.fill_(2.0)
            elif name.endswith(".std_bias"):
                buf.copy_(torch.randn_like(buf) * 0.2)
            elif name.endswith(".std_scale"):
                buf.copy_(0.5 + torch.rand_like(buf))

    state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ex = SimpleNamespace(weight_map={k: "m" for k in state}, get=state.__getitem__, records={})

    img = Image.fromarray(np.random.default_rng(1).integers(0, 256, (96, 144, 3), dtype=np.uint8))
    pixels, positions, grid = gemma4_image_patches(img, max_soft_tokens=70)
    req = Gemma4ImagePrompt(pixels, positions, grid, 3, start=1)

    with torch.no_grad():
        hf_out = ref.model.get_image_features(
            pixel_values=pixels.unsqueeze(0).bfloat16(),
            image_position_ids=positions.long().unsqueeze(0),
            return_dict=True,
        )
        want = hf_out.pooler_output[0].float()

    tower = Gemma4VisionTower(ex, "dev", Gemma4VisionConfig(vc_dict, text_dim))
    got = tower(req).float().reshape(-1, text_dim)[: req.count]
    r = pcc.pcc(got, want)
    assert r >= 0.999, f"vision d={head_dim} clipped={clipped} std={standardize}: pcc={r}"


def test_gemma4_audio_tower_matches_transformers(fake_ttnn, tmp_path):
    pytest.importorskip("transformers", reason=NEEDS_TRANSFORMERS)
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    torch.manual_seed(17)
    text_dim = 128
    ac_dict = {
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "attention_chunk_size": 12,
        "attention_context_left": 13,
        "attention_context_right": 0,
        "attention_logit_cap": 50.0,
        "attention_invalid_logits_value": -1e9,
        "conv_kernel_size": 5,
        "residual_weight": 0.5,
        "output_proj_dims": 192,
        "subsampling_conv_channels": [128, 32],
        "rms_norm_eps": 1e-6,
        "use_clipped_linears": True,
    }
    tc_dict = {
        "hidden_size": text_dim,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 64,
        "vocab_size": 256,
        "sliding_window": 32,
        "layer_types": ["sliding_attention"],
        "hidden_size_per_layer_input": 0,
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    }
    cfg = Gemma4Config(text_config=tc_dict, vision_config=None, audio_config=ac_dict, **GEMMA4_IDS)
    ref = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).eval()

    with torch.no_grad():
        for name, buf in ref.named_buffers():
            if name.endswith(".input_min"):
                buf.fill_(-4.0)
            elif name.endswith(".input_max"):
                buf.fill_(4.0)
            elif name.endswith(".output_min"):
                buf.fill_(-6.0)
            elif name.endswith(".output_max"):
                buf.fill_(6.0)
        for name, param in ref.named_parameters():
            if name.endswith(".per_dim_scale"):
                param.copy_(torch.randn_like(param) * 0.3)

    state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ex = SimpleNamespace(weight_map={k: "m" for k in state}, get=state.__getitem__, records={})

    # ~1.5 s sine + noise audio -> crosses chunk_size=12 boundary (t2=38 > 12!).
    t = np.linspace(0.0, 1.5, 24000, dtype=np.float32)
    sig = 0.3 * np.sin(2.0 * math.pi * 440.0 * t) + 0.1 * np.sin(2.0 * math.pi * 880.0 * t)
    wav_path = _write_wav(tmp_path / "tone.wav", sig)
    padded, orig, mel_frames, valid_mel, t2, valid_t2 = gemma4_audio_waveform(wav_path)
    req = Gemma4AudioPrompt(padded, orig, mel_frames, valid_mel, t2, valid_t2, start=1)

    fe = Gemma4AudioFeatureExtractor()
    hf_in = fe([padded[:orig, 0]], return_tensors="pt")
    with torch.no_grad():
        hf_out = ref.model.get_audio_features(
            hf_in["input_features"].bfloat16(),
            hf_in["input_features_mask"],
            return_dict=True,
        )
        want = hf_out.pooler_output[hf_out.attention_mask].float()

    tower = Gemma4AudioTower(ex, "dev", Gemma4AudioConfig(ac_dict, text_dim))
    got = tower(req).float().reshape(-1, text_dim)[: req.count]
    assert got.shape == want.shape
    r = pcc.pcc(got, want)
    assert r >= 0.999, f"audio tower pcc={r}"


@pytest.mark.parametrize("mode", ["e2b_omni_ple", "large_bidir_vision"])
def test_gemma4_multimodal_inputs_and_sliding_mask_match_transformers(fake_ttnn, tmp_path, mode):
    pytest.importorskip("transformers", reason=NEEDS_TRANSFORMERS)
    from transformers.models.gemma4.configuration_gemma4 import Gemma4Config
    from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor
    from transformers.models.gemma4.modeling_gemma4 import (
        Gemma4ForConditionalGeneration,
        create_masks_for_vision_model,
        get_block_sequence_ids_for_mask,
    )

    torch.manual_seed(99)
    text_dim = 128
    is_omni = mode == "e2b_omni_ple"
    vc_dict = {
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "patch_size": 16,
        "pooling_kernel_size": 3,
        "position_embedding_size": 128,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 100.0, "rope_type": "axial"},
        "standardize": not is_omni,
        "use_clipped_linears": is_omni,
        "default_output_length": 70,
    }
    ac_dict = (
        {
            "hidden_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "attention_chunk_size": 12,
            "attention_context_left": 13,
            "attention_context_right": 0,
            "attention_logit_cap": 50.0,
            "attention_invalid_logits_value": -1e9,
            "conv_kernel_size": 5,
            "residual_weight": 0.5,
            "output_proj_dims": 128,
            "subsampling_conv_channels": [128, 32],
            "rms_norm_eps": 1e-6,
            "use_clipped_linears": True,
        }
        if is_omni
        else None
    )
    tc_dict = {
        "hidden_size": text_dim,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 64,
        "global_head_dim": 64,
        "vocab_size": 256,
        "vocab_size_per_layer_input": 256,
        "hidden_size_per_layer_input": 32 if is_omni else 0,
        "rms_norm_eps": 1e-6,
        "pad_token_id": 0,
        "sliding_window": 12,
        "use_bidirectional_attention": None if is_omni else "vision",
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
    }
    cfg = Gemma4Config(
        text_config=tc_dict, vision_config=vc_dict, audio_config=ac_dict, **GEMMA4_IDS
    )
    ref = Gemma4ForConditionalGeneration(cfg).to(torch.bfloat16).eval()
    if not is_omni:
        with torch.no_grad():
            ref.model.vision_tower.std_bias.zero_()
            ref.model.vision_tower.std_scale.fill_(1.0)

    state = {k: v.detach().clone() for k, v in ref.state_dict().items()}
    ex = SimpleNamespace(
        root=tmp_path,
        model_type="gemma4",
        prefix="model.language_model.",
        embed_name="model.language_model.embed_tokens.weight",
        head_name="lm_head.weight",
        head_format="bf16",
        config={
            "model_type": "gemma4",
            **GEMMA4_IDS,
            "vision_config": vc_dict,
            "audio_config": ac_dict,
            "text_config": tc_dict,
        },
        text_config=tc_dict,
        weight_map={k: "m" for k in state},
        get=state.__getitem__,
        part=state.__getitem__,
        records={},
    )

    img = Image.fromarray(np.random.default_rng(3).integers(0, 256, (48, 96, 3), dtype=np.uint8))
    pixels, positions, grid = gemma4_image_patches(img, max_soft_tokens=70)
    img_req = Gemma4ImagePrompt(pixels, positions, grid, 3, start=3)
    tokens = [2, 3, 200] + [201] * img_req.count + [202, 5, 6, 7]
    aud_req = None
    hf_kw = {
        "pixel_values": pixels.unsqueeze(0).bfloat16(),
        "image_position_ids": positions.long().unsqueeze(0),
    }
    if is_omni:
        wav_path = _write_wav(
            tmp_path / "short.wav", np.sin(np.linspace(0, 8, 4000, dtype=np.float32)) * 0.4
        )
        padded, orig, mel_frames, valid_mel, t2, valid_t2 = gemma4_audio_waveform(wav_path)
        aud_start = len(tokens) + 1
        tokens = tokens + [203] + [204] * valid_t2 + [205, 8, 9]
        aud_req = Gemma4AudioPrompt(
            padded, orig, mel_frames, valid_mel, t2, valid_t2, start=aud_start
        )
        fe = Gemma4AudioFeatureExtractor()
        hf_aud = fe([padded[:orig, 0]], return_tensors="pt")
        hf_kw["input_features"] = hf_aud["input_features"].bfloat16()
        hf_kw["input_features_mask"] = hf_aud["input_features_mask"]
    else:
        tokens = tokens + [8, 9, 10, 11, 12, 13, 14, 15]

    mm_types = [1 if t == 201 else (3 if t == 204 else 0) for t in tokens]
    hf_kw["input_ids"] = torch.tensor([tokens], dtype=torch.long)
    hf_kw["mm_token_type_ids"] = torch.tensor([mm_types], dtype=torch.long)

    captured = {}

    def cap_lm(_mod, args, kwargs):
        captured["embeds"] = kwargs["inputs_embeds"][0].detach().float()
        if kwargs.get("per_layer_inputs") is not None:
            captured["ple_tok"] = kwargs["per_layer_inputs"][0].detach().float()

    h = ref.model.language_model.register_forward_pre_hook(cap_lm, with_kwargs=True)
    with torch.no_grad():
        ref(**hf_kw)
    h.remove()

    # Construct lightweight Gemma4 instance without opening a real device.
    m = object.__new__(Gemma4)
    m.export, m.device = ex, "dev"
    from tensix_runner.models.gemma4 import Config as Gemma4TextConfig

    m.cfg = Gemma4TextConfig(tc_dict)
    m.vision_cfg = Gemma4VisionConfig(vc_dict, text_dim)
    m.audio_cfg = Gemma4AudioConfig(ac_dict, text_dim) if is_omni else None
    m.vision_tower = m.audio_tower = None
    m.embedding = state["model.language_model.embed_tokens.weight"].bfloat16()
    m.layers = {0: None, 1: None}
    if is_omni:
        d = m.cfg.ple_dim
        tab = state["model.language_model.embed_tokens_per_layer.weight"]
        proj = state["model.language_model.per_layer_model_projection.weight"]
        m.ple_tables = {i: tab[:, i * d : (i + 1) * d].bfloat16() for i in m.layers}
        m.ple_w = {i: proj[i * d : (i + 1) * d].bfloat16().T for i in m.layers}
        m.ple_norm = state["model.language_model.per_layer_projection_norm.weight"].bfloat16()

    x0, ple, sliding_mask = m.multimodal_inputs(tokens, image=img_req, audio=aud_req)
    got_x0 = x0[0, 0, : len(tokens)].float()
    assert pcc.pcc(got_x0, captured["embeds"]) >= 0.999

    if is_omni:
        with torch.no_grad():
            want_ple = ref.model.language_model.project_per_layer_inputs(
                captured["embeds"].unsqueeze(0).bfloat16(),
                captured["ple_tok"].unsqueeze(0).bfloat16(),
            )[0].float()
        for i in m.layers:
            got_ple = ple[i][0, 0, : len(tokens)].float()
            assert pcc.pcc(got_ple, want_ple[:, i, :]) >= 0.999
        assert sliding_mask is None
    else:
        assert sliding_mask is not None
        block_ids = get_block_sequence_ids_for_mask(
            hf_kw["mm_token_type_ids"], device=torch.device("cpu")
        )
        hf_masks = create_masks_for_vision_model(
            config=ref.config.text_config,
            inputs_embeds=captured["embeds"].unsqueeze(0),
            attention_mask=None,
            cache=None,
            position_ids=torch.arange(len(tokens)).unsqueeze(0),
            block_sequence_ids=block_ids,
        )
        # HF sliding mask is boolean or additive 0/-inf: compare exact allowed pattern!
        hf_sl = hf_masks["sliding_attention"][0, 0]
        hf_allow = hf_sl if hf_sl.dtype == torch.bool else (hf_sl == 0)
        got_allow = sliding_mask[0, 0, : len(tokens), : len(tokens)] == 0
        assert torch.equal(got_allow, hf_allow)


def test_serve_worker_gemma4_multimodal_dispatch(tmp_path):
    ex = _mock_export(tmp_path, has_vision=True, has_audio=True)
    wav = _write_wav(tmp_path / "w.wav", np.zeros(16000, dtype=np.float32))
    worker = serve_worker._Worker(None)
    worker.export = ex
    worker.model = SimpleNamespace(
        max_seq=512,
        image_inputs=True,
        multimodal_inputs=True,
        vision_cfg=object(),
        audio_cfg=object(),
    )
    tokens, img, aud = worker._multimodal_prompt(
        [2, 201, 204, 7], image_path=str(PNG.resolve()), audio_path=str(wav.resolve())
    )
    assert img is not None and aud is not None
    assert len(tokens) == 2 + (img.count + 2) + (aud.count + 2)

    worker.model.audio_cfg = None
    with pytest.raises(NotImplementedError, match="audio"):
        worker._multimodal_prompt([2, 204, 7], audio_path=str(wav.resolve()))
