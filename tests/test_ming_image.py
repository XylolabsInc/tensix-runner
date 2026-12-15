# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Ming-Image-0.2-Design on the host: a tiny synthetic bundle, the prompt layout and requests."""

import hashlib
import json
import math

import pytest
import torch
from safetensors.torch import save_file

from tensix_runner import image_api
from tensix_runner.export import ExportError
from tensix_runner.models.ming_image import bundle as mb
from tensix_runner.models.ming_image.condition import QUERY_ROWS, layout, template

GEN = torch.Generator().manual_seed(3)

LLM = {
    "model_type": "bailing_moe_v2",
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "num_hidden_layers": 2,
    "first_k_dense_replace": 1,
    "intermediate_size": 96,
    "moe_intermediate_size": 32,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "n_group": 2,
    "topk_group": 1,
    "num_shared_experts": 1,
    "partial_rotary_factor": 0.5,
    "rope_scaling": {"type": "video_rope"},
    "use_qkv_bias": False,
    "use_bias": False,
    "norm_topk_prob": True,
    "hidden_act": "silu",
    "vocab_size": 96,
    "rms_norm_eps": 1e-6,
    "routed_scaling_factor": 2.5,
    "image_patch_token": 90,
    "image_start_token": 91,
    "image_end_token": 92,
}
CONNECTOR = {
    "model_type": "qwen2",
    "hidden_size": 64,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "intermediate_size": 96,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
}
DIT = {
    "_class_name": "DiffusionTransformer",
    "qk_norm": True,
    "all_patch_size": [2],
    "all_f_patch_size": [1],
    "alignment_padding_mode": "zero_masked",
    "dim": 96,
    "in_channels": 16,
    "cap_feat_dim": 64,
    "n_heads": 3,
    "n_kv_heads": 3,
    "n_layers": 1,
    "n_refiner_layers": 1,
    "axes_dims": [8, 12, 12],
}
CONDITION = {
    "img_gen_scales": [16],
    "selected_hidden_states_layers": [1, 2],
    "use_identity_mlp": True,
    "use_learnable_token_condition": True,
    "use_vlm_directvlm_condition": True,
    "connector_norm": False,
    "text_encoder_norm": False,
    "diffusion_c_input_dim": 64,
    "diffusion_inner_dim": 96,
}
VAE = {
    "_class_name": "AutoencoderKLQwenImage",
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "shift_factor": 0.0,
    "z_dim": 16,
    "input_channels": 4,
    "base_dim": 32,
    "dim_mult": [1, 2, 4, 4],
    "scaling_factor": 8.0064,
}


def _grid(shape):
    """Values on the BFP8 grid with every row exponent at 2^0: m / 64, |m| <= 127."""
    return (torch.randint(-127, 128, shape, generator=GEN) / 64).to(torch.bfloat16)


def _encode(value):
    """BFP8 tile bytes of a [*, out, in] tensor on _grid, in [in, out] orientation."""
    *stack, out_dim, in_dim = value.shape
    count, ti, to = math.prod(stack), in_dim // 32, out_dim // 32
    mats = value.reshape(count, out_dim, in_dim).transpose(1, 2).float()
    faces = mats.reshape(count, ti, 2, 16, to, 2, 16).permute(0, 1, 4, 2, 5, 3, 6)
    m = (faces * 64).round().to(torch.int32).reshape(-1, 64, 16)
    codes = (m.abs() | ((m < 0).int() << 7)).to(torch.uint8).reshape(-1, 1024)
    exps = torch.full((codes.shape[0], 64), 127, dtype=torch.uint8)
    tiles = torch.cat([exps, codes], dim=1).reshape(*stack, ti * to, 1088)
    record = {
        "format": "bfp8",
        "stored_shape": list(value.shape),
        "orientation": "transposed",
        "packed_shape": [in_dim, out_dim],
        "tiles": [ti, to],
        "bytes": tiles.numel(),
        "bf16_sha256": hashlib.sha256(value.contiguous().view(torch.uint8).numpy()).hexdigest(),
    }
    return tiles.contiguous(), record


def _component(root, config, shapes, groups=None, layer_prefix=None, rotary=None, layout=None):
    root.mkdir(parents=True)
    tensors, records, layers, extra, values = {}, {}, {}, {}, {}
    for name, shape in shapes.items():
        value = _grid(shape)
        values[name] = value
        if groups and name in groups:
            tensors[name], records[name] = _encode(value)
            base = name.removesuffix(".weight")
            if base.startswith(layer_prefix):
                layer, _, proj = base[len(layer_prefix) :].partition(".")
                layers.setdefault(layer, {})[proj] = {"format": "bfp8"}
            else:
                extra[base] = {"format": "bfp8"}
        else:
            tensors[name] = value
    save_file(tensors, str(root / "model-00001-of-00001.safetensors"))
    total = sum(t.numel() * t.element_size() for t in tensors.values())
    index = {
        "metadata": {"total_size": total},
        "weight_map": dict.fromkeys(tensors, "model-00001-of-00001.safetensors"),
    }
    (root / "model.safetensors.index.json").write_text(json.dumps(index))
    (root / "config.json").write_text(json.dumps(config))
    if records:
        quant = {"default_format": "bf16", "layer_prefix": layer_prefix, "layers": layers}
        quant["extra"] = extra
        (root / "quant4.json").write_text(json.dumps(quant))
        pack = {"format": "tensix-bfp-tiles", "format_version": 1, "tile": [32, 32]}
        pack |= {"face": [16, 16], "tensors": records}
        (root / "tensix_pack.json").write_text(json.dumps(pack))
    if rotary:
        save_file(rotary, str(root / "rotary.safetensors"))
    if layout:
        (root / "layout.json").write_text(json.dumps(layout))
    return values


def make_bundle(root):
    for name in mb.TOKENIZER_FILES:
        (root / "tokenizer").mkdir(parents=True, exist_ok=True)
        (root / "tokenizer" / name).write_text("{}")
    (root / "scheduler").mkdir()
    scheduler = {
        "_class_name": "FlowMatchEulerDiscreteScheduler",
        "num_train_timesteps": 1000,
        "shift": 6.0,
        "schedule_version": "fixed-shift-inclusive-zero-v1",
    }
    (root / "scheduler" / "scheduler_config.json").write_text(json.dumps(scheduler))
    shapes, groups = mb.mllm_shapes(LLM, root)
    rows = 512 + 256
    rotary = {
        "cos": torch.ones(rows, 128),
        "sin": torch.zeros(rows, 128),
        "w_lanes": torch.zeros(1, 128),
    }
    mllm_layout = {
        "qkv_order": ["q", "k", "v"],
        "qk_order": "partial_rotary_quarters_0_2_1_3",
        "experts": "stacked",
        "position_offset": 128,
    }
    values = _component(root / "mllm", LLM, shapes, groups, "model.layers.", rotary, mllm_layout)
    shapes, groups = mb.connector_shapes(CONNECTOR, root)
    rotary = {"cos": torch.ones(256, 32), "sin": torch.zeros(256, 32)}
    _component(root / "connector", CONNECTOR, shapes, groups, "model.layers.", rotary)
    shapes, groups, rotary = mb.dit_shapes(DIT, root)
    rotary = {k: torch.zeros(v) for k, v in rotary.items()}
    dit_layout = {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"}
    _component(root / "transformer", DIT, shapes, groups, "layers.", rotary, dit_layout)
    _component(root / "condition", CONDITION, mb.condition_shapes(CONDITION, 64, 64, DIT, root))
    vae_layout = {"conv_source_layout": "OIHW", "temporal_reduction": "last_tap_single_frame"}
    _component(root / "vae", VAE, mb.vae_shapes(VAE, root), layout=vae_layout)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            rel = path.relative_to(root).as_posix()
            files[rel] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "files": files}))
    config = {
        "model_type": mb.FAMILY,
        "schema_version": 1,
        "source": mb.SOURCE,
        "components": {n: n for n in mb.COMPONENTS},
        "precision_recipe": "bfp8",
        "rng_version": "philox4x32-10-box-muller-v1",
        "max_text_positions": 512,
        "supported_shapes": [{"width": 256, "height": 256}],
        "file_manifest": "manifest.json",
    }
    (root / "config.json").write_text(json.dumps(config))
    return values


def test_bundle_validates_and_decodes_stacked_experts(tmp_path):
    values = make_bundle(tmp_path)
    bundle = mb.MingBundle(tmp_path)
    name = "model.layers.1.mlp.experts.down_proj.weight"
    assert bundle.mllm.formats[name] == "bfp8"
    assert bundle.mllm.shapes[name] == (8, 64, 32)
    assert torch.equal(bundle.mllm.get(name), values[name])
    qkv = "model.layers.0.attention.query_key_value.weight"
    assert torch.equal(bundle.mllm.get(qkv), values[qkv])
    assert bundle.mllm.formats["model.layers.1.mlp.gate.weight"] == "bf16"
    assert bundle.supported_shapes == {(256, 256)}
    assert image_api.export_family(tmp_path) == image_api.MING_FAMILY


def test_bundle_rejects_changed_files(tmp_path):
    make_bundle(tmp_path)
    pack = tmp_path / "mllm" / "tensix_pack.json"
    data = json.loads(pack.read_text())
    record = data["tensors"]["model.layers.1.mlp.experts.gate_proj.weight"]
    record["bytes"] -= 1088
    pack.write_text(json.dumps(data))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["files"]["mllm/tensix_pack.json"]["bytes"] = pack.stat().st_size
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ExportError, match="bytes"):
        mb.MingBundle(tmp_path, verify_digests=False)
    with pytest.raises(ExportError, match="sha256"):
        mb.MingBundle(tmp_path)


def test_stacked_decode_checks_digest(tmp_path):
    value = _grid((3, 64, 32))
    tiles, record = _encode(value)
    assert torch.equal(mb.unpack("x", tiles, record), value)
    record["bf16_sha256"] = "0" * 64
    with pytest.raises(ExportError, match="bf16_sha256"):
        mb.unpack("x", tiles, record)


def test_prompt_layout_matches_upstream_positions():
    text = [5, 6, 7]
    request = layout(text, 90, 91, 92)
    assert request.ids == [5, 6, 7, 91, *[90] * QUERY_ROWS, 92]
    assert request.image_rows == (4, 4 + QUERY_ROWS)
    # get_t_scale_rope_index: text 0..3, patches t = h = 4 and w = 4 + j - 127, then 5.
    assert request.t_positions == [0, 1, 2, 3, *[4] * QUERY_ROWS, 5]
    assert request.w_positions[4] == 4 - 127 and request.w_positions[-2] == 4 + 128
    assert request.w_positions[:4] == [0, 1, 2, 3] and request.w_positions[-1] == 5
    assert template("a cat") == (
        "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
        "<role>HUMAN</role>a cat<|role_end|><role>ASSISTANT</role>"
    )


def test_ming_request_rules():
    request = image_api.ImageRequest("a cat", 1024, 1024, 12, 1, 7)
    request.validate(image_api.MING_FAMILY)
    image_api.ImageRequest("a cat", 1024, 1024, 12, "0.5", 7).validate(image_api.MING_FAMILY)
    for guidance in (1.5, "2", -0.1):
        with pytest.raises(image_api.ImageRequestError, match="guidance"):
            image_api.ImageRequest("a", 1024, 1024, 12, guidance, 7).validate(image_api.MING_FAMILY)
    with pytest.raises(image_api.ImageRequestError, match="guidance"):
        request.validate()  # Z-Image-Turbo keeps guidance 0
    assert image_api.FAMILY_STEPS[image_api.MING_FAMILY] == 12
    png = image_api.encode_png(bytes(range(16)) * 4, 4, 4, 4)
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(png)) as image:
        assert image.mode == "RGBA" and image.size == (4, 4)


def _reference_moe(values, prefix, x, image_rows, cfg):
    """Upstream's gate and moe_infer in FP32 on the host, plus the shared expert."""
    import torch.nn.functional as F

    def mlp(h, gate, up, down):
        return (F.silu(h @ gate.float().T) * (h @ up.float().T)) @ down.float().T

    def route(h, gate):
        scores = torch.sigmoid(h @ values[f"{prefix}mlp.{gate}.weight"].float().T)
        biased = scores + values[f"{prefix}mlp.{gate}.expert_bias"].float()
        groups = biased.view(len(h), cfg["n_group"], -1).topk(2, dim=-1)[0].sum(-1)
        keep = torch.zeros_like(groups).scatter(1, groups.topk(cfg["topk_group"], dim=-1)[1], 1)
        mask = keep.repeat_interleave(cfg["num_experts"] // cfg["n_group"], dim=1).bool()
        ids = biased.masked_fill(~mask, float("-inf")).topk(cfg["num_experts_per_tok"])[1]
        w = scores.gather(1, ids)
        return ids, w / (w.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]

    h = x.float()
    a, b = image_rows
    text_ids, text_w = route(h, "gate")
    image_ids, image_w = route(h, "image_gate")
    ids, w = text_ids.clone(), text_w.clone()
    ids[a:b], w[a:b] = image_ids[a:b], image_w[a:b]
    out = torch.zeros_like(h)
    for row in range(len(h)):
        for e, weight in zip(ids[row].tolist(), w[row].tolist(), strict=True):
            experts = [
                values[f"{prefix}mlp.experts.{p}.weight"][e]
                for p in ("gate_proj", "up_proj", "down_proj")
            ]
            out[row] += weight * mlp(h[row : row + 1], *experts)[0].bfloat16().float()
    shared = [
        values[f"{prefix}mlp.shared_experts.{p}.weight"]
        for p in ("gate_proj", "up_proj", "down_proj")
    ]
    return out + mlp(h, *shared), ids.sort(dim=-1).values


@pytest.mark.device
def test_ming_moe_and_stacked_tiles_on_device(device, tmp_path):
    import ttnn

    from tensix_runner.models.ming_image.mllm import Config, MoE, padded

    values = make_bundle(tmp_path)
    bundle = mb.MingBundle(tmp_path)
    name = "model.layers.1.mlp.experts.down_proj.weight"
    stacked = ttnn.to_torch(bundle.mllm.stacked(device, name))
    assert torch.equal(stacked[0], values[name].transpose(1, 2))

    cfg = Config.of(LLM)
    moe = MoE(device, bundle.mllm, "model.layers.1.", cfg)
    rows, image_rows = 40, (5, 37)
    x = (torch.randn(rows, 64, generator=GEN) * 0.05).to(torch.bfloat16)
    full = torch.zeros(padded(rows), 64, dtype=torch.bfloat16)
    full[:rows] = x
    dev = ttnn.as_tensor(
        full.reshape(1, 1, -1, 64),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    got = ttnn.to_torch(moe(dev, rows, image_rows)).float().reshape(-1, 64)[:rows]
    want, ids = _reference_moe(values, "model.layers.1.", x, image_rows, LLM)
    assert torch.equal(moe.last_ids, ids)
    a, b = got.double().flatten(), want.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    assert float(a @ b / (a.norm() * b.norm())) > 0.999


def test_ming_cli_defaults_and_rgba(tmp_path, monkeypatch, capsys):
    """`tensix-runner image` dispatches a Ming export with 12 steps, guidance 1 and RGBA."""
    import sys
    from io import BytesIO
    from types import SimpleNamespace

    from PIL import Image

    from tensix_runner import cli

    root = tmp_path / "ming"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"model_type": image_api.MING_FAMILY}))
    calls = []

    class Pipeline:
        family, channels, supported_shapes = image_api.MING_FAMILY, 4, {(256, 256)}

        @classmethod
        def load(cls, export_root, *, device_id):
            return cls()

        def prompt_token_count(self, prompt):
            return 40

        def generate(self, prompt, width, height, steps, seed, on_progress, cancelled):
            calls.append((prompt, width, height, steps, seed))
            for step in range(1, steps):
                on_progress(step)
            return bytes(range(256)) * (width * height * 4 // 256)

        def close(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "tensix_runner.models.ming_image.pipeline",
        SimpleNamespace(MingImagePipeline=Pipeline),
    )
    out = tmp_path / "out.png"
    args = ["image", str(root), "a cat", "--out", str(out), "--size", "256x256", "--seed", "7"]
    assert cli.main(args) == 0
    assert calls == [("a cat", 256, 256, 12, 7)]
    with Image.open(BytesIO(out.read_bytes())) as image:
        assert image.mode == "RGBA" and image.size == (256, 256)
    assert cli.main([*args, "--guidance", "2"]) == 1
    assert "guidance" in capsys.readouterr().err
