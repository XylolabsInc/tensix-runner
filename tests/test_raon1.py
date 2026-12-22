# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Raon-1-nano and -mini on the host: the configs' refusals, tiny synthetic exports' layout checks
and the DRAM plan of the published nano; on ttsim, a stream-mixing site and the tiny exports'
layers, unaligned prompts, routes and greedy tokens against upstream's modeling code. Those tests
take the configuration and modeling files from the Raon-1 export named by TENSIX_RUNNER_EXPORT and
skip for the other model, or for both without one."""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export

from tensix_runner import pcc
from tensix_runner.bfp import bfp, on_grid
from tensix_runner.cli import main
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, kda, raon1_pcc
from tensix_runner.models import raon1 as R
from tensix_runner.packed_export import TILE_BYTES

LATENT = [4, 8, 12, 16, 20, 24]
PUBLISHED = {
    "architectures": ["Raon1NanoForCausalLM"],
    "model_type": "raon1_nano",
    "dtype": "bfloat16",
    "hidden_size": 1536,
    "num_hidden_layers": 24,
    "num_attention_heads": 32,
    "head_dim": 128,
    "vocab_size": 259840,
    "tie_word_embeddings": True,
    "max_position_embeddings": 262144,
    "rms_norm_eps": 1e-06,
    "rope_parameters": None,
    "hidden_act": "silu",
    "intermediate_size": 6144,
    "q_lora_rank": 512,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 128,
    "qk_rope_head_dim": 64,
    "v_head_dim": 128,
    "mla_use_nope": True,
    "mla_use_output_gate": True,
    "raon_mhc_streams": 4,
    "rda_config": {
        "num_heads": 16,
        "head_dim": 128,
        "conv_kernel_size": 4,
        "full_rank_gate": True,
        "gate_lower_bound": -5.0,
        "mla_layers": LATENT,
        "rda_layers": [i for i in range(1, 25) if i not in LATENT],
    },
    "per_layer_embedding_dim": 256,
    "per_layer_embedding_layout_version": 2,
    "auto_map": {
        "AutoConfig": "configuration_raon1_nano.Raon1NanoConfig",
        "AutoModel": "modeling_raon1_nano.Raon1NanoModel",
        "AutoModelForCausalLM": "modeling_raon1_nano.Raon1NanoForCausalLM",
    },
}
# layers 0 to 2: RDA, layer 3: latent attention
TINY = {
    **PUBLISHED,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 32,
    "vocab_size": 160,
    "max_position_embeddings": 256,
    "intermediate_size": 96,
    "q_lora_rank": 32,
    "kv_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 32,
    "v_head_dim": 32,
    "rda_decay_rank": 32,
    "rda_config": {
        **PUBLISHED["rda_config"],
        "head_dim": 32,
        "mla_layers": [4],
        "rda_layers": [1, 2, 3],
    },
    "per_layer_embedding_dim": 32,
    "pad_token_id": 0,
    "eos_token_id": [2],
}
MINI_LATENT = [*LATENT, 25]
PUBLISHED_MINI = {
    **{k: v for k, v in PUBLISHED.items() if not k.startswith("per_layer")},
    "architectures": ["Raon1MiniForCausalLM"],
    "model_type": "raon1_mini",
    "activation_situ_beta": 4.0,
    "activation_situ_linear_beta": 25.0,
    "first_k_dense_replace": 1,
    "hidden_act": "situ",
    "hidden_size": 2560,
    "intermediate_size": 12032,
    "mla_latent_norm_eps": 1e-06,
    "moe_intermediate_size": 1088,
    "moe_layer_freq": 1,
    "moe_renormalize": True,
    "moe_router_activation_func": "sigmoid",
    "num_attention_heads": 40,
    "num_experts": 128,
    "num_experts_per_token": 6,
    "num_hidden_layers": 25,
    "num_shared_experts": 1,
    "q_lora_rank": 576,
    "raon_mhc_post_factor": 2.0,
    "raon_mhc_selector_eps": 1e-05,
    "rda_config": {
        **PUBLISHED["rda_config"],
        "num_heads": 40,
        "mla_layers": MINI_LATENT,
        "rda_layers": [i for i in range(1, 26) if i not in MINI_LATENT],
    },
    "rda_decay_rank": 128,
    "reasoning_effort_steering": {
        "alpha": {"high": 0.05, "low": 0.3, "max": 0, "medium": 0.1, "none": 0, "xhigh": 0.02},
        "default": "high",
        "layers": [12, 14, 16, 18, 20],
    },
    "rms_norm_eps": 1e-05,
    "routed_scaling_factor": 1.0,
    "tie_word_embeddings": False,
    "auto_map": {
        k: v.replace("nano", "mini").replace("Nano", "Mini")
        for k, v in PUBLISHED["auto_map"].items()
    },
}
# layer 0: RDA with the dense MLP; 1 and 2: RDA, 3: latent attention, all sparse, 2 steered
TINY_MINI = {
    **PUBLISHED_MINI,
    **{k: TINY[k] for k in TINY if k in PUBLISHED_MINI and TINY[k] != PUBLISHED.get(k)},
    "rda_decay_rank": 32,
    "num_attention_heads": 40,
    "rda_config": {**TINY["rda_config"], "num_heads": 40},
    "moe_intermediate_size": 32,
    "num_experts": 32,
    "num_experts_per_token": 4,
    "reasoning_effort_steering": {
        **PUBLISHED_MINI["reasoning_effort_steering"],
        "layers": [2],
    },
    "pad_token_id": 0,
    "eos_token_id": [2],
}


def grid(fmt, out_dim, in_dim, g, scale=0.1):
    """A random [out, in] bf16 matrix on fmt's grid (blocks of 16 outputs of one input)."""
    w = torch.randn(out_dim, in_dim, generator=g) * scale
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def tiny_tensors(config, seed=0):
    """{name: tensor} and quant4.json's layers of a tiny checkpoint, named as the published one."""
    c = R.Config(config)
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}

    def vector(shape, mean, spread, dtype=torch.bfloat16):
        return (mean + spread * torch.randn(shape, generator=g)).to(dtype)

    for i in range(c.layers):
        p = f"model.layers.{i}."
        packed = set(R.projections(c, i)) - {"self_attn.kv_b_proj"}
        if c.heads % 16:  # keep the short gates in BF16 in this fixture
            packed -= {"self_attn.b_proj", "self_attn.rda_w_proj"}
        layers[str(i)] = {proj: {"format": "bfp8", "online": False} for proj in sorted(packed)}
        for name, shape in R.layer_shapes(c, i).items():
            if name.endswith(".eta"):  # mostly the token's own mixing matrix, little identity
                t = vector(shape, 2.0, 0.3, torch.float32)
            elif name in ("self_attn.A_log", "self_attn.dt_bias"):
                t = vector(shape, 0.5, 0.5, torch.float32)
            elif name.endswith("e_score_correction_bias"):
                # 2 apart, more than a sigmoid's range: rounding cannot swap a row's experts
                t = 2.0 * torch.randperm(len(vector(shape, 0, 1)), generator=g).float()
            elif name.endswith("reasoning_effort_steering"):
                t = vector(shape, 0.0, 20.0, torch.float32)
            elif "raon_mhc" in name:
                t = vector(shape, 1.0 if "alpha" in name else 0.0, 1.0)
            elif "conv1d" in name:
                t = vector(shape, 0.3, 0.4)
            elif len(shape) == 1:
                t = vector(shape, 1.0, 0.1)
            else:
                fmt = "bfp8" if name.removesuffix(".weight") in packed else "bf16"
                t = grid(fmt, *shape, g)
            tensors[p + name] = t
    wide = c.layers * c.layer_dim
    tensors["model.embed_tokens.weight"] = grid("bf16", c.vocab, c.dim, g, scale=1.0)
    if wide:
        tensors["model.per_layer_inputs.table"] = grid("bf16", c.vocab, wide, g)
        tensors["model.per_layer_inputs.embedding_projection"] = grid("bfp8", wide, c.dim, g)
        tensors["model.per_layer_inputs.projection_norm.weight"] = vector((c.layer_dim,), 1.0, 0.1)
    tensors["model.norm.weight"] = vector((c.dim,), 1.0, 0.1)
    tensors["lm_head.weight"] = grid("bfp8", c.vocab, c.dim, g)
    return tensors, layers


def write_tiny(root, edit=None, config=TINY):
    tensors, layers = tiny_tensors(config)
    if edit is not None:
        edit(tensors, layers)
    extra = {"model.per_layer_inputs.embedding_projection": {"format": "bfp8", "online": False}}
    return write_export(
        root, tensors, layers, config, lm_head="bfp8", extra=extra, lm_head_tensor="lm_head.weight"
    )


def write_with_tile(root, tensors, layers, config, name, fmt, **manifest):
    """Write one zero matrix as tiles and leave the other tensors plain."""
    r, c = tensors[name].shape
    tiles = [c // 32, r // 32]
    w = torch.zeros(tiles[0] * tiles[1], TILE_BYTES[fmt], dtype=torch.uint8)
    record = {
        "format": fmt,
        "stored_shape": [r, c],
        "orientation": "transposed",
        "packed_shape": [c, r],
        "tiles": tiles,
        "bytes": w.numel(),
        "bf16_sha256": hashlib.sha256(bytes(2 * r * c)).hexdigest(),
    }
    write_export(root, {**tensors, name: w}, layers, config, **manifest)
    (root / "tensix_pack.json").write_text(
        json.dumps(
            {
                "format": "tensix-bfp-tiles",
                "format_version": 1,
                "tile": [32, 32],
                "face": [16, 16],
                "tensors": {name: record},
            }
        )
    )
    return root


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    ex = Export(write_tiny(tmp_path_factory.mktemp("raon1") / "tiny"))
    yield ex, R.Config(TINY)
    ex.close()


@pytest.fixture(scope="module", params=[TINY, TINY_MINI], ids=["nano", "mini"])
def upstream(request, tmp_path_factory):
    """A tiny export with upstream's modeling code beside its config."""
    pytest.importorskip("transformers")
    family = request.param["model_type"]
    source = Path(os.environ.get("TENSIX_RUNNER_EXPORT") or "")
    code = [f"{kind}_{family}.py" for kind in ("configuration", "modeling")]
    if not all((source / name).is_file() for name in code):
        pytest.skip(f"TENSIX_RUNNER_EXPORT is not a {family} export")
    root = write_tiny(tmp_path_factory.mktemp("raon1") / family, config=request.param)
    for name in code:
        shutil.copy(source / name, root)
    ex = Export(root)
    yield ex, R.Config(request.param)
    ex.close()


def test_published_config():
    c = R.Config(PUBLISHED)
    assert (c.dim, c.heads, c.head_dim, c.mla.heads, c.mla.head_dim) == (1536, 16, 128, 32, 192)
    assert (c.layer_dim, c.decay_rank, c.lower_bound, c.post) == (256, 128, -5.0, 2.0)
    assert (c.selector_eps, c.cache_dim) == (1e-5, 576)
    assert [i for i in range(24) if c.is_mla(i)] == [3, 7, 11, 15, 19, 23]
    assert FAMILIES["raon1_nano"] == "raon1"


def test_published_mini_config():
    c = R.Config(PUBLISHED_MINI)
    assert (c.dim, c.heads, c.mla.heads, c.experts, c.k, c.expert) == (2560, 40, 40, 128, 6, 1088)
    assert (c.situ, c.effort_scale(), c.layer_dim, c.eps) == ((4.0, 25.0), 0.05, 0, 1e-5)
    assert [i for i in range(25) if c.is_mla(i)] == [3, 7, 11, 15, 19, 23, 24]
    assert [i for i in range(25) if not c.is_sparse(i)] == [0]
    assert [i for i in range(25) if c.is_steered(i)] == [12, 14, 16, 18, 20]
    for change in (
        {"hidden_act": "silu"},
        {"moe_renormalize": False},
        {"moe_router_activation_func": "softmax"},
        {"num_shared_experts": 2},
        {"num_experts_per_token": 17},
        {"quantization_config": {"quant_method": "gptq"}},
    ):
        with pytest.raises(NotImplementedError):
            R.Config({**PUBLISHED_MINI, **change})


def test_effort_scales_follow_upstream(upstream):
    """Upstream's own set_reasoning_effort against the runner's scale, for every name."""
    ex, c = upstream
    if not c.experts:
        assert R.Config({**PUBLISHED, "raon_mhc_post_factor": 0.0}).post == 0.0
        return
    model = pcc._hf_model(ex)
    for effort in (None, "none", *c.steering["alpha"]):
        model.set_reasoning_effort(effort)
        assert model.model.layers[2].effort_alpha == c.effort_scale(effort), effort
    assert (c.effort_scale(), c.effort_scale("none"), c.effort_scale("max")) == (0.05, 0.1, 0.0)
    with pytest.raises(ValueError):
        c.effort_scale("extreme")


def test_prompt_effort_reads_the_template_s_ending(tmp_path, monkeypatch):
    class Words:
        def decode(self, ids, skip_special_tokens):
            assert not skip_special_tokens
            return "".join({1: "<think></think>\n\n", 2: "<think>\n", 3: "hi"}[i] for i in ids)

    ex = Export(write_tiny(tmp_path / "effort", config=TINY_MINI))
    try:
        assert R.prompt_effort(ex, [3, 1]) is None  # no tokenizer in the export
        (ex.root / "tokenizer.json").write_text("{}")
        ex._effort_tokenizer = Words()
        assert R.prompt_effort(ex, [3, 1]) == "none"
        assert R.prompt_effort(ex, [3, 2]) is None
        ex.reasoning_effort = "low"
        assert (R.prompt_effort(ex, [3, 2]), R.prompt_effort(ex, [1])) == ("low", "none")
        assert R.prompt_effort(ex, [1, 3]) == "low"  # an earlier turn's
    finally:
        ex.close()


@pytest.mark.parametrize("mode", ["drift", "layers", "greedy", "routes"])
def test_pcc_applies_thinking_off_to_both_models(tmp_path, monkeypatch, mode):
    (tmp_path / "tokenizer.json").touch()
    tok = SimpleNamespace(decode=lambda ids, **_: R.THINKING_OFF if ids[-1] == 1 else "decode")
    ex = SimpleNamespace(
        root=tmp_path, text_config=TINY_MINI, model_type="raon1_mini", _effort_tokenizer=tok
    )
    cfg = R.Config(TINY_MINI)
    prompt = [3] * 31 + [1]
    seen = {"reference": [], "runner": []}
    values = torch.tensor([0.0, 1.0])

    class Reference:
        def __init__(self):
            self.effort = cfg.effort_scale()
            layer = torch.nn.Identity()
            layer.moe = torch.nn.Identity()
            layer.moe.gate = lambda x: (torch.zeros(len(x), 1),)

            def forward(input_ids, **_):
                seen["reference"].append(self.effort)
                return layer(layer.moe(values.expand(1, input_ids.shape[-1], -1)))

            forward.layers = {2: layer}
            self.model = forward

        def eval(self):
            return self

        def set_reasoning_effort(self, effort):
            self.effort = cfg.effort_scale(effort)

        def __call__(self, **kw):
            return SimpleNamespace(logits=self.model(**kw), past_key_values=None)

    class Layer:
        input = None
        mlp = SimpleNamespace(effort=cfg.effort_scale())

        def prefill(self, x, p, n):
            seen["runner"].append(self.mlp.effort)
            return values.expand(1, 1, n, -1)

    class Runner(R.Raon1):
        def __init__(self):
            self.cfg, self.export, self.device = cfg, ex, None
            self.layers = {2: Layer()}

        def ids(self, x):
            return x

        embed = _streams = _from_rows = stream_rows = ids

        def greedy(self, *args):
            return [1]

        def check_decode(self, i, *args):
            return self.layers[i].prefill(None, None, 1)

        def router_ids(self, i, x):
            return [[0]] * len(x)

    def record_branches(model, layers, into):
        assert model.effort == 0.1  # the hooks capture the steering scale before the forward
        return []

    monkeypatch.setattr(pcc, "_hf_model", lambda *a, **kw: Reference())
    monkeypatch.setattr(raon1_pcc, "record_branches", record_branches)
    monkeypatch.setattr(pcc, "to_device", lambda dev, x, **kw: x)
    monkeypatch.setitem(
        sys.modules, "ttnn", SimpleNamespace(to_torch=lambda x: x, slice=lambda x, *a: x)
    )
    monkeypatch.setattr(R, "stream_mean", lambda x: x)
    runner = Runner()

    tokens = prompt + [2]  # the full reference includes a token after the template ending
    if mode == "drift":
        pcc.check_drift(runner, tokens, len(prompt))
    elif mode == "layers":
        pcc.check_layers(runner, tokens, len(prompt), [2])
        assert runner.layers[2].probe is None
    elif mode == "routes":
        pcc.check_routes(runner, tokens, len(prompt), [2])
    else:
        monkeypatch.setattr(pcc, "export_id", lambda _: "mini")
        cache = tmp_path / "greedy.pt"
        want, _ = pcc.greedy_reference(ex, prompt, 1, cache=cache)
        assert runner.prefill(prompt) == want[0]
        tok.decode = lambda *a, **kw: "thinking on"
        with pytest.raises(ValueError, match="reasoning_effort"):
            pcc.greedy_reference(ex, prompt, 1, cache=cache)
    assert seen["reference"] == [0.1]
    # the router check runs no layer on the device
    assert seen["runner"] == [0.1] * {"layers": 2, "routes": 0}.get(mode, 1)
    assert R.prompt_effort(ex, [3]) is None


def test_zero_settings_are_kept():
    c = R.Config({**PUBLISHED_MINI, "raon_mhc_post_factor": 0.0, "raon_mhc_selector_eps": 0.0})
    assert (c.post, c.selector_eps) == (0.0, 0.0)


@pytest.mark.parametrize("scales", ["uint8", "float8_e8m0fnu"])
def test_mxfp8_matrices_decode_exactly(tmp_path, scales):
    """E4M3 values with a power of two per 32 inputs, as mini stores its experts."""
    g = torch.Generator().manual_seed(2)
    name, stored = "model.layers.1.moe.experts.3.up_proj.weight", {}

    def fp8(tensors, layers):
        values = torch.randn(tensors[name].shape, generator=g).to(torch.float8_e4m3fn)
        power = torch.randint(110, 125, (len(values), values.shape[1] // 32), generator=g)
        stored.update(values=values, power=power)
        tensors[name] = values
        tensors[f"{name}_scale_inv"] = power.to(torch.uint8).view(getattr(torch, scales))
        # a bf16 matrix beside a tensor of that name is read as it is
        plain = "model.layers.1.moe.experts.4.up_proj.weight"
        tensors[f"{plain}_scale_inv"] = torch.zeros(1, dtype=torch.uint8)
        stored["plain"] = plain, tensors[plain].clone()

    ex = Export(write_tiny(tmp_path / "fp8", fp8, TINY_MINI))
    try:
        R.validate(ex, R.Config(TINY_MINI), range(4), head=True)
        w = ex.get(name)
        want = stored["values"].double() * 2.0 ** (stored["power"] - 127).repeat_interleave(32, 1)
        assert w.dtype == torch.bfloat16 and torch.equal(w.double(), want)
        plain, value = stored["plain"]
        assert torch.equal(ex.get(plain), value)
    finally:
        ex.close()


@pytest.mark.parametrize("config", [{"model_type": "qwen3"}, TINY])
def test_other_families_leave_e4m3_with_block_scales_raw(tmp_path, config):
    name = "model.layers.0.mlp.down_proj.weight"
    w = torch.ones(128, 128).to(torch.float8_e4m3fn)
    tensors = {name: w, f"{name}_scale_inv": torch.ones(1, 1)}
    ex = Export(write_export(tmp_path, tensors, {"0": {"mlp.down_proj": "bf16"}}, config))
    try:
        got = ex.get(name)
        assert got.dtype == w.dtype
        assert torch.equal(got.view(torch.uint8), w.view(torch.uint8))
    finally:
        ex.close()


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("rows", [40, 32])
def test_mini_bfp8_gates_pack_exactly(tmp_path, monkeypatch, capsys, packed, rows):
    config = {
        **TINY_MINI,
        "num_hidden_layers": 1,
        "rda_config": {**TINY_MINI["rda_config"], "num_heads": rows},
    }
    tensors, layers = tiny_tensors(config)
    names = [f"model.layers.0.{proj}.weight" for proj in R.RDA_GATES]
    b = (torch.arange(1, rows + 1)[:, None] / 64).expand(rows, config["hidden_size"])
    for proj, name, w in zip(R.RDA_GATES, names, (b, -8 * b), strict=True):
        layers["0"][proj] = {"format": "bfp8"}
        tensors[name] = w.bfloat16().contiguous()

    def write(root):
        if packed:
            return write_with_tile(
                root, tensors, layers, config, "lm_head.weight", "bfp8", lm_head="bfp8"
            )
        return write_export(root, tensors, layers, config, lm_head="bfp8")

    uploads = []

    def as_tensor(w, *, dtype, layout):
        assert dtype == "bfp8" and layout == "tile" and w.shape[-1] % 32 == 0
        return bfp(w, 7).bfloat16()

    def to_device(w, device, *, memory_config):
        assert device is rda.device and memory_config == "dram"
        uploads.append(w)
        return w

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        SimpleNamespace(
            as_tensor=as_tensor,
            to_torch=lambda w: w,
            to_device=to_device,
            bfloat4_b="bfp4",
            bfloat8_b="bfp8",
            bfloat16="bf16",
            float32="fp32",
            TILE_LAYOUT="tile",
            DRAM_MEMORY_CONFIG="dram",
        ),
    )
    monkeypatch.setattr(R.RDA, "_fused", lambda *_: None)
    monkeypatch.setattr(R, "_put", lambda *_: None)
    rda = R.RDA.__new__(R.RDA)
    rda.device = object()
    root = write(tmp_path / "exact")
    assert main(["check", str(root), "--host"]) == 0
    assert main(["check", str(root)]) == 0
    ex = Export(root)
    try:
        assert set(ex.records or {}).isdisjoint(names)
        R.validate(ex, R.Config(config), [0], head=True)
        rda._load_sides(ex, 0)
    finally:
        ex.close()
    padded_rows = 64 if rows == 40 else 32
    assert len(uploads) == 1 and rda.gate_tiles == padded_rows
    assert uploads[0].shape == (config["hidden_size"], 2 * padded_rows)
    for gate, name in zip(uploads[0].split(padded_rows, dim=1), names, strict=True):
        assert torch.equal(gate[:, :rows], tensors[name].mT)
        assert torch.count_nonzero(gate[:, rows:]) == 0

    tensors[names[1]][-1, 0] = 1 + 2**-7  # BF16, between two BFP8 values in this group
    root = write(tmp_path / "off-grid")
    for flags in (["--host"], []):
        assert main(["check", str(root), *flags]) == 1
        assert "MOVED layer 0 self_attn.rda_w_proj (bfp8)" in capsys.readouterr().out
    ex = Export(root)
    try:
        with pytest.raises(ExportError, match="rda_w_proj.weight: values are off the bfp8 grid"):
            rda._load_sides(ex, 0)
        assert len(uploads) == 1
    finally:
        ex.close()


@pytest.mark.parametrize(
    ("config", "layer", "record", "declaration"),
    [
        (TINY, 0, "self_attn.q_proj", "self_attn.q_proj"),
        (TINY_MINI, 1, "moe.experts.3.gate_proj", "moe.experts.gate_up_proj"),
    ],
)
def test_raon_refuses_tiles_in_a_different_format(tmp_path, config, layer, record, declaration):
    name = f"model.layers.{layer}.{record}.weight"
    tensors = {
        "model.layers.0.mlp.down_proj.weight": torch.zeros(32, 32, dtype=torch.bfloat16),
        name: torch.zeros(32, 32, dtype=torch.bfloat16),
    }
    layers = {"0": {"mlp.down_proj": "bf16"}}
    layers.setdefault(str(layer), {})[declaration] = "bfp4"
    root = write_with_tile(tmp_path, tensors, layers, config, name, "bfp8")
    with pytest.raises(ExportError, match="quant4.json.*bfp4.*tensix_pack.json.*bfp8") as err:
        Export(root)
    assert str(err.value).startswith(f"{name}:")


@pytest.mark.parametrize(
    ("valid", "want"),
    [
        (1, [(0, 32, 1)]),
        (31, [(0, 32, 31)]),
        (32, [(0, 32, 32)]),
        (33, [(0, 64, 33)]),
        (512, [(0, 512, 512)]),
        (513, [(0, 512, 512), (512, 544, 1)]),
        (1025, [(0, 512, 512), (512, 1024, 512), (1024, 1056, 1)]),
    ],
)
def test_rda_prefill_segments(valid, want):
    assert list(kda.prefill_segments(-(-valid // 32) * 32, valid)) == want


@pytest.mark.parametrize(
    "change",
    [
        {"hidden_act": "situ"},
        {"mla_use_nope": False},
        {"mla_use_output_gate": False},
        {"raon_mhc_streams": 2},
        {"mla_latent_norm_eps": 1e-5},
        {"per_layer_embedding_layout_version": 1},
        {"per_layer_embedding_dim": 0},
        {"intermediate_size": 6000},
        {"v_head_dim": 256},
        {"rda_config": {**PUBLISHED["rda_config"], "gate_lower_bound": None}},
        {"rda_config": {**PUBLISHED["rda_config"], "gate_lower_bound": -8.0}},
        {"rda_config": {**PUBLISHED["rda_config"], "conv_kernel_size": 3}},
        {"rda_config": {**PUBLISHED["rda_config"], "full_rank_gate": False}},
    ],
)
def test_config_refusals(change):
    with pytest.raises(NotImplementedError):
        R.Config({**PUBLISHED, **change})


def test_every_layer_needs_one_mixer():
    with pytest.raises(ExportError, match="split the layers"):
        R.Config({**PUBLISHED, "num_hidden_layers": 25})


def test_export_layout(tiny):
    ex, c = tiny
    assert (ex.model_type, ex.prefix) == ("raon1_nano", "model.")
    assert (ex.head_name, ex.head_format) == ("lm_head.weight", "bfp8")
    assert ex.formats[(3, "self_attn.kv_b_proj")] == "bf16"
    assert R.export_format(ex)(None, "inputs") == "bfp8"
    R.validate(ex, c, range(4), head=True)
    names = set()
    for layer, proj, fmt, name in ex.matrices():
        assert on_grid(ex.get(name), fmt), (layer, proj)
        names.add(name)
    assert {f"model.layers.0.{R.GATE}", "model.layers.2.self_attn.rda_w_proj.weight"} <= names
    for mode in ({"trace": True}, {"speculative": True}):
        with pytest.raises(NotImplementedError):
            check_modes(ex, **mode)


def test_one_declaration_covers_every_expert():
    out = R.complete_formats(
        {(1, "moe.experts.gate_up_proj"): "bfp4", (1, "moe.experts.down_proj"): "bfp8"}, TINY_MINI
    )
    assert out[1, "moe.experts.31.up_proj"] == out[1, "moe.experts.0.gate_proj"] == "bfp4"
    assert out[1, "moe.experts.7.down_proj"] == "bfp8"
    assert out[2, "moe.experts.7.down_proj"] == "bf16"  # layer 2 declares nothing
    assert (1, "moe.experts.gate_up_proj") not in out


def test_validation_refusals(tmp_path):
    def missing(tensors, layers):
        del tensors["model.layers.0.self_attn.rda_w_proj.weight"]

    def extra(tensors, layers):
        tensors["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(512, dtype=torch.bfloat16)

    def reshaped(tensors, layers):
        tensors["model.layers.0.mlp_raon_mhc.res.phi_z"] = torch.zeros(4, 256, dtype=torch.bfloat16)

    def mixed(tensors, layers):
        layers["0"]["self_attn.k_proj"]["format"] = "bf16"

    def unknown(tensors, layers):
        layers["3"]["self_attn.q_proj"] = {"format": "bfp8", "online": False}

    for edit, error in (
        (missing, ExportError),
        (extra, ExportError),
        (reshaped, ExportError),
        (mixed, NotImplementedError),
        (unknown, ExportError),
    ):
        ex = Export(write_tiny(tmp_path / edit.__name__, edit))
        try:
            with pytest.raises(error):
                R.validate(ex, R.Config(TINY), range(4), head=True)
        finally:
            ex.close()


def published_recipe(layer, proj):
    """The formats of Xylolabs/Raon-1-nano-Tenstorrent-Tensix's bfp8-packed export."""
    return "bf16" if proj == "self_attn.kv_b_proj" else "bfp8"


def test_published_model_fits_one_chip():
    c = R.Config(PUBLISHED)
    resident, _, _ = R.dram_plan(c, published_recipe, range(24), True, 4224, 8)
    assert 5.65e9 < resident * 8 < 6.2e9  # the packed export is 5.65 GB
    need, card, fits = R.card_budget(c, published_recipe, 4224, 32 * 2**30)
    assert fits and need < card


@pytest.mark.parametrize("scale", [0.1, 3.0])
def test_stream_chart_matches_upstream(upstream, scale):
    """The constant matrices of StreamMix against upstream's site, in torch: every entry of the
    mixing matrix, with small and with large selector outputs."""
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    ex, c = upstream
    site = get_class_from_dynamic_module(
        f"modeling_{ex.model_type}.RaonMHC", str(ex.root), local_files_only=True
    )
    m = site(
        get_class_from_dynamic_module(
            ex.config["auto_map"]["AutoConfig"], str(ex.root), local_files_only=True
        ).from_pretrained(str(ex.root))
    )
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
        s = torch.randn(1, 7, 4, c.dim, generator=g)
        flat = s.reshape(7, -1)
        _, _, want = m.route(s)
        z = flat @ m.res.phi_z.T / (flat.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()
        t = m.res.alpha_z * z + m.res.b_z
        chart, base, eye = R.chart_constants()
        e, gamma = t @ chart, m.res.eta.sigmoid()
        rho = (-e / base).amax(-1, keepdim=True).clamp_min(0)
        got = (1 - gamma) * eye + gamma * (base + e / (1 + rho))
    torch.testing.assert_close(got.view(7, 4, 4), want, rtol=1e-5, atol=1e-5)


def test_the_bar_notices_a_wrong_layer(upstream):
    """The synthetic weights must make every part matter: without one of these tensors, the layer's
    output or a branch's has to fall below the 0.999 the device tests ask of each."""
    ex, c = upstream
    tokens = [(11 * t + 5) % c.vocab for t in range(40)]
    branches, seen = {}, {}
    ref = pcc.reference(ex, tokens, [0, 1, 2, 3], branches=branches)
    whole = pcc._hf_model(ex, layers=[3])
    raon1_pcc.record_branches(whole, range(4), seen)
    model = whole.model
    for i, (x, y, p) in ref.items():
        layer, stream = model.layers[i], x.view(1, len(x), 4, c.dim)
        extra = {} if p is None else {"per_layer_input": p[None]}

        def lowest(i=i, y=y, layer=layer, stream=stream, extra=extra):
            """The lowest PCC of the layer's output and its two branches'."""
            with torch.no_grad():
                out = layer(stream, attention_mask=None, token_mask=None, cache=None, **extra)
            pairs = [(out[0].flatten(1), y)]
            pairs += [(seen[i][name], branches[i][name]) for name in ("mixer", "mlp")]
            return min(pcc.pcc(a, b) for a, b in pairs)

        assert lowest() > 0.999999
        names = ["self_attn.o_proj.weight", "self_attn.g_proj.weight"]
        if c.is_mla(i):
            names += ["self_attn.q_b_proj.weight"]
        else:
            names += [f"self_attn.{n}" for n in ("rda_w_proj.weight", "f_b_proj.weight", "dt_bias")]
        if c.is_sparse(i):
            # the router has its own test, of its choices and weights
            names += ["moe.shared_experts.down_proj.weight"]
            names += ["moe.reasoning_effort_steering"] if c.is_steered(i) else []
        else:
            names += ["mlp.down_proj.weight"]
        if c.layer_dim:
            names += ["per_layer_input_gate.projection"]
        tensors = {**dict(layer.named_parameters()), **dict(layer.named_buffers())}
        passed = {}
        for name in names:
            kept = tensors[name].detach().clone()
            tensors[name].data.zero_()
            if (r := lowest()) >= 0.999:
                passed[name] = r
            tensors[name].data.copy_(kept)
        assert not passed, (i, passed)


def test_the_site_bar_notices_a_wrong_mix(upstream):
    """A model's streams stay close to each other, so a layer's PCC says little about their mixing.
    The site test below feeds four unrelated streams: there each part of a site has to matter at
    its bar of 0.9999."""
    ex, c = upstream
    site = pcc._hf_model(ex, layers=[0]).model.layers[0].self_attn_raon_mhc
    g = torch.Generator().manual_seed(6)
    s, y = 2 * torch.randn(32, 4, c.dim, generator=g), torch.randn(32, c.dim, generator=g)

    def run():
        with torch.no_grad():
            pre, post, mix = site.route(s[None])
            read = site.aggregate(s, pre, torch.float32)
            return read, site.mix(s, y, post, mix, torch.float32)

    want = run()
    for name, value in (
        ("phi_pre", 0.0),
        ("b_pre", 0.0),
        ("phi_post", 0.0),
        ("b_post", 0.0),
        ("res.phi_z", 0.0),
        ("res.b_z", 0.0),
        ("res.eta", -8.0),
    ):
        tensor = site.get_parameter(name)
        kept = tensor.detach().clone()
        tensor.data.fill_(value)
        assert min(pcc.pcc(a, b) for a, b in zip(run(), want, strict=True)) < 0.9999, name
        tensor.data.copy_(kept)


@pytest.mark.device
def test_device_streams_match_upstream(upstream, device):
    """One site of the tiny export: its coefficients, the branch's input and the written streams."""
    import ttnn

    from tensix_runner.models import load

    ex, c = upstream
    model = load(ex, device, max_seq=64, layers=[0], head=False)
    site, mine = pcc._hf_model(ex, layers=[0]).model.layers[0].self_attn_raon_mhc, model.layers[0]
    g = torch.Generator().manual_seed(6)
    for rows in (32, 1):
        s = (2 * torch.randn(rows, 4, c.dim, generator=g)).to(torch.bfloat16).float()
        y = torch.randn(rows, c.dim, generator=g).to(torch.bfloat16).float()
        with torch.no_grad():
            want = site.route(s[None])
            read = site.aggregate(s, want[0], torch.float32)
            wrote = site.mix(s, y, want[1], want[2], torch.float32)
        logical = 1 if rows == 1 else None
        d = model._from_rows(pcc.to_device(device, s.flatten(1), logical=logical))
        pre, post, mix = mine.around_mix.route(d)
        got = [ttnn.to_torch(t).float()[..., :rows, :] for t in (pre, post, mix)]
        for a, b in zip(
            (got[0][0, :, :, 0].T, got[1][0, :, :, 0].T, got[2][..., 0].permute(2, 0, 1)),
            want,
            strict=True,
        ):
            torch.testing.assert_close(a, b, rtol=5e-3, atol=2e-3)
        x = ttnn.to_torch(mine.around_mix.read(d, pre)).float().reshape(-1, c.dim)[:rows]
        assert pcc.pcc(x, read) > 0.9999
        yd = pcc.to_device(device, y, logical=logical)
        z = model.stream_rows(mine.around_mix.write(d, yd, post, mix))
        z = ttnn.to_torch(z).float().reshape(-1, 4 * c.dim)[:rows]
        assert pcc.pcc(z, wrote.flatten(1)) > 0.9999


@pytest.mark.device
@pytest.mark.parametrize("n", [64, 2, 21, 33])
def test_layers_match_upstream(upstream, device, monkeypatch, n):
    """Each layer at PCC 0.999 against upstream: its per-layer input, a prompt of n rows (also one
    that ends inside a tile) and the next four decode steps. The longer prompts run in two
    segments."""
    import ttnn

    from tensix_runner.models import load

    ex, c = upstream
    monkeypatch.setattr(kda, "SEGMENT", 32)
    model = load(ex, device, max_seq=96, head=False)
    tokens = [(11 * t + 5) % c.vocab for t in range(n + 4)]
    branches = {}
    ref = pcc.reference(ex, tokens, [0, 1, 2, 3], branches=branches)
    for i, (x, y, p) in ref.items():
        if c.layer_dim:
            assert pcc.pcc(model.per_layer_input(i, tokens), p) >= 0.9999, i
        seen, layer = {}, model.layers[i]
        layer.probe = lambda name, t, seen=seen: seen.update({name: ttnn.to_torch(t).float()})

        def close(out, want, a, b, i=i, seen=seen):
            """The layer's rows and each branch's own output, which the residual cannot hide."""
            rows = ttnn.to_torch(out).float().reshape(-1, 4 * c.dim)[: b - a]
            assert pcc.pcc(rows, want[a:b]) >= 0.999, (i, a)
            for name, t in seen.items():
                got, right = t.reshape(-1, c.dim)[: b - a], branches[i][name]
                r, error = pcc.pcc(got, right[a:b]), (got - right[a:b]).norm(dim=1).max()
                # a row where the branch adds next to nothing: upstream's own bf16 rounding takes
                # one such row to 0.992, so there the error counts against a usual row
                assert r >= 0.999 or error <= 0.01 * right.norm(dim=1).median(), (i, name, a, r)
            assert set(seen) == {"mixer", "mlp"}

        close(model.check_prefill(i, pcc.to_device(device, x[:n]), tokens[:n]), y, 0, n)
        for t in range(n, n + 4):
            row = pcc.to_device(device, x[t : t + 1], logical=1)
            close(model.check_decode(i, row, tokens[t], t), y, t, t + 1)
    sparse = [i for i in range(c.layers) if c.is_sparse(i)]
    if sparse:
        routes = pcc.check_routes(model, tokens, n // 32 * 32, sparse, log=print)
        assert all(same == total for same, total, _ in routes.values()), routes


@pytest.mark.device
def test_routes_depend_on_the_logits(upstream, tmp_path, device):
    """With biases far smaller than the sigmoids' spread, the router's matrix picks the experts:
    also in a model cut before its first layer with latent attention."""
    import ttnn

    from tensix_runner.models import load

    ex, c = upstream
    if not c.experts:
        pytest.skip("nano routes nothing")

    def small_biases(tensors, layers):
        g = torch.Generator().manual_seed(8)
        for name, t in tensors.items():
            if name.endswith("e_score_correction_bias"):
                t.copy_(0.02 * torch.randn(t.shape, generator=g))

    root = write_tiny(tmp_path / "routes", small_biases, TINY_MINI)
    for file in ex.root.glob("*_raon1_mini.py"):
        shutil.copy(file, root)
    other = Export(root)
    try:
        model = load(other, device, max_seq=64, layers=[1], head=False)
        tokens = [(11 * t + 5) % c.vocab for t in range(36)]
        ids = {tuple(row) for row in pcc.route_reference(other, tokens, [1])[1][1]}
        assert len(ids) > 10  # the tokens choose, not the biases
        same, total, first = pcc.check_routes(model, tokens, 32, [1], log=print)[1, "routes"]
        assert same == total == 36, first
        gate = pcc._hf_model(other, layers=[1]).model.layers[1].moe.gate
        x = torch.randn(32, c.dim, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
        with torch.no_grad():
            want_ids, want = gate(x.float())
        ids, w = model.layers[1].mlp.select(pcc.to_device(device, x.float()))
        ids = ttnn.to_torch(ttnn.typecast(ids, ttnn.uint32)).reshape(32, -1)[:, : c.k].long()
        w = ttnn.to_torch(w).float().reshape(32, -1)[:, : c.k]
        full = [
            torch.zeros(32, c.experts).scatter_(1, a, b) for a, b in ((ids, w), (want_ids, want))
        ]
        torch.testing.assert_close(*full, rtol=1e-4, atol=1e-5)
    finally:
        other.close()


@pytest.mark.device
@pytest.mark.parametrize("b", [0.0, 100.0, -30.0, -59.0, -61.0, -150.0, -1000.0])
def test_write_ratio_is_finite(device, b):
    import ttnn

    w = torch.linspace(-6, 6, 32)
    log_sigmoid, base = torch.nn.functional.logsigmoid, torch.tensor(b).double()
    want = torch.exp(log_sigmoid(base + w) - log_sigmoid(base)).float()
    x = _put(device, torch.full((1, 1, 1, 32), b))
    got = ttnn.to_torch(R.write_ratio(x, _put(device, w[None, None, None])))
    torch.testing.assert_close(got.float().reshape(-1), want, rtol=2e-4, atol=1e-6)


@pytest.mark.device
def test_thinking_off_changes_the_effort(upstream, device, monkeypatch):
    """A prompt whose thinking is off steers at upstream's "none" strength, not at the default,
    and matches upstream's MoE output only there."""
    import ttnn

    from tensix_runner.models import load

    ex, c = upstream
    if not c.experts:
        pytest.skip("nano has no effort vector")
    model = load(ex, device, max_seq=64, head=False)
    tokens = [(11 * t + 5) % c.vocab for t in range(32)]
    outs, seen = {}, {}
    model.layers[2].probe = lambda name, t: seen.update({name: ttnn.to_torch(t).float()})
    try:
        for effort in ("none", None, "low", "max"):
            model.set_reasoning_effort(effort)
            branches = {}
            ref = pcc.reference(ex, tokens, [2], branches=branches)
            model.check_prefill(2, pcc.to_device(device, ref[2][0]), tokens)
            outs[effort] = seen["mlp"].reshape(-1, c.dim)[:32]
            for other, y in outs.items():
                assert (pcc.pcc(y, branches[2]["mlp"]) >= 0.999) == (other == effort), (
                    effort,
                    other,
                )
    finally:
        ex.reasoning_effort = None


def _put(device, t):
    import ttnn

    return ttnn.from_torch(t.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.device
def test_greedy_and_sampled_tokens(upstream, device):
    from tensix_runner.generate import Sampling
    from tensix_runner.models import load

    ex, _ = upstream
    model = load(ex, device, max_seq=64)
    # Rounding grows through a random model: upstream with bf16 activations moves these logits by up
    # to 0.2 standard deviations. Take a prompt whose best logits lead by twice that.
    for seed in range(400):
        tokens = [(31 * seed + (11 + seed) * t * t + 5) % 157 + 1 for t in range(8)]
        want, logits = pcc.greedy_reference(ex, tokens, 4)
        best = [row.topk(2).values for row in logits]
        if min(float((top[0] - top[1]) / row.std()) for top, row in zip(best, logits)) > 0.4:
            break
    else:
        pytest.fail("every prompt has a near tie")
    got = [model.prefill(tokens)]
    got += [model.decode(want[t], len(tokens) + t) for t in range(3)]
    _, _, wrong = pcc.compare_greedy(got, want, logits)
    assert not wrong, (got, want)
    with pytest.raises(ValueError, match="RDA's states"):
        model.decode(want[0], len(tokens))
    # a second prompt starts from empty states; one candidate leaves the sampler no choice
    pick = model.sampler(Sampling(temperature=1.0, top_k=1, seed=3))
    again = [model.prefill(tokens, sample=pick), model.decode(want[0], len(tokens), sample=pick)]
    assert again == got[:2]
    with pytest.raises(NotImplementedError):
        model.verify([1, 2], 9)


@pytest.mark.device
def test_device_refusals(tiny, device, monkeypatch):
    import ttnn

    from tensix_runner import kernels

    ex, _ = tiny
    with pytest.raises(NotImplementedError, match="trace"):
        R.Raon1(ex, device, max_seq=64, trace=True)
    with pytest.raises(ValueError):
        R.Raon1(ex, device, max_seq=512)
    with monkeypatch.context() as m:  # latent decode has no other path here
        m.delattr(ttnn.transformer, "paged_flash_multi_latent_attention_decode")
        with pytest.raises(NotImplementedError, match="paged flash MLA"):
            R.Raon1(ex, device, max_seq=64, layers=[3], head=False)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    with pytest.raises(NotImplementedError, match="kernels"):
        R.Raon1(ex, device, max_seq=64)
