# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host CPU tests for the Kolibri-1.1 / Bienenelfe-1.1 tensix-runner module (kolibri.py),
registration in models/__init__.py and export.py, and moe8.route_reference sigmoid_logit_add."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from conftest import write_export

from tensix_runner import kernels, ops
from tensix_runner.bfp import bfp
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, load
from tensix_runner.models import kolibri as K
from tensix_runner.models.kolibri_ref import nvfp4_fake_quantize, sigmoid_logit_add_route


def _published_config():
    """Full 50-layer Kolibri-1.1 / Bienenelfe-1.1 config from maker/config.json."""
    kv_sources = list(range(50))
    for i in (9, 14, 49):
        kv_sources[i] = 4
    for i in (34, 39, 44):
        kv_sources[i] = 29
    return {
        "architectures": ["Kolibri1_1ForCausalLM"],
        "model_type": "kolibri1_1",
        "hidden_size": 2560,
        "num_hidden_layers": 50,
        "num_attention_heads": 48,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "hidden_act": "silu",
        "max_position_embeddings": 262144,
        "rms_norm_eps": 1e-6,
        "vocab_size": 128000,
        "rope_theta": 10000.0,
        "use_sliding_window": True,
        "sliding_window": 513,
        "layer_types": [
            "indexed_attention" if i % 5 == 4 else "sliding_attention" for i in range(50)
        ],
        "kv_source_layers": kv_sources,
        "index_layers": [4, 14, 19, 29],
        "index_topk": 2048,
        "index_pool_size": 16384,
        "index_compression": 16,
        "index_num_local_tokens": 128,
        "index_num_sink_tokens": 8,
        "index_num_heads": 12,
        "mlp_only_layers": [0, 1],
        "mlp_only_intermediate_size": 3584,
        "num_experts": 384,
        "num_experts_per_tok": 6,
        "moe_intermediate_size": 512,
        "shared_expert_intermediate_size": 512,
        "norm_topk_prob": False,
        "tie_word_embeddings": False,
        "pad_token_id": 127901,
    }


TINY = {
    "architectures": ["Kolibri1_1ForCausalLM"],
    "model_type": "kolibri1_1",
    "hidden_size": 128,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "head_dim": 32,
    "hidden_act": "silu",
    "max_position_embeddings": 4096,
    "rms_norm_eps": 1e-6,
    "vocab_size": 128,
    "rope_theta": 10000.0,
    "use_sliding_window": True,
    "sliding_window": 513,
    "layer_types": [
        "sliding_attention",
        "sliding_attention",
        "indexed_attention",
        "indexed_attention",
    ],
    "kv_source_layers": [0, 1, 2, 2],
    "index_layers": [2],
    "index_topk": 2048,
    "index_pool_size": 16384,
    "index_compression": 16,
    "index_num_local_tokens": 128,
    "index_num_sink_tokens": 8,
    "index_num_heads": 1,
    "mlp_only_layers": [0],
    "mlp_only_intermediate_size": 128,
    "num_experts": 32,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 128,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": False,
    "tie_word_embeddings": False,
    "pad_token_id": 0,
}


def _grid(fmt, out_dim, in_dim, g):
    w = torch.randn(out_dim, in_dim, generator=g) * 0.1
    if fmt == "bf16":
        return w.to(torch.bfloat16)
    return bfp(w.T.contiguous(), {"bfp4": 3, "bfp8": 7}[fmt]).T.contiguous().to(torch.bfloat16)


def _tiny_tensors(c, *, compact_manifest=True, expert_fmt="bfp8", seed=0):
    g = torch.Generator().manual_seed(seed)
    tensors, layers = {}, {}
    for i in range(c.layers):
        p = f"model.layers.{i}."
        layers[str(i)] = {}
        for name, (shape, dtype) in K.layer_shapes(c, i).items():
            if dtype == "F32":
                tensors[p + name] = torch.randn(shape, generator=g) * 0.05
            elif len(shape) == 1:
                tensors[p + name] = (1.0 + 0.05 * torch.randn(shape, generator=g)).to(
                    torch.bfloat16
                )
            elif name == "mlp.gate.weight":
                tensors[p + name] = _grid("bf16", *shape, g)
            else:
                is_exp = name.startswith("mlp.experts.")
                fmt = expert_fmt if is_exp else "bfp8"
                tensors[p + name] = _grid(fmt, *shape, g)
                proj = name.removesuffix(".weight")
                if compact_manifest and is_exp:
                    compact_key = f"mlp.experts.{proj.split('.')[-1]}"
                    layers[str(i)][compact_key] = {"format": fmt, "online": False}
                else:
                    layers[str(i)][proj] = {"format": fmt, "online": False}
    tensors["model.embed_tokens.weight"] = _grid("bf16", c.vocab, c.dim, g)
    tensors["model.norm.weight"] = torch.ones(c.dim, dtype=torch.bfloat16)
    tensors["lm_head.weight"] = _grid("bfp8", c.vocab, c.dim, g)
    return tensors, layers


@pytest.fixture
def tiny_export(tmp_path):
    c = K.Config(TINY)
    tensors, layers = _tiny_tensors(c, compact_manifest=True)
    root = write_export(
        tmp_path / "kolibri_tiny",
        tensors,
        layers,
        TINY,
        lm_head="bfp8",
        lm_head_tensor="lm_head.weight",
    )
    return root, c, tensors


def _fake_tensor(shape, dtype="bf16", mc="dram"):
    t = SimpleNamespace(
        shape=tuple(shape),
        padded_shape=tuple(shape),
        dtype=dtype,
        layout="tile",
        _mc=mc,
    )
    t.memory_config = lambda: SimpleNamespace(
        buffer_type=t._mc, is_sharded=lambda: False, memory_layout="interleaved"
    )
    t.device = lambda: None
    return t


def _fake_ttnn(calls=None):
    """Minimal fake ttnn module matching the runner's existing host test stubs."""
    ttnn = MagicMock()
    ttnn.bfloat16 = "bf16"
    ttnn.bfloat8_b = "bfp8"
    ttnn.bfloat4_b = "bfp4"
    ttnn.float32 = "f32"
    ttnn.uint16 = "u16"
    ttnn.uint32 = "u32"
    ttnn.int32 = "i32"
    ttnn.TILE_LAYOUT = "tile"
    ttnn.ROW_MAJOR_LAYOUT = "rm"
    ttnn.TensorMemoryLayout.INTERLEAVED = "interleaved"
    ttnn.DRAM_MEMORY_CONFIG = SimpleNamespace(
        buffer_type="dram", memory_layout="interleaved", is_sharded=lambda: False
    )
    ttnn.L1_MEMORY_CONFIG = SimpleNamespace(
        buffer_type="l1", memory_layout="interleaved", is_sharded=lambda: False
    )
    ttnn.BufferType.DRAM = "dram"
    ttnn.BufferType.L1 = "l1"
    ttnn.BufferType.L1_SMALL = "l1_small"
    ttnn.device.Arch.BLACKHOLE = "blackhole"
    ttnn.device.Arch.WORMHOLE_B0 = "wormhole_b0"
    ttnn.device.get_max_worker_l1_unreserved_size.side_effect = lambda *a: 1536 * 1024
    ttnn.get_allocator_base_address.side_effect = lambda *a: 0
    ttnn.get_dram_alignment.side_effect = lambda: 64
    ttnn.MathFidelity.HiFi4 = "hifi4"
    ttnn.MathFidelity.HiFi2 = "hifi2"
    ttnn.MathFidelity.LoFi = "lofi"
    ttnn.Topology.Linear = "linear"
    ttnn.Topology.Ring = "ring"

    def record(name, *args, **kw):
        if calls is not None:
            calls.append((name, args, kw))

    def _from_torch(t, **kw):
        return _fake_tensor(t.shape, kw.get("dtype", "bf16"))

    ttnn.from_torch.side_effect = _from_torch
    ttnn.as_tensor.side_effect = _from_torch
    ttnn.zeros.side_effect = lambda shape, **kw: _fake_tensor(shape, kw.get("dtype", "bf16"))
    ttnn.empty.side_effect = lambda shape, **kw: _fake_tensor(shape, kw.get("dtype", "bf16"))
    ttnn.to_device.side_effect = lambda t, dev, **kw: t
    ttnn.deallocate.side_effect = lambda t: None
    ttnn.get_memory_view.side_effect = lambda dev, buf: SimpleNamespace(
        total_bytes_free_per_bank=4 * (1 << 30),
        largest_contiguous_bytes_free_per_bank=4 * (1 << 30),
        total_bytes_per_bank=1536 * 1024,
        block_table=[],
    )
    ttnn.to_memory_config.side_effect = lambda t, mc: t
    ttnn.to_layout.side_effect = lambda t, layout: t
    ttnn.interleaved_to_sharded.side_effect = lambda t, mc: t
    ttnn.sharded_to_interleaved.side_effect = lambda t, mc: t
    ttnn.typecast.side_effect = lambda t, dt: _fake_tensor(t.shape, dt)
    ttnn.reshape.side_effect = lambda t, shape, *a: _fake_tensor(shape, t.dtype)
    ttnn.unsqueeze_to_4D.side_effect = lambda t: _fake_tensor(
        (1,) * max(0, 4 - len(t.shape)) + tuple(t.shape), t.dtype
    )

    def transpose(t, d0, d1):
        shape = list(t.shape)
        shape[d0], shape[d1] = shape[d1], shape[d0]
        return _fake_tensor(shape, t.dtype)

    ttnn.transpose.side_effect = transpose
    ttnn.slice.side_effect = lambda t, s, e: _fake_tensor([b - a for a, b in zip(s, e)], t.dtype)
    ttnn.add.side_effect = lambda a, b, **kw: (
        record("add", a, b, **kw),
        _fake_tensor(a.shape, a.dtype),
    )[1]
    ttnn.sigmoid.side_effect = lambda a: (record("sigmoid", a), _fake_tensor(a.shape, a.dtype))[1]
    ttnn.gather.side_effect = lambda a, dim, idx: (
        record("gather", a, dim, idx),
        _fake_tensor(idx.shape, a.dtype),
    )[1]
    ttnn.topk.side_effect = lambda a, k, **kw: (
        record("topk", a, k, **kw),
        (
            _fake_tensor((*a.shape[:-1], k), a.dtype),
            _fake_tensor((*a.shape[:-1], k), "u16"),
        ),
    )[1]
    ttnn.experimental.rotary_embedding_hf.side_effect = lambda t, cos, sin, **kw: (
        record("rope", t.shape, **kw),
        _fake_tensor(t.shape, t.dtype),
    )[1]
    ttnn.transformer.scaled_dot_product_attention.side_effect = lambda q, k, v, **kw: (
        record("sdpa", q.shape, k.shape, **kw),
        _fake_tensor(q.shape, q.dtype),
    )[1]
    ttnn.transformer.paged_scaled_dot_product_attention_decode.side_effect = lambda q, k, v, **kw: (
        record("paged_sdpa_decode", q.shape, **kw),
        _fake_tensor(q.shape, q.dtype),
    )[1]
    ttnn.experimental.paged_fill_cache.side_effect = lambda cache, x, pt, **kw: record(
        "paged_fill_cache"
    )
    ttnn.experimental.paged_update_cache.side_effect = lambda k, kx, **kw: record(
        "paged_update_cache"
    )
    ttnn.all_gather.side_effect = lambda t, dim=3, **kw: (
        record("all_gather", t.shape, dim=dim),
        _fake_tensor((*t.shape[:dim], t.shape[dim] * 4, *t.shape[dim + 1 :]), t.dtype),
    )[1]
    ttnn.linear.side_effect = lambda x, w, **kw: (
        record("linear", x.shape, getattr(w, "shape", None), **kw),
        _fake_tensor((*x.shape[:-1], w.shape[-1]), kw.get("dtype", x.dtype)),
    )[1]
    ttnn.embedding.side_effect = lambda ids, table, **kw: _fake_tensor(
        (ids.shape[0], ids.shape[1], table.shape[-1]), "bf16"
    )
    ttnn.argmax.side_effect = lambda t, dim=3, **kw: _fake_tensor((1, 1, 1, 1), "u32")
    ttnn.to_torch.side_effect = lambda t, **kw: torch.zeros(t.shape, dtype=torch.int64)
    return ttnn


def _fake_device(n_chips=1):
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=10, y=11),
        dram_grid_size=lambda: SimpleNamespace(x=8, y=1),
        arch=lambda: "blackhole",
        get_num_devices=lambda: n_chips,
    )
    return dev


# --- 1. Registration, Config, and Stage-1 max_seq refusal ---------------------------------------


def test_registration_and_modes():
    assert FAMILIES["kolibri1_1"] == "kolibri"
    assert FAMILIES["bienenelfe1_1"] == "kolibri"
    # Existing families remain untouched.
    assert FAMILIES["qwen3"] == "qwen3"
    assert FAMILIES["minicpm5_moe"] == "minicpm5"
    assert FAMILIES["glm4_moe_lite"] == "glm47"
    assert FAMILIES["gemma4"] == "gemma4"

    for mt in ("kolibri1_1", "bienenelfe1_1"):
        ex = SimpleNamespace(model_type=mt)
        check_modes(ex, trace=False, speculative=False)
        with pytest.raises(NotImplementedError, match=mt):
            check_modes(ex, trace=True)
        with pytest.raises(NotImplementedError, match=mt):
            check_modes(ex, speculative=True)


def test_published_config_and_stage1_max_seq_refusal():
    c = K.Config(_published_config())
    assert (c.layers, c.dim, c.heads, c.kv_heads, c.head_dim) == (50, 2560, 48, 4, 128)
    assert (c.experts, c.k, c.expert, c.shared, c.dense) == (384, 6, 512, 512, 3584)
    assert c.window == 513 and c.norm is False and c.scale == 1.0
    assert c.attention_scale == pytest.approx(128**-0.5)
    assert c.dense_limit == 2184
    assert sum(1 for i in range(50) if c.kv_source(i) == i) == 44
    assert [i for i in range(50) if c.kv_source(i) != i] == [9, 14, 34, 39, 44, 49]

    # Tile-aligned contexts up to dense_limit (2176 <= 2184) are accepted.
    c.check_max_seq(1024)
    c.check_max_seq(2176)

    # Longer --max-seq is refused with one clear sentence.
    with pytest.raises(NotImplementedError) as exc_info:
        c.check_max_seq(2208)
    msg = str(exc_info.value)
    assert "2184" in msg and "2208" in msg
    assert "\n" not in msg and msg.endswith(".") and ". " not in msg
    assert msg.replace("Kolibri-1.1", "").count(".") == 1

    # Non-multiple of 32 is refused with ValueError.
    with pytest.raises(ValueError, match="multiple of 32"):
        c.check_max_seq(2184)


@pytest.mark.parametrize(
    "change,err",
    [
        ({"tie_word_embeddings": True}, NotImplementedError),
        ({"hidden_act": "gelu"}, NotImplementedError),
        ({"attention_bias": True}, NotImplementedError),
        ({"num_experts_per_tok": 17}, NotImplementedError),
        ({"sliding_window": 0}, NotImplementedError),
        ({"kv_source_layers": [0] * 50}, ExportError),
        ({"index_layers": [9, 14, 19, 29]}, ExportError),
    ],
)
def test_config_refusals(change, err):
    with pytest.raises(err):
        K.Config({**_published_config(), **change})


# --- 2. Export layout, compact manifest expansion, and validation -------------------------------


def test_export_compact_manifest_and_validation(tiny_export):
    root, c, _ = tiny_export
    ex = Export(root)
    try:
        assert ex.model_type == "kolibri1_1" and ex.prefix == "model."
        assert ex.head_name == "lm_head.weight" and ex.head_format == "bfp8"
        # Compact mlp.experts.{gate,up,down}_proj expanded to all 32 experts.
        assert ex.formats[(1, "mlp.experts.31.down_proj")] == "bfp8"
        assert (3, "self_attn.k_proj") not in ex.formats
        assert (3, "self_attn.v_proj") not in ex.formats
        K.validate(ex, c, [0, 1, 2, 3], head=True)
        # Subset containing donor layer 2 and borrower layer 3 validates cleanly.
        K.validate(ex, c, [2, 3], head=False)
        # Subset with borrower layer 3 without donor layer 2 is refused.
        with pytest.raises(ValueError, match="borrows KV from layer 2"):
            K.validate(ex, c, [0, 3], head=False)
    finally:
        ex.close()


def test_validation_refusals(tmp_path):
    c = K.Config(TINY)

    def make_bad(name, edit):
        tensors, layers = _tiny_tensors(c, compact_manifest=True)
        edit(tensors, layers)
        return Export(
            write_export(
                tmp_path / name,
                tensors,
                layers,
                TINY,
                lm_head="bfp8",
                lm_head_tensor="lm_head.weight",
            )
        )

    def bad_bias_dtype(tensors, layers):
        tensors["model.layers.1.moe.router.expert_bias"] = tensors[
            "model.layers.1.moe.router.expert_bias"
        ].to(torch.bfloat16)

    def missing_norm(tensors, layers):
        del tensors["model.layers.0.post_attn_norm.weight"]

    def extra_k_on_shared(tensors, layers):
        tensors["model.layers.3.self_attn.k_proj.weight"] = torch.zeros(
            128, 128, dtype=torch.bfloat16
        )

    def proj_bias(tensors, layers):
        tensors["model.layers.0.self_attn.q_proj.bias"] = torch.zeros(128, dtype=torch.bfloat16)

    for name, edit, err in (
        ("bad_bias_dtype", bad_bias_dtype, ExportError),
        ("missing_norm", missing_norm, ExportError),
        ("extra_k_on_shared", extra_k_on_shared, ExportError),
        ("proj_bias", proj_bias, NotImplementedError),
    ):
        ex = make_bad(name, edit)
        try:
            with pytest.raises(err):
                K.validate(ex, c, [0, 1, 2, 3], head=True)
        finally:
            ex.close()

    # Missing quant4.json is refused by Export.
    root = tmp_path / "no_q4"
    tensors, layers = _tiny_tensors(c)
    write_export(root, tensors, layers, TINY, lm_head="bfp8")
    (root / "quant4.json").unlink()
    with pytest.raises(ExportError, match="requires quant4.json"):
        Export(root)


# --- 3. 4-chip DRAM plan ------------------------------------------------------------------------


def test_published_dram_plan_fits_4_chips_bfp8():
    c = K.Config(_published_config())
    fmt = lambda layer, proj: "bfp8"
    res4, peak4, _ = K.dram_plan(
        c, fmt, range(c.layers), True, 2176, banks=8, n_chips=4, use_kernels=True
    )
    total_4_per_chip = (res4 + peak4) * 8
    # 4 chips All-BFP8 must fit comfortably inside 28 GB usable DRAM per Blackhole chip.
    assert 18 * (1 << 30) < res4 * 8 < 21 * (1 << 30)
    assert total_4_per_chip < 28 * 10**9

    # 1 chip All-BFP8 exceeds 32 GB.
    res1, _, _ = K.dram_plan(
        c, fmt, range(c.layers), True, 2176, banks=8, n_chips=1, use_kernels=True
    )
    assert res1 * 8 > 70 * (1 << 30)


def test_dram_plan_matches_moe8_rotated_bank_pack():
    """Verify 4-chip BFP8 dram_plan matches moe8._pack_host rotated bank layout with zero 2x waste."""
    c = K.Config(_published_config())
    fmt = lambda layer, proj: "bfp8"
    # Single MoE layer (layer 4): I_loc = 128 (4 tiles) across 8 banks -> 192 pairs/bank across 384 experts.
    res_k, _, _ = K.dram_plan(c, fmt, [4], False, 32, banks=8, n_chips=4, use_kernels=True)
    res_s, _, _ = K.dram_plan(c, fmt, [4], False, 32, banks=8, n_chips=4, use_kernels=False)
    # Kernel pack adds gu_table (3072 B/bank) and drops StockExperts numbers vector (8192 B/bank);
    # gu_data (33,423,360 B/bank) + dn_data (16,711,680 B/bank) equals raw interleaved expert tile bytes.
    assert res_k - res_s == 3072 - 8192


# --- 4. Fake-ttnn 4-chip TP4 load and prefill/decode flow ---------------------------------------


def test_four_chip_tp4_load_and_sharding(tiny_export, monkeypatch):
    """Verify 4-chip TP4 weight sharding, KV sharing, and moe8 pack_experts wiring."""
    root, _c, _tensors = tiny_export
    calls = []
    ttnn = _fake_ttnn(calls)
    dev = _fake_device(n_chips=4)
    pack_calls = []

    class FakeWeight:
        def __init__(self, device, w, fmt, interleaved=False, mesh_axis="col"):
            self.device = device
            self.w = w
            self.fmt = fmt
            self.mesh_axis = mesh_axis
            self.mesh_split = mesh_axis != "none"

        @classmethod
        def glu_fused(cls, device, gate, up, fmt):
            obj = cls(device, (gate, up), fmt, mesh_axis="col")
            obj.is_glu = True
            return obj

        def call_glu(self, x, fid, act, mc):
            return _fake_tensor((*x.shape[:-1], self.w[0].shape[0] // 4), "bf16")

        def __call__(self, x, fid, mc, out32=False):
            out_n = self.w.shape[0] // 4 if self.mesh_axis == "col" else self.w.shape[0]
            return _fake_tensor((*x.shape[:-1], out_n), "f32" if out32 else "bf16")

    def fake_pack_experts(model, specs, layer=None, dtype=None):
        pack_calls.append((layer, dtype, len(specs)))
        return {
            "E": model.cfg.experts,
            "H": model.cfg.dim,
            "I": model.cfg.expert // 4,
            "banks": 8,
            "cpb": 2,
            "mesh_tp": True,
            "dtype": dtype,
        }

    fake_moe8 = SimpleNamespace(
        route=MagicMock(),
        gate_up=MagicMock(return_value=_fake_tensor((1, 1, 1, 64))),
        down=MagicMock(return_value=_fake_tensor((1, 1, 1, 128))),
        gate_up_rows=MagicMock(return_value=_fake_tensor((1, 1, 32, 64))),
        down_rows=MagicMock(return_value=_fake_tensor((1, 1, 32, 128))),
        gu_groups=lambda it, banks: (1, 2),
    )
    fake_moe_pkg = SimpleNamespace(moe8=fake_moe8)

    ex = Export(root)
    try:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "ttnn", ttnn)
            m.setitem(sys.modules, "moe", fake_moe_pkg)
            m.setitem(sys.modules, "moe.moe8", fake_moe8)
            m.setattr(kernels, "enabled", lambda: True)
            m.setattr(kernels, "fast_linear_mod", lambda: object())
            m.setattr(kernels, "decode_scope", lambda d: lambda _: nullcontext())
            m.setattr(kernels, "Weight", FakeWeight)
            m.setattr(ops, "norm_weight", lambda d, w: _fake_tensor(w.shape, "bf16"))
            m.setattr(ops, "all_reduce_fast", lambda y, **kw: y)
            from tensix_runner.models import glm47_moe

            m.setattr(glm47_moe, "pack_experts", fake_pack_experts)

            model = load(ex, dev, max_seq=64, head=True)

            assert isinstance(model, K.Kolibri)
            assert model.n_chips == 4
            assert model.kv_consumers == {2}
            assert model.kv_last_consumer == {2: 3}

            # Layer 0 (sliding, dense, own KV): 1 Q head + 1 KV head per chip.
            l0 = model.layers[0]
            assert l0.head_sharded is True
            assert (l0.local_heads, l0.local_kv_heads) == (1, 1)
            assert l0.rotary is True and l0.window == 513
            assert l0.kv is not None
            assert isinstance(l0.wq, FakeWeight) and l0.wq.w.shape == (4 * (32 + 64), 128)
            assert isinstance(l0.wo, FakeWeight) and l0.wo.mesh_axis == "row"
            assert isinstance(l0.mlp, ops.SwiGLU)

            # Layer 2 (indexed, MoE, own KV): NoPE, no window, BFP8 TP4 moe8 pack.
            l2 = model.layers[2]
            assert l2.rotary is False and l2.window is None and l2.kv is not None
            assert l2.mlp.kernel is True and l2.mlp.experts.pack["mesh_tp"] is True
            assert l2.mlp.router.mesh_axis == "none"

            # Layer 3 (indexed, MoE, shares KV from layer 2): Q-only col-sharded, no kv/k_norm.
            l3 = model.layers[3]
            assert l3.kv is None and l3.k_norm is None and l3.src == 2
            assert model.kv_source(3) == 2
            assert isinstance(l3.wq, FakeWeight) and l3.wq.w.shape == (128, 128)

            # Three MoE layers (1, 2, 3) packed in BFP8.
            assert pack_calls == [(1, "bfp8", 96), (2, "bfp8", 96), (3, "bfp8", 96)]

            # Verify logits all-gathers sharded FP32 head outputs on 4 chips.
            h = _fake_tensor((1, 1, 1, 128), "bf16")
            logits = model.logits(h)
            assert logits.shape == (1, 1, 1, 128)
            assert any(name == "all_gather" for name, _, _ in calls)

            # Verify kernel routing passes kind="sigmoid_logit_add", norm=False, scale=1.0.
            l2.mlp.select(_fake_tensor((1, 1, 1, 128), "bf16"))
            assert fake_moe8.route.called
            _, rkw = fake_moe8.route.call_args
            assert rkw["kind"] == "sigmoid_logit_add"
            assert rkw["norm"] is False
            assert rkw["scale"] == 1.0
    finally:
        ex.close()


def test_stored_expert_tiles(tiny_export, tmp_path):
    """The stored tiles of a layer's experts, split over two chips, hold the values the decoding path packs."""
    from packed_twin import dict_formats, pack_twin, positive_zeros

    from tensix_runner.models import glm47_moe
    from tensix_runner.packed_export import _matrix

    root, c, _ = tiny_export
    dict_formats(root)
    positive_zeros(root)
    pack_twin(root, tmp_path / "packed")
    ex, plain = Export(tmp_path / "packed"), Export(root)
    keys = [f"mlp.experts.{e}.{proj}.weight" for e in range(c.experts) for proj in K.GLU]
    specs = {key: SimpleNamespace(name=f"{ex.prefix}layers.1.{key}") for key in keys}
    fmt = ex.records[specs[keys[0]].name]["format"]
    other = "bfp4" if fmt == "bfp8" else "bfp8"
    gu, down = glm47_moe.expert_values(plain, specs, c)
    up, gate = gu.chunk(2, dim=2)

    def values(a):
        rows, cols = a.shape[:2]
        tiles = torch.from_numpy(a.reshape(rows * cols, -1).copy())
        return _matrix(tiles, fmt, (rows * 32, cols * 32))

    parts = glm47_moe.stored_expert_tiles(ex, specs, c, fmt, 2)
    for k, (want, axis) in enumerate(((gate, 1), (up, 1), (down, 0))):
        for e in range(c.experts):
            got = torch.cat([values(part[k][e]) for part in parts], dim=axis)
            assert torch.equal(got.narrow(axis, 0, c.expert), want[e])
            assert not got.narrow(axis, c.expert, got.shape[axis] - c.expert).any()
    assert glm47_moe.stored_expert_tiles(ex, specs, c, other) is None
    assert glm47_moe.stored_expert_tiles(plain, specs, c, fmt) is None
    ex.records[specs[keys[0]].name]["bf16_sha256"] = "0" * 64
    with pytest.raises(ExportError, match="bf16_sha256"):
        glm47_moe.stored_expert_tiles(ex, specs, c, fmt)


def _torch_ttnn():
    """The ttnn ops of `nvfp4_round` on torch tensors, bf16 comparisons returning bf16 ones and zeros."""

    def compare(op):
        return lambda a, b: op(a, b).to(a.dtype)

    return SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        reshape=lambda x, shape: x.reshape(tuple(shape)),
        abs=torch.abs,
        neg=torch.neg,
        max=lambda x, dim, keepdim: x.amax(dim, keepdim=keepdim),
        typecast=lambda x, dtype: x.to(dtype),
        clamp=lambda x, min, max: x.clamp(min, max),
        multiply=torch.mul,
        add=torch.add,
        subtract=torch.sub,
        where=lambda c, a, b: torch.where(c != 0, a, b),
        lt=compare(torch.lt),
        gt=compare(torch.gt),
        ge=compare(torch.ge),
    )


def test_nvfp4_round_matches_the_reference(monkeypatch):
    """Every bf16 mantissa of the block's largest value, with random and tied neighbours."""
    monkeypatch.setitem(sys.modules, "ttnn", _torch_ttnn())
    gen = torch.Generator().manual_seed(0)
    for exponent in range(-14, 13):
        top = (torch.arange(128, 256).float() * 2.0 ** (exponent - 7)).reshape(128, 1, 1)
        x = (torch.rand(128, 16, 16, generator=gen) * 2 - 1) * top
        x[:, :4] = top * torch.arange(16) / 24
        x[..., :1] = top
        x = x.bfloat16().reshape(1, 4, 32, 256)
        assert torch.equal(K.nvfp4_round(x), nvfp4_fake_quantize(x)), exponent
    zeros = torch.zeros(1, 4, 32, 128, dtype=torch.bfloat16)
    assert torch.equal(K.nvfp4_round(zeros), zeros)


def test_stock_prefill_and_decode_wiring(tiny_export, monkeypatch):
    """Run stock TT-NN prefill and decode through all 4 layers with fake ttnn."""
    root, _c, _ = tiny_export
    calls = []
    ttnn = _fake_ttnn(calls)
    dev = _fake_device(n_chips=1)

    ex = Export(root)
    try:
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "ttnn", ttnn)
            m.setattr(kernels, "enabled", lambda: False)
            m.setattr(
                ops, "matrix", lambda d, w, fmt, **kw: _fake_tensor((w.shape[1], w.shape[0]), fmt)
            )
            m.setattr(ops, "norm_weight", lambda d, w: _fake_tensor(w.shape, "bf16"))
            m.setattr(ops, "rms_norm", lambda x, w, eps, mc=None: _fake_tensor(x.shape, "bf16"))
            m.setattr(
                ops, "rows", lambda x, n: _fake_tensor((*x.shape[:-2], n, x.shape[-1]), x.dtype)
            )
            m.setattr(
                ops,
                "split_qkv",
                lambda qkv, h, kv, decode_memory=None: (
                    _fake_tensor((1, h, qkv.shape[-2], 32)),
                    _fake_tensor((1, kv, qkv.shape[-2], 32)),
                    _fake_tensor((1, kv, qkv.shape[-2], 32)),
                ),
            )
            m.setattr(
                ops,
                "join_heads",
                lambda a, decode_heads=None, **kw: _fake_tensor((1, 1, a.shape[-2], 128)),
            )
            m.setattr(
                ops.SwiGLU,
                "__call__",
                lambda self, x, **kw: _fake_tensor(x.shape, "bf16"),
            )
            m.setattr(
                K.moe.StockExperts,
                "__init__",
                lambda self, model, layer: None,
            )
            m.setattr(
                K.moe.StockExperts,
                "__call__",
                lambda self, x, ids, w: _fake_tensor(x.shape, "bf16"),
            )

            model = K.load(ex, dev, max_seq=64, head=True)
            assert [i for i, layer in model.layers.items() if layer.round_kv] == [2]
            rounded = []
            m.setattr(K, "nvfp4_round", lambda x: rounded.append(2) or x)

            # Prefill 8 tokens across all 4 layers.
            tok = model.prefill([1, 2, 3, 4, 5, 6, 7, 8])
            assert isinstance(tok, int)
            assert model.prefill_kv == {}  # cleaned up after last consumer (layer 3)

            # Keys and values are rounded in layer 2 only: sparse, with its own cache.
            assert rounded == [2, 2]
            # RoPE called only on layers 0 & 1 (2 calls each for k and q = 4 calls), NOT on 2 & 3.
            rope_calls = [c_ for c_ in calls if c_[0] == "rope"]
            assert len(rope_calls) == 4

            # SDPA sliding_window_size: 513 on layers 0 & 1, None on layers 2 & 3.
            sdpa_windows = [kw["sliding_window_size"] for name, _, kw in calls if name == "sdpa"]
            assert sdpa_windows == [513, 513, None, None]

            # Stock sigmoid_logit_add routing invoked on MoE layers 1, 2, 3: add -> topk -> gather -> sigmoid.
            assert sum(1 for name, _, _ in calls if name == "topk") == 3
            assert sum(1 for name, _, _ in calls if name == "sigmoid") == 3

            # Decode 1 token at pos=8.
            calls.clear()
            next_tok = model.decode(tok, 8)
            assert isinstance(next_tok, int)
            # Only 3 KV-owning layers (0, 1, 2) call paged_update_cache (2 calls each: K and V);
            # layer 3 borrows layer 2's KV without calling paged_update_cache.
            assert sum(1 for name, _, _ in calls if name == "paged_update_cache") == 6
            assert len(rounded) == 3  # one step rounds both at once
            assert sum(1 for name, _, _ in calls if name == "paged_sdpa_decode") == 4
            assert sum(1 for name, _, _ in calls if name == "rope") == 4
    finally:
        ex.close()


# --- 5. Kernel route_reference verification for sigmoid_logit_add -------------------------------


def test_moe8_route_reference_sigmoid_logit_add(monkeypatch):
    """Verify port/kernels/moe/moe8.py route_reference matches kolibri_ref and preserves old kinds."""
    candidates = []
    if env_k := os.environ.get("TENSIX_KERNELS"):
        candidates.append(Path(env_k))
    here = Path(__file__).resolve()
    if len(here.parents) > 3:
        candidates.append(here.parents[3] / "kernels")
    if len(here.parents) > 2:
        candidates.append(here.parents[2] / "tensix-kernels")
    kernels_root = next((p for p in candidates if (p / "moe" / "moe8.py").is_file()), None)
    if kernels_root is None:
        pytest.skip("tensix-kernels moe/moe8.py not found (set TENSIX_KERNELS to run)")

    ttnn = _fake_ttnn()
    with monkeypatch.context() as m:
        m.setitem(sys.modules, "ttnn", ttnn)
        m.syspath_prepend(str(kernels_root))
        sys.modules.pop("moe.moe8", None)
        sys.modules.pop("moe", None)
        from moe import moe8

        g = torch.Generator().manual_seed(42)
        logits = torch.randn(8, 64, generator=g, dtype=torch.float32) * 3.0
        bias = torch.randn(64, generator=g, dtype=torch.float32) * 5.0

        got_ids, got_w = moe8.route_reference(
            logits, 6, kind="sigmoid_logit_add", bias=bias, scale=1.0, norm=False
        )
        ref_ids, ref_w = sigmoid_logit_add_route(logits, bias, topk=6, norm_topk_prob=False)
        assert torch.equal(got_ids, ref_ids)
        assert torch.allclose(got_w.float(), ref_w, atol=1e-6)

        # Existing kinds ("softmax", "sigmoid") stay intact.
        sm_ids, sm_w = moe8.route_reference(logits, 6, kind="softmax")
        assert sm_ids.shape == (8, 6)
        assert torch.allclose(sm_w.sum(dim=-1), torch.ones(8, dtype=torch.float64), atol=1e-6)
        sg_ids, sg_w = moe8.route_reference(logits, 6, kind="sigmoid", bias=bias, norm=True)
        assert sg_ids.shape == (8, 6)
        assert torch.allclose(sg_w.sum(dim=-1), torch.ones(8, dtype=torch.float64), atol=1e-6)
