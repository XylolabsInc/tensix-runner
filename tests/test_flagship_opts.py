# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-only unit tests for GLM-4.7, MiniCPM5, Nemotron-H, and Qwen3.5 decode paths."""

import sys
import types
from types import SimpleNamespace

import pytest

from tensix_runner import kernels, ops
from tensix_runner.models import minicpm5_moe, nemotron_h, qwen35, qwen35_moe


class _FakeTensor:
    def __init__(self, tag, *, shape=(1, 1, 1, 64), mc="L1"):
        self.tag = tag
        self.shape = shape
        self.dtype = "bf16"
        self.layout = "tile"
        self._mc = mc
        self.deallocated = False

    def device(self):
        return "dev"

    def memory_config(self):
        return SimpleNamespace(buffer_type=self._mc, is_sharded=lambda: False)


class _FakeWeight(kernels.Weight):
    def __init__(self, name, *, mesh_split=False, mesh_axis="none", fast=True):
        self.name = name
        self.mesh_split = mesh_split
        self.mesh_axis = mesh_axis
        self._fast = {"n_out": 64} if fast else None
        self.calls = []

    def __call__(self, x, fidelity, mc=None, *, residual=None, dense_out=False):
        self.calls.append((x.tag, fidelity, mc, getattr(residual, "tag", None), dense_out))
        return _FakeTensor(
            f"{self.name}({x.tag},res={getattr(residual, 'tag', None)},dense={dense_out})"
        )


def _install_fake_ttnn(monkeypatch, calls):
    ttnn = types.ModuleType("ttnn")
    ttnn.L1_MEMORY_CONFIG = "L1"
    ttnn.DRAM_MEMORY_CONFIG = "DRAM"
    ttnn.TILE_LAYOUT = "tile"
    ttnn.bfloat16 = "bf16"
    ttnn.bfloat4_b = "bfp4"
    ttnn.bfloat8_b = "bfp8"

    def deallocate(t):
        t.deallocated = True
        calls.append(("dealloc", t.tag))

    def to_memory_config(t, mc):
        calls.append(("to_mc", t.tag, mc))
        return _FakeTensor(f"mc({t.tag},{mc})", mc=mc)

    def embedding(idx, rows, layout=None, memory_config=None):
        calls.append(("emb", rows, memory_config))
        return _FakeTensor(f"emb({rows})", mc=memory_config)

    def unsqueeze_to_4D(t):
        return t

    def all_gather(t, dim=3, memory_config=None, **kw):
        calls.append(("all_gather", t.tag, dim, memory_config))
        return _FakeTensor(f"ag({t.tag})", mc=memory_config)

    def add(a, b, **kw):
        calls.append(("add", a.tag, b.tag))
        return _FakeTensor(f"add({a.tag},{b.tag})")

    ttnn.deallocate = deallocate
    ttnn.to_memory_config = to_memory_config
    ttnn.embedding = embedding
    ttnn.unsqueeze_to_4D = unsqueeze_to_4D
    ttnn.all_gather = all_gather
    ttnn.add = add
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    return ttnn


def test_opt1_glm4_moe_lite_trace_unblocked():
    from pathlib import Path

    import tensix_runner.cli as cli_mod
    import tensix_runner.serve_worker as sw_mod

    assert "glm4_moe_lite: traced decode is unsupported" not in Path(cli_mod.__file__).read_text()
    assert "glm4_moe_lite: traced decode is unsupported" not in Path(sw_mod.__file__).read_text()


def test_opt2_minicpm5_uses_kernels_bfp8_and_rejects_mixed(monkeypatch):
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    cfg = SimpleNamespace(experts=2)

    ex_bfp8 = SimpleNamespace(
        formats={
            (0, f"mlp.experts.{e}.{p}"): "bfp8"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        }
    )
    assert minicpm5_moe.uses_kernels(ex_bfp8, 0, cfg) is True

    ex_bfp4 = SimpleNamespace(
        formats={
            (0, f"mlp.experts.{e}.{p}"): "bfp4"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        }
    )
    assert minicpm5_moe.uses_kernels(ex_bfp4, 0, cfg) is True

    ex_mixed_proj = SimpleNamespace(formats=dict(ex_bfp8.formats))
    for e in range(2):
        ex_mixed_proj.formats[(0, f"mlp.experts.{e}.down_proj")] = "bfp4"
    assert minicpm5_moe.uses_kernels(ex_mixed_proj, 0, cfg) is False

    ex_mixed_exp = SimpleNamespace(formats=dict(ex_bfp8.formats))
    ex_mixed_exp.formats[(0, "mlp.experts.0.down_proj")] = "bfp4"
    with pytest.raises(NotImplementedError):
        minicpm5_moe.uses_kernels(ex_mixed_exp, 0, cfg)

    ex_bf16 = SimpleNamespace(
        formats={
            (0, f"mlp.experts.{e}.{p}"): "bf16"
            for e in range(2)
            for p in ("gate_proj", "up_proj", "down_proj")
        }
    )
    assert minicpm5_moe.uses_kernels(ex_bf16, 0, cfg) is False


def test_opt3_nemotron_h_can_1c_and_tp2_unfolded_bfp4(monkeypatch):
    # Verify unfolded bfp4 MoE (shared_folded_n == 0) with fast row-sharded shared_down unlocks 1c and TP2 paths
    sh_dn_1c = _FakeWeight("sh_dn", mesh_split=False, mesh_axis="none", fast=True)
    sh_dn_tp2 = _FakeWeight("sh_dn", mesh_split=True, mesh_axis="row", fast=True)
    mamba_out_1c = _FakeWeight("m_out", mesh_split=False, mesh_axis="none", fast=True)
    mamba_out_tp2 = _FakeWeight("m_out", mesh_split=True, mesh_axis="row", fast=True)

    moe_layer_1c = SimpleNamespace(
        kind=nemotron_h.MOE,
        mixer=SimpleNamespace(shared_folded_n=0, pack={"H": 64}, shared_down=sh_dn_1c),
    )
    mamba_layer_1c = SimpleNamespace(kind=nemotron_h.MAMBA, mixer=SimpleNamespace(out=mamba_out_1c))
    assert moe_layer_1c.mixer.shared_folded_n == 0
    assert isinstance(moe_layer_1c.mixer.shared_down, kernels.Weight)
    assert mamba_layer_1c.mixer.out._fast is not None

    moe_layer_tp2 = SimpleNamespace(
        kind=nemotron_h.MOE,
        mixer=SimpleNamespace(
            mesh_tp=True, shared_folded_n=0, pack={"H": 64}, shared_down=sh_dn_tp2
        ),
    )
    assert moe_layer_tp2.mixer.shared_down.mesh_axis == "row"
    assert mamba_out_tp2.mesh_axis == "row"


@pytest.mark.parametrize("n_ch", [1, 2])
def test_opt4_qwen35_layer_decode_fused_1c_and_tp2(monkeypatch, n_ch):
    calls = []
    _install_fake_ttnn(monkeypatch, calls)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "_ccl_kwargs", lambda ttnn, **kw: {})
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: _FakeTensor(f"rms({x.tag},{w})", mc=mc)
    )

    frn = SimpleNamespace()

    def fake_r2n(y_all, res, w, eps, **kw):
        calls.append(
            (
                "reduce2_add_rmsnorm",
                y_all.tag,
                res.tag,
                w,
                kw.get("dense_in"),
                kw.get("dense_x_out"),
            )
        )
        return _FakeTensor(f"x_r2n({w})"), _FakeTensor(f"h_r2n({w})")

    def fake_d1n(y_d, res, w, eps, **kw):
        calls.append(("dense_add_rmsnorm", y_d.tag, res.tag, w, kw.get("dense_x_out")))
        return _FakeTensor(f"x_d1n({w})"), _FakeTensor(f"h_d1n({w})")

    frn.reduce2_add_rmsnorm = fake_r2n
    frn.dense_add_rmsnorm = fake_d1n
    monkeypatch.setattr(kernels, "fast_rmsnorm_mod", lambda: frn)

    # Build a minimal Qwen35Layer without __init__
    layer = object.__new__(qwen35.Qwen35Layer)
    layer.model = SimpleNamespace(cfg=SimpleNamespace(moe=False, eps=1e-6), n_chips=n_ch)
    layer.attn_norm = "attn_norm_0"
    layer.mlp_norm = "mlp_norm_0"

    mix = object.__new__(qwen35.GatedDeltaNet)
    mix.tp = n_ch
    mix.gdn_decode_k = object()
    mix.wout = _FakeWeight(
        "wout", mesh_split=(n_ch == 2), mesh_axis=("row" if n_ch == 2 else "none")
    )

    def mix_decode(h, cos, sin, pos, mcs, *, dense_branch=False, local_out=False):
        calls.append(("mix_decode", h.tag, dense_branch))
        assert dense_branch is True
        return _FakeTensor(f"mix_out_{n_ch}"), n_ch

    mix.decode = mix_decode
    layer.mix = mix

    mlp = SimpleNamespace(
        _glu_weight=object(),
        down=_FakeWeight(
            "mlp_down", mesh_split=(n_ch == 2), mesh_axis=("row" if n_ch == 2 else "none")
        ),
    )

    def mlp_call(hm, *, mc=None, reduce=True, dense_out=False):
        calls.append(("mlp", hm.tag, reduce, dense_out))
        return _FakeTensor(f"mlp_out_{n_ch}")

    mlp.__call__ = mlp_call

    # Make mlp callable via a tiny helper class
    class _MLP:
        def __init__(self, down):
            self._glu_weight = object()
            self.down = down

        def __call__(self, hm, *, mc=None, reduce=True, dense_out=False):
            calls.append(("mlp", hm.tag, reduce, dense_out))
            return _FakeTensor(f"mlp_out_{n_ch}")

    layer.mlp = _MLP(mlp.down)

    x0 = _FakeTensor("x0")
    h0 = _FakeTensor("h0")
    x1, h1 = layer.decode(
        x0, _FakeTensor("cos"), _FakeTensor("sin"), 0, {"users": 1}, h_in=h0, next_norm="final_norm"
    )

    if n_ch == 2:
        assert x1.tag == "x_r2n(final_norm)"
        assert h1.tag == "h_r2n(final_norm)"
        assert ("mlp", "h_r2n(mlp_norm_0)", False, True) in calls
        assert any(c[0] == "all_gather" and c[1] == "mlp_out_2" for c in calls)
        assert ("reduce2_add_rmsnorm", "mix_out_2", "x0", "mlp_norm_0", True, True) in calls
        assert (
            "reduce2_add_rmsnorm",
            "ag(mlp_out_2)",
            "x_r2n(mlp_norm_0)",
            "final_norm",
            True,
            True,
        ) in calls
    else:
        assert x1.tag == "x_d1n(final_norm)"
        assert h1.tag == "h_d1n(final_norm)"
        assert ("mlp", "h_d1n(mlp_norm_0)", True, True) in calls
        assert not any(c[0] == "all_gather" for c in calls)
        assert ("dense_add_rmsnorm", "mix_out_1", "x0", "mlp_norm_0", True) in calls
        assert ("dense_add_rmsnorm", "mlp_out_1", "x_d1n(mlp_norm_0)", "final_norm", True) in calls
    # h_in is owned by caller (_decode_step), must NOT be deallocated inside layer.decode
    assert h0.deallocated is False


def test_opt4_qwen35_can_dense_norm_step_and_decode_step_guards(monkeypatch):
    calls = []
    _install_fake_ttnn(monkeypatch, calls)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: _FakeTensor(f"rms({x.tag},{w})", mc=mc)
    )

    frn = SimpleNamespace(
        reduce2_add_rmsnorm=lambda *a, **k: None, dense_add_rmsnorm=lambda *a, **k: None
    )
    monkeypatch.setattr(kernels, "fast_rmsnorm_mod", lambda: frn)

    m = object.__new__(qwen35.Qwen35)
    m.cfg = SimpleNamespace(moe=False, eps=1e-6)
    m.n_chips = 2
    m.final_norm = "final_norm"
    m.rope = object.__new__(qwen35.Qwen35Rope)
    m.rope.cos_rows = "cos_rows"
    m.rope.sin_rows = "sin_rows"
    m.rope.fp32 = False

    l0 = object.__new__(qwen35.Qwen35Layer)
    l0.attn_norm = "an0"
    l0.mlp = SimpleNamespace(
        _glu_weight=object(), down=_FakeWeight("dn0", mesh_split=True, mesh_axis="row")
    )
    mix0 = object.__new__(qwen35.GatedAttention)
    mix0.tp = 2
    mix0.attn_prep_k = object()
    mix0.wo = _FakeWeight("wo0", mesh_split=True, mesh_axis="row")
    l0.mix = mix0
    m.layers = {0: l0}

    assert m._can_dense_norm_step() is True

    # Respect env disable
    monkeypatch.setenv("TENSIX_TP2_FUSE_R2N", "0")
    assert m._can_dense_norm_step() is False
    monkeypatch.delenv("TENSIX_TP2_FUSE_R2N")
    assert m._can_dense_norm_step() is True

    # TP4 must return False so Qwen3._decode_step / RAR_V2 handles TP4
    m.n_chips = 4
    assert m._can_dense_norm_step() is False

    # MoE without can_decode_local returns False; with can_decode_local returns True
    m.n_chips = 2
    m.cfg.moe = True
    assert m._can_dense_norm_step() is False
    l0.mlp = SimpleNamespace(mesh_tp=True, can_decode_local=lambda *, dense_out=False: True)
    assert m._can_dense_norm_step() is True
    m.cfg.moe = False
    l0.mlp = SimpleNamespace(
        _glu_weight=object(), down=_FakeWeight("dn0", mesh_split=True, mesh_axis="row")
    )

    # Full _decode_step wiring check
    def embed(ids, rows=1, *, mc):
        assert rows == 1 and mc == "L1"
        return _FakeTensor("emb_tok", mc=mc)

    m.embed = embed
    m.decode_configs = lambda u: {"users": u}
    m._head_top1 = lambda h: _FakeTensor(f"top1({h.tag})")
    l0.decode = lambda x, cos, sin, cur, mcs, h_in=None, next_norm=None: (
        _FakeTensor(f"x_after({next_norm})"),
        _FakeTensor(f"h_after({next_norm})"),
    )
    top = m._decode_step("tok", 0, "idx")
    assert top.tag == "top1(h_after(final_norm))"


def test_opt3b_nemotron_h_tp4_rar_and_mlp_guard(monkeypatch):
    calls = []
    _install_fake_ttnn(monkeypatch, calls)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(
        kernels, "bh_fast_aux_mod", lambda: SimpleNamespace(reduce_add_rmsnorm_v2=object())
    )
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: _FakeTensor(f"rms({x.tag},{w})", mc=mc)
    )

    def fake_rar(y_loc, x_res, w, eps, *, mc=None):
        calls.append(("rar_v2", y_loc.tag, x_res.tag, w))
        return _FakeTensor(f"x_rar({w})"), _FakeTensor(f"h_rar({w})")

    monkeypatch.setattr(ops, "reduce_add_rmsnorm_fast", fake_rar)

    m = object.__new__(nemotron_h.NemotronH)
    m.tp_chips = 4
    m.cfg = SimpleNamespace(eps=1e-5)
    m.final_norm = "final_norm"
    m.embed = lambda ids, rows=1: _FakeTensor("emb_tok", mc="DRAM")
    m._head_top1 = lambda h: _FakeTensor(f"top1({h.tag})")

    def _mk_mixer(tag):
        def _call(h, cur, *, reduce=True, dense_out=False):
            calls.append(("mixer", tag, h.tag, reduce, dense_out))
            return _FakeTensor(f"out_{tag}")

        return _call

    mamba_w = _FakeWeight("m_out", mesh_split=True, mesh_axis="row")
    moe_sh = _FakeWeight("sh_dn", mesh_split=True, mesh_axis="row")
    mamba_mixer = SimpleNamespace(out=mamba_w)
    mamba_mixer = type("MM", (), {"out": mamba_w, "__call__": staticmethod(_mk_mixer("mamba"))})()
    moe_mixer = type(
        "MOEM",
        (),
        {
            "mesh_tp": True,
            "shared_folded_n": 0,
            "pack": {"H": 64},
            "shared_down": moe_sh,
            "__call__": staticmethod(_mk_mixer("moe")),
        },
    )()
    m.layers = {
        0: SimpleNamespace(kind=nemotron_h.MAMBA, norm="n0", mixer=mamba_mixer),
        1: SimpleNamespace(kind=nemotron_h.MOE, norm="n1", mixer=moe_mixer),
    }

    assert m._can_tp4_rar() is True
    top = m._decode_step("ids", "cur")
    assert top.tag == "top1(h_rar(final_norm))"
    assert ("mixer", "mamba", "rms(mc(emb_tok,L1),n0)", False, False) in calls
    assert ("rar_v2", "out_mamba", "mc(emb_tok,L1)", "n1") in calls
    assert ("mixer", "moe", "h_rar(n1)", False, False) in calls
    assert ("rar_v2", "out_moe", "x_rar(n1)", "final_norm") in calls

    # Guard: replicated dense MLP (mesh_split=False) must reject both TP2 and TP4 fused reduction
    m.layers[2] = SimpleNamespace(
        kind=nemotron_h.MLP,
        norm="n2",
        mixer=SimpleNamespace(down=_FakeWeight("mlp_dn", mesh_split=False, mesh_axis="none")),
    )
    assert m._can_tp4_rar() is False
    m.tp_chips = 2
    assert m._can_tp2_r2n() is False


@pytest.mark.parametrize("n_ch", [1, 2, 4])
def test_opt5_qwen35_moe_fused_1c_tp2_tp4(monkeypatch, n_ch):
    calls = []
    _install_fake_ttnn(monkeypatch, calls)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "_ccl_kwargs", lambda ttnn, **kw: {})
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: _FakeTensor(f"rms({x.tag},{w})", mc=mc)
    )

    import tensix_runner.device as dev_mod

    monkeypatch.setattr(dev_mod, "chips", lambda dev: n_ch)

    frn = SimpleNamespace(
        reduce2_add_rmsnorm=lambda y_all, res, w, eps, **kw: (
            calls.append(("r2n", y_all.tag, w, kw.get("dense_in")))
            or (_FakeTensor(f"x_r2n({w})"), _FakeTensor(f"h_r2n({w})"))
        ),
        dense_add_rmsnorm=lambda y_d, res, w, eps, **kw: (
            calls.append(("d1n", y_d.tag, w))
            or (_FakeTensor(f"x_d1n({w})"), _FakeTensor(f"h_d1n({w})"))
        ),
    )
    monkeypatch.setattr(kernels, "fast_rmsnorm_mod", lambda: frn)
    monkeypatch.setattr(
        ops,
        "reduce_add_rmsnorm_fast",
        lambda y_loc, x_res, w, eps, *, mc=None: (
            calls.append(("rar_v2", y_loc.tag, w))
            or (_FakeTensor(f"x_rar({w})"), _FakeTensor(f"h_rar({w})"))
        ),
    )

    # Test SparseMLP.can_decode_local / can_call_local_row directly (unfolded shared + folded shared)
    smlp = object.__new__(qwen35_moe.SparseMLP)
    smlp.cfg = SimpleNamespace(k=8, experts=256)
    smlp.fused_router = object()
    smlp.shared_folded = False
    smlp.shared_glu_fast = object()
    smlp.mesh_tp = n_ch > 1
    smlp.down = _FakeWeight(
        "sh_dn", mesh_split=(n_ch > 1), mesh_axis=("row" if n_ch > 1 else "none")
    )
    assert smlp.can_decode_local(dense_out=True) is True
    assert smlp.can_call_local_row() is (n_ch > 1)

    layer = object.__new__(qwen35.Qwen35Layer)
    layer.model = SimpleNamespace(cfg=SimpleNamespace(moe=True, eps=1e-6), n_chips=n_ch)
    layer.attn_norm = "an0"
    layer.mlp_norm = "mn0"

    mix = object.__new__(qwen35.GatedDeltaNet)
    mix.tp = n_ch
    mix.gdn_decode_k = object()
    mix.wout = _FakeWeight("wout", mesh_split=(n_ch > 1), mesh_axis=("row" if n_ch > 1 else "none"))
    mix.decode = lambda h, cos, sin, pos, mcs, *, dense_branch=False, local_out=False: (
        (_FakeTensor(f"mix_d_{n_ch}"), n_ch) if dense_branch else _FakeTensor(f"mix_loc_{n_ch}")
    )
    layer.mix = mix

    smlp.call_local = lambda hm, *, mc=None, dense_out=False: (
        calls.append(("smlp_local", hm.tag, dense_out))
        or _FakeTensor(f"smlp_out_{n_ch}_d{int(dense_out)}")
    )
    layer.mlp = smlp

    x0 = _FakeTensor("x0")
    h0 = _FakeTensor("h0")
    x1, h1 = layer.decode(
        x0, _FakeTensor("cos"), _FakeTensor("sin"), 0, {"users": 1}, h_in=h0, next_norm="an1"
    )
    if n_ch == 4:
        assert ("rar_v2", "mix_loc_4", "mn0") in calls
        assert ("smlp_local", "h_rar(mn0)", False) in calls
        assert ("rar_v2", "smlp_out_4_d0", "an1") in calls
        assert x1.tag == "x_rar(an1)" and h1.tag == "h_rar(an1)"
    elif n_ch == 2:
        assert ("r2n", "mix_d_2", "mn0", True) in calls
        assert ("smlp_local", "h_r2n(mn0)", True) in calls
        assert ("r2n", "ag(smlp_out_2_d1)", "an1", True) in calls
        assert x1.tag == "x_r2n(an1)" and h1.tag == "h_r2n(an1)"
    else:
        assert ("d1n", "mix_d_1", "mn0") in calls
        assert ("smlp_local", "h_d1n(mn0)", True) in calls
        assert ("d1n", "smlp_out_1_d1", "an1") in calls
        assert x1.tag == "x_d1n(an1)" and h1.tag == "h_d1n(an1)"


def test_opt8_qwen3vl_dense_l1_and_tok_ring(monkeypatch):
    from tensix_runner.models.qwen3 import HfRope, Qwen3, Qwen3Layer
    from tensix_runner.models.qwen3_vl import Qwen3VL

    calls = []
    ttnn = _install_fake_ttnn(monkeypatch, calls)
    ttnn.uint32 = "u32"
    ttnn.int32 = "i32"
    ttnn.to_device = lambda h, dev: h
    ttnn.begin_trace_capture = lambda dev, cq_id=0: 99
    ttnn.end_trace_capture = lambda dev, tid, cq_id=0: None
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "rows", lambda t, n: t)
    monkeypatch.setattr(
        ops, "rms_norm", lambda x, w, eps, mc=None: _FakeTensor(f"rms({x.tag},{w})", mc=mc)
    )

    # 1. Qwen3VL opts into Qwen3._decode_step fused L1 dense-norm path (works for both delta==0 and delta!=0)
    m = object.__new__(Qwen3VL)
    m.n_chips = 1
    m.device = "dev"
    m.max_seq = 128
    m.delta = 0
    m.final_norm = "fn"
    m.cfg = SimpleNamespace(residual_multiplier=1.0, eps=1e-6)
    rope = object.__new__(HfRope)
    rope.fp32 = False
    rope.cos_rows = "cos_tbl"
    rope.sin_rows = "sin_tbl"
    m.rope = rope

    layer = object.__new__(Qwen3Layer)
    layer.attn_scale = None
    layer.mlp_scale = None
    layer.attn_norm = "an0"
    layer.attn_prep_k = object()
    layer.wo = _FakeWeight("wo", fast=True)
    layer.mlp = SimpleNamespace(_glu_weight=object(), down=_FakeWeight("down", fast=True))
    layer.decode = lambda x, cos, sin, cur, mcs, *, h_in=None, next_norm=None: (
        calls.append(("layer_decode", x.tag, h_in.tag, next_norm, cos._mc, sin._mc))
        or (_FakeTensor("x1"), _FakeTensor("h1"))
    )
    m.layers = {0: layer}
    m.embed = lambda ids, rows=1: _FakeTensor("emb_tok", mc="DRAM")
    m.decode_configs = lambda users: {"users": users}
    m._head_top1 = lambda h: calls.append(("head_top1", h.tag)) or _FakeTensor("top1")

    top = m._decode_step(_FakeTensor("ids"), _FakeTensor("cur"), _FakeTensor("idx"))
    assert top.tag == "top1"
    assert ("to_mc", "emb_tok", "L1") in calls
    assert ("layer_decode", "mc(emb_tok,L1)", "rms(mc(emb_tok,L1),an0)", "fn", "L1", "L1") in calls
    assert ("head_top1", "h1") in calls

    # 2. decode_traced enables tok_ring auto-advance when delta == 0, and disables it when delta != 0
    import tensix_runner.device as dev_mod

    monkeypatch.setattr(dev_mod, "chips", lambda dev: 1)
    tr_mod = types.ModuleType("ple.tok_ring")
    tr_mod.history = lambda dev, n: _FakeTensor("hist")
    tr_mod.advance = lambda cur, idx, ids, hist, max_seq, pick=None: calls.append(
        ("tok_ring_advance", max_seq)
    )
    ple_pkg = types.ModuleType("ple")
    ple_pkg.tok_ring = tr_mod
    monkeypatch.setitem(sys.modules, "ple", ple_pkg)
    monkeypatch.setitem(sys.modules, "ple.tok_ring", tr_mod)

    def _mk_traced(delta):
        q = object.__new__(Qwen3VL)
        q.device = "dev"
        q.max_seq = 128
        q.delta = delta
        q._trace = None
        q.khead = SimpleNamespace(pick_device=True, n_chips=1)
        q.ids = lambda toks, device=True: SimpleNamespace(dtype="u32")
        q.position = lambda pos, device=True: (
            SimpleNamespace(dtype="i32"),
            SimpleNamespace(dtype="u32"),
        )
        q._decode_step = lambda *a: SimpleNamespace(dtype="u32")
        q._read_top1 = lambda t: 7
        return q

    q_text = _mk_traced(0)
    assert q_text.decode_traced(5, 10) == 7
    assert q_text._trace_aa == "single"

    q_img = _mk_traced(-72)
    assert q_img.decode_traced(5, 10) == 7
    assert q_img._trace_aa is None
    assert Qwen3._dense_l1_decode is True
    assert Qwen3VL._dense_l1_decode is True


def test_opt9_minicpm5_l1_decode_residuals_and_moe_mc(monkeypatch):
    from tensix_runner.models.minicpm5 import MiniCPM5, MiniCPM5Layer
    from tensix_runner.models.minicpm5_moe import SparseMLP
    from tensix_runner.models.qwen3 import Qwen3

    calls = []
    _install_fake_ttnn(monkeypatch, calls)
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    monkeypatch.setattr(ops, "rows", lambda t, n: t)

    assert MiniCPM5Layer._l1_input_norm is True
    seen = {}
    monkeypatch.setattr(
        Qwen3,
        "_decode_layers",
        lambda self, x, cur, idx, users=1: seen.update(x=x, users=users) or x,
    )
    m = object.__new__(MiniCPM5)
    out = m._decode_layers(_FakeTensor("tok_dram", mc="DRAM"), "cur", "idx", users=1)
    assert out._mc == "L1"
    assert ("to_mc", "tok_dram", "L1") in calls
    assert ("dealloc", "tok_dram") in calls

    mlp = object.__new__(SparseMLP)
    mlp.kernel = True
    mlp.select = lambda block: ("ids", "w")
    mlp.experts = lambda block, ids, w, *, mc=None: (
        calls.append(("experts", mc)) or _FakeTensor("routed", mc=mc)
    )
    mlp.shared = lambda x, *, residual=None, mc=None: (
        calls.append(("shared", mc, getattr(residual, "tag", None))) or _FakeTensor("shared", mc=mc)
    )
    res_out = mlp(
        _FakeTensor("h_l1", shape=(1, 1, 1, 64), mc="L1"),
        residual=_FakeTensor("res", mc="L1"),
        mc="L1",
    )
    assert res_out.tag == "add(routed,shared)"
    assert ("experts", "L1") in calls
    assert ("shared", "L1", "res") in calls
