# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Maxwell MoE (maxwell_moe, Maxwell-V1-Flash) on one chip.

The residual is `num_residual_streams` (4) streams of the hidden size, kept in float32 on the
device. Each decoder layer has two mHC (manifold hyper-connection) sites, one around the
attention and one around the MLP. A site maps the concatenated streams x [T, 4C] to

    h = (x @ mapping_proj^T) / (||x|| / sqrt(4C) + 1e-6) * alpha + bias      (24 values a row)
    pre = sigmoid(h[:4]) + 1e-6,  post = 2 sigmoid(h[4:8]),
    res = Sinkhorn(softmax of h[8:24] viewed as 4 x 4 rows, 20 iterations, eps 1e-6)

feeds the branch RMSNorm(sum_j pre_j x_j), and writes stream i as
post_i * branch + sum_j res[j, i] x_j. The HC head contracts the streams before the final norm
with sigmoid weights of the RMS-scaled projection hc_head_fn.

Attention is GQA with a per-head RMSNorm on q and k before HF RoPE. Upstream routes each query
over block-sparse support: the first prefix_window keys, the last local_window keys (both whole
blocks) and up to num_remote_blocks blocks picked by the indexer in between. Up to
prefix_window + local_window positions that support is every causal key, so max_seq is held to it
and the attention runs dense with a paged KV cache; the indexer is not loaded.

Layers in mlp_only_layers run a SwiGLU MLP (w1 gate, w3 up, w2 down). The others route with
sigmoid scores: the top num_experts_per_tok of sigmoid(logits) + expert_bias are chosen, their
unbiased scores normalized to sum one, plus an ungated shared expert. The router and the mHC
projections run on the device in float32 (a bf16 high part plus a float32 remainder, so the matmul
units' float32 input truncation does not move the logits). The host loads, tokenizes, schedules
and copies ids."""

import math

import torch

from .. import kernels, ops, weights
from ..device import info
from ..export import ExportError
from ..kv import PagedKV
from ..rope import HfRope
from .qwen3 import Qwen3, Qwen3Layer, head_for
from .qwen4_moe import _sparse_program

TILE = 32
MOE = "block_sparse_moe."
EXPERTS = MOE + "experts."
SHARED = MOE + "shared_expert."
HC_EPS = 1e-6  # the mHC sites' and the HC head's epsilon (fixed upstream, not in the config)
ROUTE_EPS = 1e-20
TILE_BYTES = {"bf16": 2048, "bfp8": 1088, "bfp4": 576}
_SUPPORTED = {
    "hidden_act": "silu",
    "enable_hyper_connections": True,
    "router_score_function": "sigmoid",
    "moe_router_enable_expert_bias": True,
    "use_shared_expert_gate": False,
    "qk_layernorm": True,
    "attention_variant": "block_sparse_gqa",
}


class Config:
    attention_multiplier = None
    residual_multiplier = 1.0
    rope_gain = 1.0
    rope_scaling = None
    rope_type = "default"
    phi4 = False
    qk_norm = True

    def __init__(self, tc):
        for key, want in _SUPPORTED.items():
            got = tc.get(key, want)
            if got != want:
                raise NotImplementedError(f"maxwell_moe: {key}={got!r} (supported: {want!r})")
        if tc.get("rope_scaling"):
            raise NotImplementedError("maxwell_moe: rope_scaling is not supported")
        self.dim = tc["hidden_size"]
        self.layers = tc["num_hidden_layers"]
        self.heads = tc["num_attention_heads"]
        self.kv_heads = tc["num_key_value_heads"]
        self.head_dim = tc.get("attention_head_size") or self.dim // self.heads
        self.eps = tc["rms_norm_eps"]
        self.vocab = tc["vocab_size"]
        self.theta = tc.get("rope_theta", 10000.0)
        self.max_positions = tc.get("max_position_embeddings")
        self.intermediate = tc["intermediate_size"]
        self.width = tc["moe_intermediate_size"]
        self.shared = tc.get("shared_expert_intermediate_size")
        self.experts = tc["num_experts"]
        self.k = tc["num_experts_per_tok"]
        self.dense = frozenset(tc.get("mlp_only_layers") or ())
        self.streams = tc.get("num_residual_streams", 4)
        self.sinkhorn = tc.get("mhc_sinkhorn_iterations", 20)
        self.pad_id = tc.get("pad_token_id") or 0
        block = tc.get("block_sparse_gqa_block_size", 128)
        prefix = tc.get("block_sparse_gqa_prefix_window_size", 1024)
        local = tc.get("block_sparse_gqa_local_window_size", 1024)
        if prefix % block or local % block:
            raise NotImplementedError("maxwell_moe: windows must be whole blocks")
        self.dense_limit = prefix + local
        if self.experts < 1 or self.shared is None:
            raise NotImplementedError("maxwell_moe: routed experts and a shared expert required")
        if not 1 <= self.k <= self.experts:
            raise NotImplementedError(f"maxwell_moe: top-{self.k} of {self.experts} experts")
        if self.streams < 2 or self.sinkhorn < 1:
            raise NotImplementedError("maxwell_moe: mHC needs 2+ streams and 1+ Sinkhorn steps")
        for name, v in (
            ("hidden_size", self.dim),
            ("moe_intermediate_size", self.width),
            ("shared_expert_intermediate_size", self.shared),
            ("intermediate_size", self.intermediate),
            ("attention_head_size", self.head_dim),
        ):
            if v % TILE:
                raise NotImplementedError(f"maxwell_moe: {name} {v} is not a multiple of {TILE}")
        if self.heads % self.kv_heads:
            raise NotImplementedError("maxwell_moe: heads must be a multiple of the KV heads")

    @property
    def attention_scale(self):
        return 1.0 / math.sqrt(self.head_dim)

    def is_moe(self, i):
        return i not in self.dense

    def check_max_seq(self, max_seq):
        if type(max_seq) is not int or max_seq <= 0 or max_seq % TILE:
            raise ValueError(f"max_seq {max_seq!r} must be a positive multiple of {TILE}")
        if max_seq > self.dense_limit:
            raise NotImplementedError(
                f"max_seq {max_seq} exceeds {self.dense_limit} (prefix + local window): the "
                "indexer's remote block routing is not implemented"
            )
        if self.max_positions is not None and max_seq > self.max_positions:
            raise ValueError(f"max_seq {max_seq} exceeds max_position_embeddings")


def matrix_shapes(c, i):
    """{projection: ([out, in], experts or None)} of layer i, by quant4.json's projection keys."""
    q, kv = c.heads * c.head_dim, c.kv_heads * c.head_dim
    out = {
        "self_attn.q_proj": ((q, c.dim), None),
        "self_attn.k_proj": ((kv, c.dim), None),
        "self_attn.v_proj": ((kv, c.dim), None),
        "self_attn.o_proj": ((c.dim, q), None),
    }
    if not c.is_moe(i):
        out[MOE + "w1"] = ((c.intermediate, c.dim), None)
        out[MOE + "w3"] = ((c.intermediate, c.dim), None)
        out[MOE + "w2"] = ((c.dim, c.intermediate), None)
        return out
    for w, shape in (
        ("w1", (c.shared, c.dim)),
        ("w3", (c.shared, c.dim)),
        ("w2", (c.dim, c.shared)),
    ):
        out[SHARED + w] = (shape, None)
    for w, shape in (("w1", (c.width, c.dim)), ("w3", (c.width, c.dim)), ("w2", (c.dim, c.width))):
        out[EXPERTS + w] = (shape, c.experts)
    return out


def expert_name(prefix, i, proj, e):
    """The stored tensor of expert e for a compact quant4.json key (block_sparse_moe.experts.wN)."""
    return f"{prefix}layers.{i}.{EXPERTS}{e}.{proj[len(EXPERTS) :]}.weight"


def validate_weights(ex, c, layers, head):
    """Check every tensor the selected layers need before anything is uploaded."""
    p = ex.prefix
    n = c.streams

    def check(name, shape, dtype=None):
        if name not in ex.weight_map:
            raise ExportError(f"{ex.root}: missing {name}")
        got = tuple(ex.shape(name))
        if got != tuple(shape):
            raise ExportError(f"{name}: shape {got}, expected {tuple(shape)}")
        if dtype is not None:
            stored = ex.part(name).get_dtype()
            if stored != dtype:
                raise ExportError(f"{name}: dtype {stored}, expected {dtype}")

    for i in layers:
        if not 0 <= i < c.layers:
            raise ValueError(f"layer {i} is not in 0 .. {c.layers - 1}")
        for proj, (shape, experts) in matrix_shapes(c, i).items():
            fmt = ex.formats.get((i, proj))
            if fmt is None:
                raise ExportError(f"layer {i}: quant4.json gives no format for {proj}")
            if experts is None:
                check(f"{p}layers.{i}.{proj}.weight", shape)
            else:
                for e in range(experts):
                    check(expert_name(p, i, proj, e), shape)
        lp = f"{p}layers.{i}."
        for norm, width in (
            ("input_layernorm", c.dim),
            ("post_attention_layernorm", c.dim),
            ("self_attn.q_layernorm", c.head_dim),
            ("self_attn.k_layernorm", c.head_dim),
        ):
            check(f"{lp}{norm}.weight", (width,))
        for site in ("self_attn", "mlp"):
            q = f"{lp}{site}_hyper_connection."
            check(q + "mapping_proj.weight", (n * n + 2 * n, n * c.dim))
            check(q + "bias", (n * n + 2 * n,))
            for a in ("alpha_pre", "alpha_post", "alpha_res"):
                check(q + a, (1,))
        if c.is_moe(i):
            check(lp + MOE + "gate.weight", (c.experts, c.dim))
            check(lp + MOE + "expert_bias", (c.experts,), "F32")
    if head:
        check(ex.embed_name, (c.vocab, c.dim))
        check(ex.head_name, (c.vocab, c.dim))
        check(f"{p}norm.weight", (c.dim,))
        check(f"{p}hc_head.hc_head_fn", (n, n * c.dim))
        check(f"{p}hc_head.hc_head_base", (n,))
        check(f"{p}hc_head.hc_head_scale", (1,))


def dram_bytes(ex, c, layers, head, max_seq):
    """The weights' and caches' DRAM bytes (whole tiles), for the budget check before loading."""
    total = 0

    def mat(out_dim, in_dim, fmt):
        return math.ceil(out_dim / TILE) * math.ceil(in_dim / TILE) * TILE_BYTES[fmt]

    n = c.streams
    for i in layers:
        for proj, ((o, k), experts) in matrix_shapes(c, i).items():
            total += mat(o, k, ex.formats[i, proj]) * (experts or 1)
        total += 2 * mat(n * c.dim, TILE, "bf16")  # the two mHC projections
        total += 2 * max_seq * c.kv_heads * c.head_dim * 2  # K and V, bf16
        if c.is_moe(i):
            total += 2 * mat(c.dim, c.experts, "bf16")  # float32 where kept exact
    if head:
        total += c.vocab * c.dim * 2 + mat(c.vocab, c.dim, ex.head_format)
        total += mat(n * c.dim, TILE, "bf16")
    return total


def check_dram_budget(ex, c, layers, head, max_seq, device):
    """Fail before uploading when the weights cannot fit the device's free DRAM."""
    import ttnn

    banks = info(device).dram_banks
    need = math.ceil(dram_bytes(ex, c, layers, head, max_seq) / banks)
    free = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).total_bytes_free_per_bank
    if need > free:
        raise MemoryError(
            f"maxwell_moe needs ~{need} bytes a DRAM bank for {len(layers)} layers "
            f"(head={head}, max_seq={max_seq}), {free} free: export BFP4 experts or load fewer "
            "layers"
        )


# --- device helpers -------------------------------------------------------------------------------


def _cc():
    return ops.compute_config("hifi4")


def _f32(t):
    import ttnn

    return t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)


def _col(t, j, width=1):
    """Columns j .. j + width - 1 of [1, 1, R, W]."""
    import ttnn

    return ttnn.slice(t, [0, 0, 0, j], [1, 1, t.shape[-2], j + width])


def _sum_last(t):
    """Row sums [1, 1, R, 1] in float32."""
    import ttnn

    return ttnn.sum(
        ttnn.fill_implicit_tile_padding(t, 0.0),
        dim=-1,
        keepdim=True,
        compute_kernel_config=_cc(),
        fast_and_approximate_mode=False,
    )


def linear_f32(x, w):
    """x (float32) @ w (bf16) in float32: the matmul units read float32 inputs at reduced
    precision, so x is split into its bf16 value and the float32 remainder, each multiplied
    exactly by the bf16 weight and the products added in float32."""
    import ttnn

    cc = ops.compute_config("hifi4", matmul=True, device=x.device())
    if x.shape[-1] % TILE:  # the matmul reads the padding of a partial last tile
        x = ttnn.fill_implicit_tile_padding(x, 0.0)
    hi = ttnn.typecast(x, ttnn.bfloat16)
    lo = ttnn.subtract(x, ttnn.typecast(hi, ttnn.float32))
    a = ttnn.linear(hi, w, dtype=ttnn.float32, compute_kernel_config=cc)
    b = ttnn.linear(lo, w, dtype=ttnn.float32, compute_kernel_config=cc)
    for t in (hi, lo):
        ttnn.deallocate(t)
    out = ttnn.add(a, b)
    ttnn.deallocate(a)
    ttnn.deallocate(b)
    return out


def group_tables(n):
    """0/1 tables [n * n, n * n] that turn a row-major n x n matrix m (one row of n * n values)
    into its row sums (m @ rows) and its column sums (m @ cols), each value's own row or column."""
    g = torch.arange(n * n)
    rows = (g[:, None] // n == g[None, :] // n).to(torch.bfloat16)
    cols = (g[:, None] % n == g[None, :] % n).to(torch.bfloat16)
    return rows, cols


class F32Linear:
    """A bf16 weight [out, in] for float32 products (linear_f32). Where the matmuls accumulate
    in bf16 (ttsim's Wormhole, ops.bf16_matmul), a long reduction is split into CHUNK-wide parts
    whose products are added in float32: one bf16 accumulation over 8192 inputs (the mHC
    projection) loses about 3%, a 128-wide part about 0.4%."""

    CHUNK = 128

    def __init__(self, device, w, *, exact=False):
        """exact: where the matmuls accumulate in bf16, form each row's outputs as float32
        products summed in float32 instead (the router, whose top-k margins reach 1e-5)."""
        k = w.shape[1]
        self.w = self.parts = self.rows = None
        if exact and ops.bf16_matmul(device):
            import ttnn

            self.rows = ttnn.as_tensor(
                w.float().reshape(1, 1, *w.shape),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
        elif ops.bf16_matmul(device) and k > self.CHUNK and k % self.CHUNK == 0:
            self.parts = [
                ops.matrix(device, w[:, a : a + self.CHUNK], "bf16", kernel=False)
                for a in range(0, k, self.CHUNK)
            ]
        else:
            self.w = ops.matrix(device, w, "bf16", kernel=False)

    def __call__(self, x):
        import ttnn

        if self.rows is not None:
            return self._elementwise(x)
        if self.parts is None:
            return linear_f32(x, self.w)
        cc = ops.compute_config("hifi4", matmul=True, device=x.device())
        rows, out = x.shape[-2], None
        for j, w in enumerate(self.parts):
            a = j * self.CHUNK
            part = ttnn.typecast(
                ttnn.slice(x, [0, 0, 0, a], [1, 1, rows, a + self.CHUNK]), ttnn.bfloat16
            )
            y = ttnn.linear(part, w, dtype=ttnn.float32, compute_kernel_config=cc)
            ttnn.deallocate(part)
            if out is None:
                out = y
            else:
                s = ttnn.add(out, y)
                _free(out, y)
                out = s
        return out

    def _elementwise(self, x):
        """Each row r: sum(w * x_r, -1) in float32, as a row [1, 1, 1, out]."""
        import ttnn

        n, parts = x.shape[-2], []
        for r in range(n):
            xr = x if n == 1 else ttnn.slice(x, [0, 0, r, 0], [1, 1, r + 1, x.shape[-1]])
            prod = ttnn.multiply(self.rows, xr)
            if xr is not x:
                ttnn.deallocate(xr)
            col = _sum_last(prod)
            ttnn.deallocate(prod)
            parts.append(ttnn.transpose(col, -2, -1))
            ttnn.deallocate(col)
        if n == 1:
            return parts[0]
        out = ttnn.concat(parts, dim=2)
        _free(*parts)
        return out


def _free(*ts):
    import ttnn

    for t in ts:
        ttnn.deallocate(t)


class HyperConnection:
    """One mHC site: the mappings, the streams' aggregate and the expand-and-mix."""

    def __init__(self, model, prefix):
        ex, dev, c = model.export, model.device, model.cfg
        n = self.n = c.streams
        self.model, self.dim = model, c.dim
        self.w = F32Linear(dev, ex.get(prefix + "mapping_proj.weight"))
        self.alpha = [float(ex.get(f"{prefix}alpha_{s}").float()) for s in ("pre", "post", "res")]
        bias = ex.get(prefix + "bias")
        self.bias = [model.row(part) for part in (bias[:n], bias[n : 2 * n], bias[2 * n :])]

    def mappings(self, streams):
        """(pre [R, n], post [R, n], res [R, n * n] row-major n x n), float32."""
        import ttnn

        n, nc = self.n, self.n * self.dim
        x = ttnn.concat(list(streams), dim=-1)
        sq = ttnn.square(x)
        ss = _sum_last(sq)
        ttnn.deallocate(sq)
        rms = ttnn.multiply(ttnn.sqrt(ss), 1.0 / math.sqrt(nc))
        r = ttnn.reciprocal(ttnn.add(rms, HC_EPS))
        _free(ss, rms)
        proj = self.w(x)
        ttnn.deallocate(x)
        h = ttnn.multiply(proj, r)
        _free(proj, r)
        parts = []
        for (start, width), alpha, bias in zip(
            ((0, n), (n, n), (2 * n, n * n)), self.alpha, self.bias, strict=True
        ):
            s = _col(h, start, width)
            parts.append(ttnn.add(ttnn.multiply(s, alpha), bias))
            ttnn.deallocate(s)
        ttnn.deallocate(h)
        pre = ttnn.add(ttnn.sigmoid(parts[0]), HC_EPS)
        post = ttnn.multiply(ttnn.sigmoid(parts[1]), 2.0)
        res = self.model.sinkhorn(parts[2])
        _free(*parts)
        return pre, post, res

    def aggregate(self, streams, pre):
        """sum_j pre_j x_j, float32 [R, C]."""
        import ttnn

        out = None
        for j, x in enumerate(streams):
            c = _col(pre, j)
            t = ttnn.multiply(x, c)
            ttnn.deallocate(c)
            if out is None:
                out = t
            else:
                s = ttnn.add(out, t)
                _free(out, t)
                out = s
        return out

    def expand_mix(self, y, streams, post, res):
        """Stream i: post_i y + sum_j res[j, i] x_j (float32)."""
        import ttnn

        n = self.n
        y32 = _f32(y)
        out = []
        for i in range(n):
            c = _col(post, i)
            acc = ttnn.multiply(y32, c)
            ttnn.deallocate(c)
            for j, x in enumerate(streams):
                c = _col(res, n * j + i)
                t = ttnn.multiply(x, c)
                ttnn.deallocate(c)
                s = ttnn.add(acc, t)
                _free(acc, t)
                acc = s
            out.append(acc)
        if y32 is not y:
            ttnn.deallocate(y32)
        return out


class HcHead:
    """The n-stream to one-stream contraction before the final norm."""

    def __init__(self, model):
        ex, dev, c = model.export, model.device, model.cfg
        p = f"{ex.prefix}hc_head."
        self.model, self.n, self.dim = model, c.streams, c.dim
        self.w = F32Linear(dev, ex.get(p + "hc_head_fn"))
        self.base = model.row(ex.get(p + "hc_head_base"))
        self.scale = float(ex.get(p + "hc_head_scale").float())

    def __call__(self, streams):
        import ttnn

        x = ttnn.concat(list(streams), dim=-1)
        sq = ttnn.square(x)
        ss = _sum_last(sq)
        ttnn.deallocate(sq)
        ms = ttnn.add(ttnn.multiply(ss, 1.0 / (self.n * self.dim)), HC_EPS)
        rs = ttnn.reciprocal(ttnn.sqrt(ms))
        _free(ss, ms)
        proj = self.w(x)
        ttnn.deallocate(x)
        mixes = ttnn.multiply(proj, rs)
        _free(proj, rs)
        z = ttnn.add(ttnn.multiply(mixes, self.scale), self.base)
        w = ttnn.add(ttnn.sigmoid(z), HC_EPS)
        _free(mixes, z)
        out = None
        for j, x in enumerate(streams):
            c = _col(w, j)
            t = ttnn.multiply(x, c)
            ttnn.deallocate(c)
            if out is None:
                out = t
            else:
                s = ttnn.add(out, t)
                _free(out, t)
                out = s
        ttnn.deallocate(w)
        return out


class Attention(Qwen3Layer):
    """GQA with q/k RMSNorm and HF RoPE over a paged KV cache (Qwen3's attention pieces)."""

    _qk_norm_names = ("self_attn.q_layernorm", "self_attn.k_layernorm")

    def __init__(self, model, i):
        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.i = model, i
        p = f"{ex.prefix}layers.{i}."

        def fmt(proj):
            return ex.formats[(i, proj)]

        self.wqkv = self._load_qkv(p, fmt)
        self.o_fmt = fmt("self_attn.o_proj")
        self.wo = ops.matrix(dev, ex.get(p + "self_attn.o_proj.weight"), self.o_fmt)
        q_name, k_name = self._qk_norm_names
        self.q_norm = ops.norm_weight(dev, ex.get(f"{p}{q_name}.weight"))
        self.k_norm = ops.norm_weight(dev, ex.get(f"{p}{k_name}.weight"))
        self.kv = PagedKV(dev, c.kv_heads, c.head_dim, model.max_seq)

    def prefill(self, h, cos, sin):
        """h [1, 1, T, dim] bf16 (normed) from position 0; fills the cache's first T rows."""
        import ttnn

        c = self.model.cfg
        qkv = self._project_qkv(h)
        q, k, v = ops.split_qkv(qkv, c.heads, c.kv_heads)
        ttnn.deallocate(qkv)
        q, k = self._rotate_qk(q, k, cos, sin, False)
        a = self._prefill_attention(q, k, v)
        _free(q, k, v)
        o = ops.join_heads(a)
        ttnn.deallocate(a)
        y = ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(o)
        return ops.rows(y, h.shape[-2])

    def decode(self, h, cos, sin, pos, mcs):
        """h [1, 1, 1 (32), dim] bf16 (normed) at the position in pos."""
        import ttnn

        c = self.model.cfg
        users = mcs["users"]
        qkv = self._project_qkv(ops.rows(h, users), decode=True)
        qkv = ttnn.reshape(qkv, (1, 1, users, qkv.shape[-1]), (1, 1, TILE, qkv.shape[-1]))
        q, k, v = ops.split_qkv(qkv, c.heads, c.kv_heads, mcs["heads"])
        ttnn.deallocate(qkv)
        q, k = self._rotate_qk(q, k, cos, sin, True)
        a = self._decode_attention(q, k, v, pos, users)
        ttnn.deallocate(q)
        a = ttnn.to_memory_config(a, mcs["sdpa_out"])
        o = ops.join_heads(a, c.heads)
        ttnn.deallocate(a)
        o = ops.rows(ttnn.to_memory_config(o, ttnn.DRAM_MEMORY_CONFIG), users)
        y = ops.linear(o, self.wo, ops.fidelity_for(self.o_fmt))
        ttnn.deallocate(o)
        return ops.rows(y, users)


class DenseMlp:
    """A layer in mlp_only_layers: down(silu(gate(x)) * up(x))."""

    def __init__(self, model, i):
        ex = model.export
        p = f"{ex.prefix}layers.{i}.{MOE}"
        self.mlp = ops.SwiGLU(
            model.device,
            ex.get(p + "w1.weight"),
            ex.get(p + "w3.weight"),
            ex.get(p + "w2.weight"),
            [ex.formats[i, MOE + w] for w in ("w1", "w3", "w2")],
        )

    def __call__(self, x32, n):
        import ttnn

        xb = ttnn.typecast(x32, ttnn.bfloat16)
        y = self.mlp(xb)
        ttnn.deallocate(xb)
        out = ttnn.typecast(ops.rows(y, x32.shape[-2]), ttnn.float32)
        ttnn.deallocate(y)
        return out


def pack_experts(ex, i, c):
    """The routed experts as torch tensors in TT-NN's layout: gate|up [1, E, dim, 2W] (gate and up
    joined along the output at W, a whole number of tiles) and down [1, E, W, dim]."""
    p = ex.prefix
    gu = torch.empty(1, c.experts, c.dim, 2 * c.width, dtype=torch.bfloat16)
    down = torch.empty(1, c.experts, c.width, c.dim, dtype=torch.bfloat16)
    for e in range(c.experts):
        gu[0, e, :, : c.width] = ex.get(expert_name(p, i, EXPERTS + "w1", e)).T
        gu[0, e, :, c.width :] = ex.get(expert_name(p, i, EXPERTS + "w3", e)).T
        down[0, e] = ex.get(expert_name(p, i, EXPERTS + "w2", e)).T
    return gu, down


class SparseMoe:
    """The sigmoid-routed experts with expert bias, plus the ungated shared expert."""

    def __init__(self, model, i):
        import ttnn

        ex, dev, c = model.export, model.device, model.cfg
        self.model, self.cfg, self.device = model, c, dev
        p = f"{ex.prefix}layers.{i}.{MOE}"
        self.gate = F32Linear(dev, ex.get(p + "gate.weight"), exact=True)
        self.bias = model.row(ex.get(p + "expert_bias"))
        self.shared = ops.SwiGLU(
            dev,
            ex.get(p + "shared_expert.w1.weight"),
            ex.get(p + "shared_expert.w3.weight"),
            ex.get(p + "shared_expert.w2.weight"),
            [ex.formats[i, SHARED + w] for w in ("w1", "w3", "w2")],
        )
        fmts = {ex.formats[i, EXPERTS + w] for w in ("w1", "w3")}
        if len(fmts) != 1:
            raise ExportError(f"layer {i}: expert w1 and w3 in different formats {fmts}")
        gu, down = pack_experts(ex, i, c)
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.gu = ttnn.as_tensor(
            gu,
            dtype=weights.dtype(fmts.pop()),
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dram,
        )
        self.down = ttnn.as_tensor(
            down,
            dtype=weights.dtype(ex.formats[i, EXPERTS + "w2"]),
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=dram,
        )
        del gu, down
        self.sparsity = ttnn.zeros(
            [1, 1, 1, c.experts],
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=dev,
            memory_config=dram,
        )
        self.programs = (_sparse_program(dev, 2 * c.width), _sparse_program(dev, c.dim))

    def route(self, x32):
        """(ids [R, k] uint32, weights [R, k] float32) for float32 rows x32 [1, 1, R, dim]."""
        import ttnn

        logits = self.gate(x32)
        scores = ttnn.sigmoid(logits)
        ttnn.deallocate(logits)
        biased = ttnn.add(scores, self.bias)
        top, ids = ttnn.topk(biased, k=self.cfg.k, dim=-1, largest=True, sorted=True)
        _free(biased, top)
        chosen = ttnn.gather(scores, -1, index=ids)
        ttnn.deallocate(scores)
        denom = ttnn.add(_sum_last(chosen), ROUTE_EPS)
        w = ttnn.div(chosen, denom)
        _free(chosen, denom)
        return ids, w

    def _row(self, x_row, ids_row, w_row):
        """The weighted sum of one row's k experts, float32 [1, 1, 1, dim]."""
        import ttnn

        c = self.cfg
        ids = ttnn.to_layout(ttnn.typecast(ids_row, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT)

        def project(a, b, compact):
            out = ttnn.sparse_matmul(
                a,
                b,
                sparsity=self.sparsity,
                indices=ids,
                is_input_a_sparse=compact,
                is_input_b_sparse=True,
                program_config=self.programs[int(compact)],
                compute_kernel_config=ops.compute_config(matmul=True, device=self.device),
            )
            return ttnn.reshape(out, (1, c.k, 1, b.shape[-1]))

        gu = project(x_row, self.gu, False)
        g = ttnn.slice(gu, [0, 0, 0, 0], [1, c.k, 1, c.width])
        u = ttnn.slice(gu, [0, 0, 0, c.width], [1, c.k, 1, 2 * c.width])
        ttnn.deallocate(gu)
        act = ttnn.multiply(g, u, input_tensor_a_activations=[ttnn.UnaryOpType.SILU])
        _free(g, u)
        d = project(act, self.down, True)
        _free(act, ids)
        w_rm = ttnn.to_layout(w_row, ttnn.ROW_MAJOR_LAYOUT)
        w = ttnn.to_layout(ttnn.reshape(w_rm, (1, c.k, 1, 1)), ttnn.TILE_LAYOUT)
        ttnn.deallocate(w_rm)
        weighted = ttnn.multiply(ttnn.typecast(d, ttnn.float32), w)
        _free(d, w)
        out = ttnn.sum(
            weighted,
            dim=1,
            keepdim=True,
            compute_kernel_config=_cc(),
            fast_and_approximate_mode=False,
        )
        ttnn.deallocate(weighted)
        return ops.rows(out, 1)

    def __call__(self, x32, n):
        """x32 float32 normed rows [1, 1, R, dim], of which the first n are real."""
        import ttnn

        c, rows = self.cfg, x32.shape[-2]
        ids, w = self.route(x32)
        xb = ttnn.typecast(x32, ttnn.bfloat16)
        parts = []
        for r in range(n):
            if rows == 1:  # a slice of the whole tensor is the tensor itself: keep it
                parts.append(self._row(xb, ids, w))
                continue
            x_row = ttnn.slice(xb, [0, 0, r, 0], [1, 1, r + 1, c.dim])
            i_row = ttnn.slice(ids, [0, 0, r, 0], [1, 1, r + 1, c.k])
            w_row = ttnn.slice(w, [0, 0, r, 0], [1, 1, r + 1, c.k])
            parts.append(self._row(x_row, i_row, w_row))
            _free(x_row, i_row, w_row)
        _free(ids, w)
        routed = parts[0] if n == 1 else ttnn.concat(parts, dim=2)
        if n > 1:
            _free(*parts)
        if n < rows:
            rm = ttnn.to_layout(routed, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(routed)
            rm = ttnn.pad(rm, [(0, 0), (0, 0), (0, rows - n), (0, 0)], 0.0)
            routed = ttnn.to_layout(rm, ttnn.TILE_LAYOUT)
            ttnn.deallocate(rm)
        shared = self.shared(xb)
        ttnn.deallocate(xb)
        s32 = ttnn.typecast(ops.rows(shared, rows), ttnn.float32)
        ttnn.deallocate(shared)
        out = ttnn.add(ops.rows(routed, rows), s32)
        _free(routed, s32)
        return out


class MaxwellLayer:
    """One decoder layer: attention and MLP, each between its mHC site's read and write."""

    def __init__(self, model, i):
        ex, c = model.export, model.cfg
        p = f"{ex.prefix}layers.{i}."
        self.model, self.i = model, i
        self.attn_hc = HyperConnection(model, p + "self_attn_hyper_connection.")
        self.mlp_hc = HyperConnection(model, p + "mlp_hyper_connection.")
        self.attn_norm = model.row(ex.get(p + "input_layernorm.weight"))
        self.mlp_norm = model.row(ex.get(p + "post_attention_layernorm.weight"))
        self.attn = Attention(model, i)
        self.mlp = SparseMoe(model, i) if c.is_moe(i) else DenseMlp(model, i)

    def _site(self, streams, hc, norm, branch):
        pre, post, res = hc.mappings(streams)
        agg = hc.aggregate(streams, pre)
        _free(pre)
        h = self.model.norm32(agg, norm)
        _free(agg)
        y = branch(h)
        _free(h)
        out = hc.expand_mix(y, streams, post, res)
        _free(y, post, res, *streams)
        return out

    def _attend(self, attend):
        import ttnn

        def branch(h32):
            hb = ttnn.typecast(h32, ttnn.bfloat16)
            y = attend(hb)
            ttnn.deallocate(hb)
            return y

        return branch

    def prefill(self, streams, cos, sin, n):
        streams = self._site(
            streams,
            self.attn_hc,
            self.attn_norm,
            self._attend(lambda h: self.attn.prefill(h, cos, sin)),
        )
        return self._site(streams, self.mlp_hc, self.mlp_norm, lambda h: self.mlp(h, n))

    def decode(self, streams, cos, sin, pos, mcs):
        streams = self._site(
            streams,
            self.attn_hc,
            self.attn_norm,
            self._attend(lambda h: self.attn.decode(h, cos, sin, pos, mcs)),
        )
        return self._site(streams, self.mlp_hc, self.mlp_norm, lambda h: self.mlp(h, 1))


class MaxwellMoe(Qwen3):
    """Maxwell MoE on one chip: prefill, greedy decode and the pcc layer hooks."""

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        import ttnn

        if trace:
            raise NotImplementedError("maxwell_moe: traced decode is not supported")
        if kernels.enabled():
            raise NotImplementedError("maxwell_moe: --kernels is not supported")
        c = Config(export.text_config)
        c.check_max_seq(max_seq)
        self.export, self.device, self.max_seq = export, device, max_seq
        self.trace, self._trace = False, None
        self.cfg = c
        ids = list(range(c.layers)) if layers is None else sorted(set(layers))
        validate_weights(export, c, ids, head)
        check_dram_budget(export, c, ids, head, max_seq, device)
        self.sum_rows, self.sum_cols = (
            ttnn.as_tensor(
                m.to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            for m in group_tables(c.streams)
        )
        self.rope = HfRope(device, c.head_dim, max_seq, c.theta)
        self.layers = {i: MaxwellLayer(self, i) for i in ids}
        self._mcs = {}
        self.mcs = self.decode_configs(1)
        self.head = self.khead = self.hc_head = None
        if head:
            ex = export
            self.embedding = ttnn.as_tensor(
                ex.get(ex.embed_name).to(torch.bfloat16),
                dtype=ttnn.bfloat16,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )
            self.final_norm = self.row(ex.get(f"{ex.prefix}norm.weight"))
            self.hc_head = HcHead(self)
            self.head, self.khead = head_for(self, ex, device)

    # constants and float32 helpers -------------------------------------------------------------

    def row(self, v):
        """A stored vector as a float32 row [1, 1, 1, W] on the device (exact: bf16 and float32
        values are float32 values)."""
        import ttnn

        return ttnn.as_tensor(
            v.float().reshape(1, 1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def norm32(self, x, w):
        """RMSNorm in float32: x * rsqrt(mean(x^2) + eps) * w."""
        import ttnn

        sq = ttnn.square(x)
        ss = _sum_last(sq)
        ttnn.deallocate(sq)
        ms = ttnn.add(ttnn.multiply(ss, 1.0 / x.shape[-1]), self.cfg.eps)
        inv = ttnn.reciprocal(ttnn.sqrt(ms))
        _free(ss, ms)
        y = ttnn.multiply(x, inv)
        ttnn.deallocate(inv)
        out = ttnn.multiply(y, w)
        ttnn.deallocate(y)
        return out

    def _group_sums(self, m, table):
        """Each value replaced by the sum of its row (or column) of the n x n matrix in its row:
        m [R, n * n] @ a 0/1 table, the float32 remainder split as in linear_f32."""
        return linear_f32(m, table)

    def sinkhorn(self, logits):
        """Upstream's Sinkhorn-Knopp projection of softmax(logits rows of n) [R, n * n]."""
        import ttnn

        eps = HC_EPS
        # Shift each row of the n x n matrix by its own maximum, as softmax over that row does: a
        # single maximum per token would underflow a row far below it to zeros, and its sum to 0.
        n = self.cfg.streams
        shifted = []
        for r in range(n):
            row = _col(logits, r * n, n)
            mx = ttnn.max(ttnn.fill_implicit_tile_padding(row, float("-inf")), dim=-1, keepdim=True)
            shifted.append(ttnn.subtract(row, mx))
            _free(row, mx)
        joined = ttnn.concat(shifted, dim=-1)
        _free(*shifted)
        e = ttnn.exp(joined, fast_and_approximate_mode=False)
        ttnn.deallocate(joined)

        def normalize(m, table, add_eps):
            s = self._group_sums(m, table)
            if add_eps:
                t = ttnn.add(s, eps)
                ttnn.deallocate(s)
                s = t
            out = ttnn.div(m, s)
            _free(m, s)
            return out

        m = normalize(e, self.sum_rows, False)  # the softmax of each row
        t = ttnn.add(m, eps)
        ttnn.deallocate(m)
        m = normalize(t, self.sum_cols, True)
        for _ in range(self.cfg.sinkhorn - 1):
            m = normalize(m, self.sum_rows, True)
            m = normalize(m, self.sum_cols, True)
        return m

    # the model --------------------------------------------------------------------------------

    def _streams(self, e):
        import ttnn

        x = ttnn.typecast(e, ttnn.float32)
        ttnn.deallocate(e)
        return [x, *(ttnn.clone(x) for _ in range(self.cfg.streams - 1))]

    def _greedy_streams(self, streams, last):
        """The greedy id after row `last` of the streams: HC head, final norm, head, argmax."""
        import ttnn

        h = self.hc_head(streams)
        _free(*streams)
        row = ttnn.slice(h, [0, 0, last, 0], [1, 1, last + 1, self.cfg.dim])
        normed = self.norm32(row, self.final_norm)
        hb = ttnn.typecast(normed, ttnn.bfloat16)
        _free(h, normed)
        out = self.greedy_normed(hb, 1)[0]
        ttnn.deallocate(hb)
        return out

    def prefill_streams(self, tokens):
        n = len(tokens)
        streams = self._streams(self.embed(self.ids(tokens)))
        cos, sin = self.rope.prefill(0, streams[0].shape[-2])
        for i in sorted(self.layers):
            streams = self.layers[i].prefill(streams, cos, sin, n)
        return streams

    def prefill(self, tokens):
        """Prefill the prompt from position 0 and return the greedy next token id."""
        if not 0 < len(tokens) <= self.max_seq:
            raise ValueError(f"{len(tokens)} prompt tokens for max_seq {self.max_seq}")
        return self._greedy_streams(self.prefill_streams(tokens), len(tokens) - 1)

    def decode_streams(self, token, pos):
        streams = self._streams(self.embed(self.ids([token]), rows=1))
        cur, idx = self.position(pos)
        cos, sin = self.rope.decode(idx, self.mcs["rope"])
        for i in sorted(self.layers):
            streams = self.layers[i].decode(streams, cos, sin, cur, self.mcs)
        _free(cos, sin, cur, idx)
        return streams

    def decode(self, token, pos):
        """Decode one token at pos and return the greedy next token id."""
        if not 0 <= pos < self.max_seq:
            raise ValueError(f"position {pos} is outside max_seq {self.max_seq}")
        return self._greedy_streams(self.decode_streams(token, pos), 0)

    # pcc hooks --------------------------------------------------------------------------------

    def _split(self, x):
        """[1, 1, R, n * dim] (any dtype) as n float32 streams."""
        import ttnn

        d = self.cfg.dim
        out = []
        for j in range(self.cfg.streams):
            s = ttnn.slice(x, [0, 0, 0, j * d], [1, 1, x.shape[-2], (j + 1) * d])
            out.append(_f32(s))
        return out

    def check_prefill(self, i, x, tokens):
        """Layer i's prefill of x [1, 1, T, n * dim] from position 0."""
        import ttnn

        cos, sin = self.rope.prefill(0, x.shape[-2])
        streams = self.layers[i].prefill(self._split(x), cos, sin, len(tokens))
        out = ttnn.concat(streams, dim=-1)
        _free(*streams)
        return out

    def check_decode(self, i, x, token, p):
        """Layer i's decode step of x [1, 1, 1, n * dim] at position p."""
        import ttnn

        cur, idx = self.position(p)
        cos, sin = self.rope.decode(idx, self.mcs["rope"])
        streams = self.layers[i].decode(self._split(x), cos, sin, cur, self.mcs)
        _free(cos, sin, cur, idx)
        out = ttnn.concat(streams, dim=-1)
        _free(*streams)
        return out

    def router_ids(self, i, rows):
        """The device router's expert ids [n, k] for float32 MLP inputs rows [n, dim] (torch)."""
        import ttnn

        n = rows.shape[0]
        pad = -(-n // TILE) * TILE
        t = torch.zeros(1, 1, pad, self.cfg.dim)
        t[0, 0, :n] = rows
        x = ttnn.from_torch(
            t,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )
        ids, w = self.layers[i].mlp.route(x)
        out = ttnn.to_torch(ids).reshape(pad, -1)[:n, : self.cfg.k].long()
        _free(x, ids, w)
        return out

    def verify(self, tokens, pos):
        raise NotImplementedError("maxwell_moe: speculative verification is not supported")
