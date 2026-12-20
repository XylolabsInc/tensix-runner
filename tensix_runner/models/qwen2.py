# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen2.5 dense on the shared Qwen3/Llama decoder.

The export supplies one format per matrix and BF16 Q/K/V biases. The biased projection and
untied BF16 head use stock TT-NN, including when the other projections use the dense reader.
At 2048 positions, the BFP4 and BFP8 tensor payloads fit 7B on Blackhole or Wormhole and 14B
on Blackhole. The 14B model requires Blackhole. Qwen2.5-1M uses dense Dual Chunk Attention.
"""

import errno
import math

import torch
from safetensors import SafetensorError

from .. import ops
from ..device import info
from ..export import ExportError
from . import qwen2_dca as dca
from .qwen3 import TILE, Config, Qwen3, Qwen3Layer

_QKV = tuple(f"self_attn.{role}_proj" for role in "qkv")
_TILE_BYTES = {"bfp4": 576, "bfp8": 1088, "bf16": 2048}


class Qwen2Config(Config):
    """Normalize the dense Qwen2 config and check the attention and RoPE layout."""

    def __init__(self, tc):
        self.dca = dca.DualChunk.parse(tc.get("dual_chunk_attention_config"))
        for key in ("use_sliding_window", "use_mrope", "o_proj_bias", "mlp_bias", "lm_head_bias"):
            if tc.get(key):
                raise NotImplementedError(f"Qwen2 does not support {key}")
        if any(kind != "full_attention" for kind in tc.get("layer_types") or ()):
            raise NotImplementedError("Qwen2 layer_types must all be full_attention")
        if tc.get("hidden_act", "silu") != "silu":
            raise NotImplementedError("Qwen2 hidden_act must be silu")

        super().__init__(tc)
        self.qk_norm = False
        self.intermediate = tc["intermediate_size"]
        self.max_position_embeddings = tc["max_position_embeddings"]
        self.q_width = self.heads * self.head_dim
        self.kv_width = self.kv_heads * self.head_dim
        if (
            self.dim % TILE
            or self.head_dim <= 0
            or (self.head_dim != TILE and self.head_dim % (2 * TILE))
            or self.q_width % TILE
            or self.kv_width % TILE
        ):
            raise NotImplementedError("Qwen2 needs tile-aligned hidden, Q, K and V head layouts")
        if self.kv_heads <= 0 or self.heads % self.kv_heads:
            raise NotImplementedError("Qwen2 needs an equal group of Q heads per K/V head")

        q, k, h, m = self.q_width, self.kv_width, self.dim, self.intermediate
        self.projection_shapes = {
            _QKV[0]: (q, h),
            _QKV[1]: (k, h),
            _QKV[2]: (k, h),
            "self_attn.o_proj": (h, q),
            "mlp.gate_proj": (m, h),
            "mlp.up_proj": (m, h),
            "mlp.down_proj": (h, m),
        }

    def _rope_config(self, tc, llama):
        if tc.get("partial_rotary_factor") not in (None, 1.0):
            raise NotImplementedError("Qwen2 does not support partial_rotary_factor")
        for field in ("rope_scaling", "rope_parameters"):
            rope = tc.get(field)
            if rope is None:
                continue
            if not isinstance(rope, dict):
                raise NotImplementedError(f"Qwen2 requires default RoPE in {field}")
            if any(rope.get(key, "default") != "default" for key in ("type", "rope_type")):
                raise NotImplementedError(f"Qwen2 requires default rope_type in {field}")
            if rope.get("partial_rotary_factor") not in (None, 1.0):
                raise NotImplementedError(
                    f"Qwen2 does not support partial_rotary_factor in {field}"
                )
            if rope.keys() - {"rope_type", "type", "rope_theta", "partial_rotary_factor"}:
                raise NotImplementedError(f"Qwen2 requires default RoPE in {field}")
        rp = tc.get("rope_parameters") or {}
        rs = tc.get("rope_scaling") or {}
        if "rope_theta" in rp and "rope_theta" in rs and rp["rope_theta"] != rs["rope_theta"]:
            raise ExportError(
                f"Qwen2 conflicting rope_theta in rope_parameters ({rp['rope_theta']!r}) "
                f"and rope_scaling ({rs['rope_theta']!r})"
            )
        theta = rp.get("rope_theta", rs.get("rope_theta", tc.get("rope_theta", 1e4)))
        if not isinstance(theta, (int, float)) or not math.isfinite(theta) or theta <= 0:
            raise ExportError(f"Qwen2 rope_theta must be positive and finite, got {theta!r}")
        return theta, None


def _check_biases(export, head_name):
    """Check for biases on the output projection, MLP and LM head."""
    head_bias = head_name.removesuffix(".weight") + ".bias" if isinstance(head_name, str) else None
    for name in export.weight_map:
        if name.endswith(".bias") and (
            name == head_bias
            or name.endswith(("lm_head.bias", ".self_attn.o_proj.bias"))
            or ".mlp." in name
        ):
            raise NotImplementedError(f"Qwen2 does not support {name}")


def _resident_bytes(export, config, layers, max_seq, head):
    """Tile-rounded matrices, row-major norms, padded biases, cache and both RoPE layouts."""
    c = config
    norm = 2 * c.dim
    bias = 2 * TILE * (c.q_width + 2 * c.kv_width)
    cache = 4 * max_seq * c.kv_width + 4 * (max_seq // TILE)
    if c.dca and max_seq > c.dca.chunk_size:
        rope = (4 * (c.dca.chunk_size + 1) + 2 * max_seq) * c.head_dim
    else:
        rope = 8 * max_seq * c.head_dim
    total = rope + len(layers) * (2 * norm + bias + cache)
    if head:
        total += 4 * c.vocab * c.dim + norm
    for i in layers:
        fmts = {}
        for proj, (out_dim, in_dim) in c.projection_shapes.items():
            fmt = export.formats.get((i, proj))
            if fmt not in _TILE_BYTES:
                raise ExportError(f"layer {i}: no supported format for {proj}")
            fmts[proj] = fmt
            tiles = (-(-out_dim // TILE)) * (-(-in_dim // TILE))
            total += tiles * _TILE_BYTES[fmt]
        if len({fmts[proj] for proj in _QKV}) != 1:
            raise NotImplementedError(f"layer {i}: Qwen2 Q, K and V must share a format")
    return total


def _tensor(export, name, shape, dtype=None):
    """Read a QKV tensor and report missing or malformed values as export errors."""
    try:
        value = export.get(name)
    except (KeyError, FileNotFoundError, SafetensorError) as exc:
        raise ExportError(f"could not read {name}: {exc}") from exc
    if tuple(value.shape) != shape:
        raise ExportError(f"{name}: expected shape {shape}, got {tuple(value.shape)}")
    if dtype is not None and value.dtype != dtype:
        raise ExportError(f"{name}: expected {dtype}, got {value.dtype}")
    return value


class Qwen2Layer(Qwen3Layer):
    """The shared attention and SwiGLU layer with one biased QKV projection."""

    def _load_qkv(self, prefix, fmt):
        import ttnn

        from ..device import chips

        ex, dev, c = self.model.export, self.model.device, self.model.cfg
        weights, biases = [], []
        for proj in _QKV:
            shape = c.projection_shapes[proj]
            weights.append(_tensor(ex, prefix + proj + ".weight", shape))
            biases.append(_tensor(ex, prefix + proj + ".bias", (shape[0],), torch.bfloat16))
        n_chips = chips(dev)
        if getattr(self, "head_sharded", False) and n_chips > 1:
            hd = c.head_dim
            q_w, k_w, v_w = weights
            q_b, k_b, v_b = biases
            qs = q_w.chunk(n_chips, dim=0)
            ks = [k_w[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            vs = [v_w[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            wqkv = torch.cat(
                [torch.cat((qs[r], ks[r], vs[r]), dim=0) for r in range(n_chips)], dim=0
            )
            qbs = q_b.chunk(n_chips, dim=0)
            kbs = [k_b[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            vbs = [v_b[s0 * hd : s1 * hd] for s0, s1 in self._kv_slices]
            bqkv = torch.cat(
                [torch.cat((qbs[r], kbs[r], vbs[r]), dim=0) for r in range(n_chips)], dim=0
            )
        else:
            wqkv = torch.cat(weights)
            bqkv = torch.cat(biases)
        w_dev = ops.matrix(dev, wqkv, fmt(_QKV[0]), kernel=False)
        bias_kw = {}
        if n_chips > 1:
            bias_kw["mesh_mapper"] = (
                ttnn.ShardTensorToMesh(dev, dim=-1)
                if id(w_dev) in ops._COLUMN_SPLIT
                else ttnn.ReplicateTensorToMesh(dev)
            )
        self.bqkv = ttnn.as_tensor(
            bqkv.reshape(1, 1, 1, -1).contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=dev,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            **bias_kw,
        )
        return w_dev

    def _project_qkv(self, x, decode=False):
        import ttnn

        from ..device import chips

        dev = self.model.device
        y = ttnn.linear(
            x,
            self.wqkv,
            bias=self.bqkv,
            dtype=ttnn.bfloat16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            compute_kernel_config=ops.compute_config("hifi4", matmul=True, device=dev),
        )
        if not getattr(self, "head_sharded", False) and id(self.wqkv) in ops._COLUMN_SPLIT:
            y = ttnn.all_gather(
                y,
                dim=3,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                **ops._ccl_kwargs(ttnn, op="all_gather", n_chips=chips(dev), device=dev),
            )
        return y

    def prefill_block(self, x, cos, sin, *, start=0):
        qkv = self._project_qkv(self._input_norm(x))
        q, k, v = ops.split_qkv(qkv, self.local_heads, self.local_kv_heads)
        del qkv
        q, k = self._rotate_qk(q, k, cos, sin, False)
        a = dca.attend(self.model, self.kv, q, k, v, start=start)
        del q, k, v
        return self._rest(x, ops.join_heads(a))


class _DualChunkLayer(Qwen2Layer):
    """Keep the original projection, cache layout and residual path."""

    def _rotate_qk(self, q, k, cos, sin, decode):
        import ttnn

        key = self._rotate(k, cos[0], sin[0], decode)
        queries = []
        for c, s in zip(cos[1:], sin[1:], strict=True):
            part = self._rotate(q, c, s, decode)
            if decode:
                part = ttnn.sharded_to_interleaved(part, ttnn.DRAM_MEMORY_CONFIG)
            queries.append(part)
        return (queries[0] if len(queries) == 1 else ttnn.concat(queries, dim=3)), key

    def prefill(self, x, cos, sin):
        return self.prefill_block(x, cos, sin)

    def _decode_attention(self, q, k, v, pos, users):
        return dca.attend(self.model, self.kv, q, k, v, pos=pos, users=users)


class Qwen2(Qwen3):
    """One sequence and one chip, with a DRAM capacity check for the selected cache and weights."""

    _layer_type = Qwen2Layer

    def __init__(self, export, device, max_seq=1024, layers=None, head=True, trace=False):
        c = Qwen2Config(export.text_config)
        if (
            not isinstance(max_seq, int)
            or not 0 < max_seq <= c.max_position_embeddings
            or max_seq % TILE
        ):
            raise ValueError(
                f"Qwen2 max_seq={max_seq}: expected a positive multiple of {TILE} "
                f"up to {c.max_position_embeddings}"
            )
        self._dual_chunk = c.dca is not None and max_seq > c.dca.chunk_size
        if self._dual_chunk:
            if c.dca.groups(max_seq) * c.head_dim > 512:
                raise ValueError(f"Qwen2 max_seq={max_seq} exceeds the 512-wide DCA head limit")
            self._layer_type = _DualChunkLayer
        ids = range(c.layers) if layers is None else tuple(dict.fromkeys(layers))
        named_head = export.head_name if head else export.manifest.get("lm_head_tensor")
        _check_biases(export, named_head)
        if head and export.head_format != "bf16":
            raise NotImplementedError("Qwen2 requires a BF16 head")
        resident = _resident_bytes(export, c, ids, max_seq, head)

        import ttnn

        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        free = view.num_banks * view.total_bytes_free_per_bank
        if resident > free:
            raise MemoryError(
                f"Qwen2 max_seq={max_seq}: {resident} bytes of resident tensors exceed "
                f"{free} bytes of free DRAM on {info(device)}"
            )
        if self._dual_chunk and ids:
            workspace = c.dca.workspace_bytes(c, max_seq)
            if resident + workspace > free:
                raise MemoryError(
                    f"Qwen2 max_seq={max_seq}: {resident} resident + {workspace} DCA workspace "
                    f"bytes exceed {free} bytes of free DRAM"
                )
        if c.dim == 5120 and info(device).arch != "blackhole":
            raise NotImplementedError("Qwen2.5-14B requires Blackhole")
        try:
            self._load(export, device, max_seq, ids, head, trace, c)
        except (MemoryError, OSError, RuntimeError) as exc:
            if (
                isinstance(exc, MemoryError)
                or isinstance(exc, OSError)
                and exc.errno == errno.ENOMEM
                or "out of memory" in str(exc).casefold()
            ):
                raise MemoryError(f"Qwen2 allocation at max_seq={max_seq}: {exc}") from exc
            raise

    def _load_rope(self, inv):
        if self._dual_chunk:
            return dca.DualChunkRope(self.device, self.cfg, self.max_seq)
        return super()._load_rope(inv)

    def position(self, pos, device=True, *, rope_pos=None):
        if not 0 <= pos < self.max_seq:
            raise ValueError(f"Qwen2 position {pos} outside max_seq={self.max_seq}")
        if not self._dual_chunk:
            return super().position(pos, device=device, rope_pos=rope_pos)
        if rope_pos is not None and rope_pos != pos:
            raise ValueError("Qwen2 dual-chunk positions must match their KV rows")
        return self._positions(pos, 1, device)

    def _positions(self, start, n, device):
        import ttnn

        idx = self.rope.positions(start, n, device=device)
        cur = ttnn.from_torch(
            torch.arange(start, start + n, dtype=torch.int32),
            dtype=ttnn.int32,
            device=self.device if device else None,
        )
        return cur, idx

    def verify(self, tokens, pos):
        n = len(tokens)
        if not 1 <= n <= TILE or pos < 0 or pos + n > self.max_seq:
            raise ValueError(f"Qwen2 verify {n} rows at {pos} outside max_seq={self.max_seq}")
        if not self._dual_chunk:
            return super().verify(tokens, pos)
        cur, idx = self._positions(pos, n, True)
        x = self._decode_layers(self.embed(self.ids(tokens), rows=n), cur, idx, n)
        return self.greedy(x, n), x

    def check_prefill(self, i, x, tokens):
        if not self._dual_chunk:
            return super().check_prefill(i, x, tokens)
        return self.layers[i].prefill(x, *self.rope.prefill(0, x.shape[-2], len(tokens)))

    def prefill(self, tokens):
        if not 0 < len(tokens) <= self.max_seq:
            raise ValueError(f"Qwen2 prompt length {len(tokens)} outside max_seq={self.max_seq}")
        if not self._dual_chunk and (self.cfg.dca is None or len(tokens) <= dca.PREFILL_ROWS):
            return super().prefill(tokens)

        import ttnn

        self.release_trace()
        for start in range(0, len(tokens), dca.PREFILL_ROWS):
            block = tokens[start : start + dca.PREFILL_ROWS]
            x = self.embed(self.ids(block))
            if self._dual_chunk:
                rotary = self.rope.prefill(start, x.shape[-2], len(tokens))
            else:
                rotary = self.rope.prefill(start, x.shape[-2])
            for i in sorted(self.layers):
                x = self.layers[i].prefill_block(x, *rotary, start=start)
            if start + len(block) == len(tokens):
                row = x[:, :, len(block) - 1 : len(block), :]
                return self.greedy(row, 1)[0]
            ttnn.deallocate(x)

    def _load_head(self):
        ex = self.export
        return ops.matrix(self.device, ex.get(ex.head_name), ex.head_format, kernel=False), None
