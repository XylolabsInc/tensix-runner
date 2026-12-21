# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Looped Llama decoder for Nanbeige (shared physical layers, per-loop KV caches)."""

import os

from .. import kernels, ops
from ..kv import PagedKV
from ..rope import HfRope
from .qwen3 import Qwen3, Qwen3Layer


def _num_loops(tc):
    """Number of decoder loops configured on a Nanbeige checkpoint."""
    loop_weights = tc.get("loop_loss_weights")
    if loop_weights:
        return len(loop_weights) + 1
    return int(tc.get("num_loops", 1))


class Nanbeige(Qwen3):
    """Nanbeige looped Llama decoder: executes physical layers `num_loops` times per token with
    distinct KV caches per (loop, layer) and optional inter-loop RMSNorm."""

    def __init__(
        self,
        export,
        device,
        max_seq=128,
        layers=None,
        head=True,
        trace=False,
        **kw,
    ):
        tc = export.text_config
        self.num_loops = _num_loops(tc)
        if self.num_loops < 1:
            raise ValueError(f"nanbeige: num_loops must be >= 1, got {self.num_loops}")
        self.skip_loop_final_norm = bool(tc.get("skip_loop_final_norm", False))
        super().__init__(
            export,
            device,
            max_seq=max_seq,
            layers=layers,
            head=head,
            trace=trace,
            llama=True,
            **kw,
        )
        if (
            self.num_loops > 1
            and not self.skip_loop_final_norm
            and getattr(self, "final_norm", None) is None
        ):
            self.final_norm = self._load_final_norm(export.get(f"{export.prefix}norm.weight"))
        self.loop_kvs = [{i: layer.kv for i, layer in self.layers.items()}]
        for _ in range(1, self.num_loops):
            self.loop_kvs.append(
                {
                    i: PagedKV(device, layer.local_kv_heads, self.cfg.head_dim, max_seq)
                    for i, layer in self.layers.items()
                }
            )

    def _bind_loop_kv(self, loop_idx):
        kvs = self.loop_kvs[loop_idx]
        for i, layer in self.layers.items():
            layer.kv = kvs[i]

    def prefill_layers(self, x):
        import ttnn

        rotary = self._prefill_position(x.shape[-2])
        order = sorted(self.layers)
        for loop_idx in range(self.num_loops):
            self._bind_loop_kv(loop_idx)
            for i in order:
                x = self.layers[i].prefill(x, *rotary)
            if not self.skip_loop_final_norm and loop_idx < self.num_loops - 1:
                xn = self._norm_final(x)
                ttnn.deallocate(x)
                x = xn
        return x

    def _decode_layers(self, x, cur, idx, users=1):
        import ttnn

        # The KV pages change between loops, the absolute rotary position does not.
        rotary = self._decode_rotary(idx, self.decode_configs(users))
        for loop_idx in range(self.num_loops):
            self._bind_loop_kv(loop_idx)
            x = super()._decode_layers(x, cur, idx, users=users, rotary=rotary)
            if not self.skip_loop_final_norm and loop_idx < self.num_loops - 1:
                xn = self._norm_final(x)
                ttnn.deallocate(x)
                x = xn
        return x

    def _decode_step(self, ids, cur, idx):
        """One looped decode step on the device, keeping the fast 1-chip L1 fused norm path."""
        import ttnn

        n_ch = getattr(self, "n_chips", 1)
        if (
            kernels.enabled()
            and self.layers
            and getattr(self, "final_norm", None) is not None
            and self.cfg.residual_multiplier == 1.0
            and isinstance(self.rope, HfRope)
            and not getattr(self.rope, "fp32", False)
            and (
                (
                    n_ch == 2
                    and os.environ.get("TENSIX_TP2_FUSE_R2N", "1") != "0"
                    and os.environ.get("TENSIX_TP2_DENSE_CCL", "1") != "0"
                )
                or (n_ch == 1 and os.environ.get("TENSIX_1C_DENSE_NORM", "1") != "0")
            )
            and all(
                type(l) is Qwen3Layer
                and l.attn_scale is None
                and l.mlp_scale is None
                and getattr(l, "attn_prep_k", None) is not None
                and isinstance(l.wo, kernels.Weight)
                and getattr(l.wo, "_fast", None) is not None
                and getattr(l.mlp, "_glu_weight", None) is not None
                and isinstance(l.mlp.down, kernels.Weight)
                and getattr(l.mlp.down, "_fast", None) is not None
                and (
                    n_ch == 1
                    or (
                        getattr(l.wo, "mesh_axis", "col") == "row"
                        and getattr(l.mlp.down, "mesh_axis", "col") == "row"
                    )
                )
                for l in self.layers.values()
            )
        ):
            l1 = ttnn.L1_MEMORY_CONFIG
            x = self.embed(ids, rows=1)
            x_l1 = ttnn.to_memory_config(x, l1)
            ttnn.deallocate(x)
            x = x_l1
            mcs = self.decode_configs(1)
            cos = ttnn.unsqueeze_to_4D(
                ttnn.embedding(idx, self.rope.cos_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
            )
            sin = ttnn.unsqueeze_to_4D(
                ttnn.embedding(idx, self.rope.sin_rows, layout=ttnn.TILE_LAYOUT, memory_config=l1)
            )
            ids_l = sorted(self.layers)
            h = ops.rows(ops.rms_norm(x, self.layers[ids_l[0]].attn_norm, self.cfg.eps, mc=l1), 1)
            for loop_idx in range(self.num_loops):
                self._bind_loop_kv(loop_idx)
                last_loop = loop_idx == self.num_loops - 1
                for k, i in enumerate(ids_l):
                    last_layer = k + 1 == len(ids_l)
                    if not last_layer:
                        next_w = self.layers[ids_l[k + 1]].attn_norm
                    elif last_loop or not self.skip_loop_final_norm:
                        next_w = self.final_norm
                    else:
                        next_w = self.layers[ids_l[0]].attn_norm
                    res = self.layers[i].decode(x, cos, sin, cur, mcs, h_in=h, next_norm=next_w)
                    ttnn.deallocate(h)
                    if isinstance(res, tuple):
                        x_raw, h_out = res
                        if h_out is None:
                            h_out = ops.rows(ops.rms_norm(x_raw, next_w, self.cfg.eps, mc=l1), 1)
                    else:
                        x_raw = res
                        h_out = ops.rows(ops.rms_norm(x_raw, next_w, self.cfg.eps, mc=l1), 1)
                    if last_layer and not last_loop and not self.skip_loop_final_norm:
                        ttnn.deallocate(x_raw)
                        x = h_out
                        h = ops.rows(
                            ops.rms_norm(x, self.layers[ids_l[0]].attn_norm, self.cfg.eps, mc=l1),
                            1,
                        )
                    else:
                        x, h = x_raw, h_out
            ttnn.deallocate(cos)
            ttnn.deallocate(sin)
            ttnn.deallocate(x)
            top = self._head_top1(h)
            ttnn.deallocate(h)
            return top
        x = self._decode_layers(self.embed(ids, rows=1), cur, idx)
        return self._top1(x)

    def check_prefill(self, i, x, tokens):
        self.layers[i].kv = self.loop_kvs[0][i]
        return super().check_prefill(i, x, tokens)

    def check_decode(self, i, x, token, p):
        self.layers[i].kv = self.loop_kvs[0][i]
        return super().check_decode(i, x, token, p)
