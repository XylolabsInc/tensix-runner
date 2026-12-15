# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The six stages of the RLDX-1.1 GR-1 policy on one Tensix device, with stored or device noise."""

import json
import math
from pathlib import Path

import torch

from .. import ops
from .rldx_io import JOINTS, TEXT, VISION, patch_coordinates, patches, prompt_ids, text_positions


class Policy:
    """Load matrices on first use. A second observation reuses the device weights and tables."""

    def __init__(self, export, device, processor):
        import ttnn

        self.tt, self.ex, self.device = ttnn, export, device
        self.processor = Path(processor)
        self.vlm = json.loads((self.processor / "config.json").read_text())
        self.image = json.loads((self.processor / "preprocessor_config.json").read_text())
        self.cache = {}
        self.compute = ops.compute_config("hifi4")
        self.matmul = ops.compute_config("hifi4", matmul=True, device=device)

    def upload(self, data, dtype=None, row_major=False):
        t = self.tt
        return t.as_tensor(
            data.contiguous(),
            dtype=dtype or t.bfloat16,
            device=self.device,
            layout=t.ROW_MAJOR_LAYOUT if row_major else t.TILE_LAYOUT,
            memory_config=t.DRAM_MEMORY_CONFIG,
        )

    def cast(self, x, dtype):
        return x if x.dtype == dtype else self.tt.typecast(x, dtype)

    def fp(self, x):
        return self.cast(x, self.tt.float32)

    def bf(self, x):
        return self.cast(x, self.tt.bfloat16)

    def param(self, name, row_major=False, category=None):
        """A bias, norm or embedding table stays in bf16 DRAM."""
        key = (name, row_major, category)
        if key not in self.cache:
            w = self.ex.get(name)
            if category is not None:
                w = w[category]
            self.cache[key] = self.upload(w, row_major=row_major)
        return self.cache[key]

    def project(self, x, name, category=None):
        """Apply a linear or flattened convolution packed as [in, out] at its declared format."""
        weight = name + (".weight" if category is None else ".W")
        key = (weight, category)
        if key not in self.cache:
            w = self.ex.get(weight)
            w = w.flatten(1) if category is None else w[category].T
            self.cache[key] = ops.matrix(
                self.device, w, self.ex.matrix_formats[weight], kernel=False
            )
        y = ops.linear(self.bf(x), self.cache[key])
        bias = name + (".bias" if category is None else ".b")
        return y + self.param(bias, category=category) if bias in self.ex.weight_map else y

    def norm(self, x, name=None, rms=False, eps=1e-6):
        """Normalize the final axis and apply any affine scale and bias in float32."""
        t = self.tt
        func = t.rms_norm if rms else t.layer_norm
        y = func(self.fp(x), epsilon=eps, compute_kernel_config=self.compute)
        if name:
            y = y * self.fp(self.param(name + ".weight"))
            if name + ".bias" in self.ex.weight_map:
                y = y + self.fp(self.param(name + ".bias"))
        return self.bf(y)

    def rows(self, name, ids):
        """Look up token or position rows in the device's bf16 embedding table."""
        t = self.tt
        index = self.upload(torch.as_tensor(ids, dtype=torch.int32).reshape(1, -1), t.uint32, True)
        table = self.param(name, row_major=True)
        y = t.embedding(index, table, layout=t.TILE_LAYOUT)
        return t.reshape(y, (len(ids), table.shape[-1]))

    def heads(self, x, batch, count):
        t = self.tt
        dim = x.shape[-1] // count
        return t.permute(t.reshape(x, (batch, -1, count, dim)), (0, 2, 1, 3))

    def attend(self, q, k, v, causal=False):
        """Compute float32 attention scores and softmax independently for each batch and head."""
        t = self.tt
        score = t.matmul(
            q, t.transpose(k, -2, -1), dtype=t.float32, compute_kernel_config=self.matmul
        )
        score = score * (q.shape[-1] ** -0.5)
        if causal:
            n = q.shape[-2]
            mask = t.triu(
                t.ones((1, 1, n, n), device=self.device, dtype=t.float32, layout=t.TILE_LAYOUT),
                diagonal=1,
            )
            score = score + mask * -1e30
        prob = t.softmax(score, dim=-1, compute_kernel_config=self.compute)
        out = t.matmul(self.bf(prob), v, compute_kernel_config=self.matmul)
        return t.reshape(t.permute(out, (0, 2, 1, 3)), (q.shape[0], q.shape[2], -1))

    def rotate(self, x, cosine, sine):
        """Rotate the first half of each Qwen head against its second half."""
        t = self.tt
        half = x.shape[-1] // 2
        other = t.concat([t.neg(x[..., half:]), x[..., :half]], dim=-1)
        return self.bf(self.fp(x) * cosine + self.fp(other) * sine)

    def frequencies(self, exponents, theta, divisor):
        """Construct inverse RoPE frequencies on the device from integer frequency indices."""
        x = self.upload(torch.as_tensor(exponents, dtype=torch.int32), self.tt.float32)
        return self.tt.exp(x * (-math.log(theta) / divisor))

    def image_input(self, rgb):
        """Normalize raw patches on the device and interpolate the learned vision position table."""
        t = self.tt
        raw = self.upload(patches(rgb), t.float32)
        channels = self.image.get("image_processor", self.image)
        mean, std = (
            torch.tensor(channels[k], dtype=torch.float32).repeat_interleave(512)
            for k in ("image_mean", "image_std")
        )
        x = (
            raw * channels.get("rescale_factor", 1 / 255) - self.upload(mean, t.float32)
        ) / self.upload(std, t.float32)
        x = self.project(x, VISION + "patch_embed.proj")
        # Four neighbors on the learned square table; integer numerators encode align_corners=True.
        side = math.isqrt(self.ex.part(VISION + "pos_embed.weight").get_shape()[0])
        row, col = patch_coordinates()
        r, c = row * (side - 1), col * (side - 1)
        position = None
        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
            iy = (r // 15 + dy).clamp(max=side - 1)
            ix = (c // 15 + dx).clamp(max=side - 1)
            numer = (r % 15 if dy else 15 - r % 15) * (c % 15 if dx else 15 - c % 15)
            term = self.fp(self.rows(VISION + "pos_embed.weight", iy * side + ix)) * (
                self.upload(numer[:, None], t.float32) / 225.0
            )
            position = term if position is None else position + term
        return self.fp(x) + position, row, col

    def vision_rope(self, row, col):
        t = self.tt
        cfg = self.vlm["vision_config"]
        head = cfg["hidden_size"] // cfg["num_heads"]
        freq = self.frequencies(torch.arange(0, head // 2, 2), 10000, head // 2)
        angles = t.concat([self.upload(p[:, None], t.float32) * freq for p in (row, col)], dim=-1)
        angles = t.concat([angles, angles], dim=-1)
        return t.cos(angles), t.sin(angles)

    def vision_block(self, x, i, rotation):
        t = self.tt
        n = self.vlm["vision_config"]["num_heads"]
        p = VISION + f"blocks.{i}."
        qkv = self.project(self.norm(x, p + "norm1"), p + "attn.qkv")
        width = x.shape[-1]
        q, k, v = (self.heads(qkv[..., j * width : (j + 1) * width], 4, n) for j in range(3))
        a = self.attend(self.rotate(q, *rotation), self.rotate(k, *rotation), v)
        x = self.fp(x) + self.fp(self.project(a, p + "attn.proj"))
        h = self.project(self.norm(x, p + "norm2"), p + "mlp.linear_fc1")
        act = self.vlm["vision_config"].get("hidden_act", "gelu_pytorch_tanh")
        h = ops.gelu_tanh(h) if act == "gelu_pytorch_tanh" else t.gelu(h)
        return x + self.fp(self.project(h, p + "mlp.linear_fc2"))

    def motion(self, x, order):
        """Correlate five temporal offsets, gather 9x9 windows and normalize each offset."""
        t = self.tt
        p = VISION + "motion_block."
        enc = p + "stss_encoders.0."
        raster = self.reorder(x, order.argsort())
        h = self.fp(self.project(self.norm(raster, enc + "ln_pre"), enc + "in_proj"))
        h = self.bf(h * t.rsqrt(t.clamp(t.sum(h * h, dim=-1, keepdim=True), min=1e-24)))
        xy = torch.arange(256).reshape(-1, 1)
        delta = torch.arange(81).reshape(1, -1)
        y, z = xy // 16 + delta // 9 - 4, xy % 16 + delta % 9 - 4
        valid = (y >= 0) & (y < 16) & (z >= 0) & (z < 16)
        indices = (y.clamp(0, 15) * 16 + z.clamp(0, 15)).expand(4, -1, -1)
        idx = self.upload(indices, t.uint32)
        mask = self.upload(valid.to(torch.int32), t.bfloat16)
        parts = []
        for dt in range(-2, 3):
            target = t.concat(
                [
                    h[min(3, max(0, frame + dt)) : min(3, max(0, frame + dt)) + 1]
                    for frame in range(4)
                ],
                dim=0,
            )
            corr = t.matmul(h, t.transpose(target, -1, -2), compute_kernel_config=self.matmul)
            local = t.gather(corr, 2, idx) * mask
            u = self.fp(self.project(local, enc + "stss_extraction.conv0.0"))
            mean = t.mean(u)
            center = u - mean
            group = center * t.rsqrt(t.mean(center * center) + 1e-5)
            norm = enc + "stss_extraction.conv0.1"
            parts.append(
                t.gelu(
                    self.bf(
                        group * self.fp(self.param(norm + ".weight"))
                        + self.fp(self.param(norm + ".bias"))
                    )
                )
            )
        h = t.gelu(self.project(t.concat(parts, dim=-1), enc + "stss_integration.fuse.1"))
        h = self.project(self.project(h, enc + "out_proj"), p + "out_proj")
        return x + self.fp(self.reorder(h, order))

    def reorder(self, x, indices):
        t = self.tt
        idx = indices.reshape(1, -1, 1).expand(x.shape[0], -1, x.shape[-1])
        return t.gather(x, 1, self.upload(idx, t.uint32))

    def merge(self, x, name, deep):
        t = self.tt
        shape = (256, 4 * x.shape[-1])
        y = self.norm(t.reshape(x, shape) if deep else x, name + ".norm")
        y = self.project(t.reshape(y, shape), name + ".linear_fc1")
        return self.project(t.gelu(y), name + ".linear_fc2")

    def splice(self, x, images, starts, add=False):
        """Replace or add the four frame embeddings at their image-token spans."""
        parts, begin = [], 0
        for j, start in enumerate(starts):
            if begin < start:
                parts.append(x[begin:start])
            frame = self.fp(images[64 * j : 64 * (j + 1)])
            parts.append(x[start : start + 64] + frame if add else frame)
            begin = start + 64
        if begin < x.shape[0]:
            parts.append(x[begin:])
        return self.tt.concat(parts, dim=0)

    def decoder_mlp(self, x, prefix):
        """Load the three decoder projections into the same SwiGLU used by the Qwen3 family."""
        if prefix not in self.cache:
            names = [prefix + side + "_proj.weight" for side in ("gate", "up", "down")]
            gate, up, down = (self.ex.get(name) for name in names)
            formats = [self.ex.matrix_formats[name] for name in names]
            self.cache[prefix] = ops.SwiGLU(self.device, gate, up, down, formats)
        return self.cache[prefix](x)

    def decoder(self, ids, images, deep, *, first=0, stop=None, residual=None):
        """Run the decoder, optionally resuming at a saved layer input or stopping at a boundary."""
        t = self.tt
        c = self.vlm["text_config"]
        depth = self.ex.config["select_layer"]
        stop = depth if stop is None else stop
        if not 0 <= first < stop <= depth or (residual is None) != (first == 0):
            raise ValueError("invalid decoder window or missing layer input")
        pos, starts = text_positions(ids, self.vlm["image_token_id"])
        begin, end = starts[0] - 1, starts[-1] - 1
        if first == 0:
            x = self.splice(self.fp(self.rows(TEXT + "embed_tokens.weight", ids)), images, starts)
            x = t.concat([x, self.fp(self.param("backbone.cog_emb"))], dim=0)
        else:
            x = residual
            if first > 4:
                pos = torch.cat((pos[: begin + 1], pos[end:]))
        head = c.get("head_dim", c["hidden_size"] // c["num_attention_heads"])
        rope = c.get("rope_scaling") or c.get("rope_parameters") or {}
        sec = rope.get("mrope_section", [24, 20, 20])
        axis = [j % 3 if j % 3 and j // 3 < sec[j % 3] else 0 for j in range(head // 2)]
        freq = self.frequencies(
            torch.arange(0, head, 2), rope.get("rope_theta", c.get("rope_theta", 5000000)), head
        )
        angles = self.upload(pos[:, axis], t.float32) * freq
        angles = t.concat([angles, angles], dim=-1)
        cos, sin = t.cos(angles), t.sin(angles)
        for i in range(first, stop):
            if i == 4:
                x = t.concat([x[:begin], t.mean(x[begin:end], dim=0, keepdim=True), x[end:]], dim=0)
                cos, sin = (t.concat([e[: begin + 1], e[end:]], dim=0) for e in (cos, sin))
            p = TEXT + f"layers.{i}.layer."
            h = self.norm(x, p + "input_layernorm", rms=True, eps=c["rms_norm_eps"])
            heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
            attn = p + "self_attn."
            q, k, v = (
                self.heads(self.project(h, attn + key + "_proj"), 1, n)
                for key, n in (("q", heads), ("k", kv), ("v", kv))
            )
            q, k = (
                self.rotate(
                    self.norm(u, attn + key + "_norm", rms=True, eps=c["rms_norm_eps"]), cos, sin
                )
                for u, key in ((q, "q"), (k, "k"))
            )
            k, v = (t.repeat_interleave(u, heads // kv, dim=1) for u in (k, v))
            a = t.reshape(self.attend(q, k, v, causal=True), (x.shape[0], -1))
            x = x + self.fp(self.project(a, attn + "o_proj"))
            h = self.norm(x, p + "post_attention_layernorm", rms=True, eps=c["rms_norm_eps"])
            x = x + self.fp(self.decoder_mlp(h, p + "mlp."))
            if i < len(deep):
                x = self.splice(x, deep[i], starts, add=True)
        if stop == depth:
            return self.norm(x[-64:], TEXT + "norm", rms=True, eps=c["rms_norm_eps"])
        return x

    def bounds(self, field):
        root = self.ex.root / "processor" / "statistics.json"
        stats = json.loads(root.read_text())["general_embodiment"][field]
        return tuple(
            self.upload(
                torch.cat([torch.tensor(stats[k][q], dtype=torch.float32) for k in JOINTS]),
                self.tt.float32,
            )
            for q in ("q01", "q99")
        )

    def vision_blocks(self, x, row, col, start, stop):
        """Yield each block residual, then its optional merger, in upstream execution order."""
        rotation = self.vision_rope(row, col)
        cfg = self.vlm["vision_config"]
        motion = self.ex.config["motion"]["insert_layer"]
        stages = {1: "S1.block1", 8: "S1", motion: "S2"}
        if not 0 <= start < stop <= cfg["depth"]:
            raise ValueError(f"invalid vision block range [{start}, {stop})")
        for i in range(start, stop):
            x = self.vision_block(x, i, rotation)
            if i == motion:
                x = self.motion(x, row * 16 + col)
            yield stages.get(i), x
            if i in cfg["deepstack_visual_indexes"]:
                j = cfg["deepstack_visual_indexes"].index(i)
                d = self.merge(x, VISION + f"deepstack_merger_list.{j}", deep=True)
                yield f"S3.deep{j}", d

    def run(self, obs, record=None, vision_layers=None):
        """Run a stored observation, optionally stopping at the requested vision depth."""
        from .rldx_action import action_chunk

        rgb, state, instruction, noise = obs
        emit = record or (lambda name, value: None)
        x, row, col = self.image_input(rgb)
        depth = self.vlm["vision_config"]["depth"] if vision_layers is None else vision_layers
        deep = []
        for name, value in self.vision_blocks(x, row, col, 0, depth):
            if name and name.startswith("S3.deep"):
                deep.append(value)
            else:
                x = value
            if name:
                emit(name, value)
        if vision_layers is not None:
            return x
        images = self.merge(x, VISION + "merger", deep=False)
        emit("S3", images)
        cog = self.decoder(prompt_ids(self.processor, instruction), images, deep)
        emit("S4", cog)
        state = self.upload(state.reshape(1, -1), self.tt.float32)
        lo, hi = self.bounds("state")
        span = hi - lo
        valid = self.tt.gt(self.tt.abs(span), 1e-8 + 1e-5 * self.tt.abs(lo))
        state = self.tt.where(valid, 2 * (state - lo) / self.tt.where(valid, span, 1.0) - 1, 0.0)
        state = self.tt.pad(self.tt.clamp(state, min=-1, max=1), [(0, 0), (0, 35)], 0.0)
        norm_chunk = action_chunk(self, cog, state, noise)
        emit("S5", norm_chunk)
        chunk = self.inverse_action(norm_chunk)
        emit("S6", chunk)
        return chunk

    def inverse_action(self, norm_chunk):
        """Map the first 29 normalized action channels back to GR-1 joint units."""
        lo, hi = self.bounds("action")
        return (self.tt.clamp(norm_chunk[:, :29], min=-1, max=1) + 1.0) * 0.5 * (hi - lo) + lo
