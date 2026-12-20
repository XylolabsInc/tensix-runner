# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Exercise the Eagle vision loader with the original head width and a small patch grid."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from tensix_runner import ops
from tensix_runner.bfp import MANTISSA_BITS, bfp
from tensix_runner.models.gr00t_eagle import VARIANT_SPECS
from tensix_runner.models.gr00t_vision import Vision


class HostModel:
    """Torch equivalents of the device operations used by Vision."""

    tt = SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        typecast=lambda x, dtype: x.to(dtype),
        mean=torch.mean,
        subtract=torch.subtract,
        square=torch.square,
        rsqrt=torch.rsqrt,
        multiply=torch.multiply,
        max=torch.amax,
        exp=lambda x, **kwargs: torch.exp(x),
        sum=lambda x, dim, keepdim, compute_kernel_config: x.sum(dim=dim, keepdim=keepdim),
        reciprocal=torch.reciprocal,
        ROW_MAJOR_LAYOUT="row",
        TILE_LAYOUT="tile",
        GeluVariant=SimpleNamespace(Tanh="tanh", Accurate="none"),
        gelu=lambda x, variant: F.gelu(x, approximate=variant),
        reshape=torch.reshape,
        transpose=torch.transpose,
        to_layout=lambda x, layout: x.contiguous(),
        add=torch.add,
        pad=lambda x, padding, value: F.pad(x, padding[-1], value=value),
    )

    def __init__(self, variant):
        base = VARIANT_SPECS[variant]
        self.spec = replace(
            base,
            vis_hidden=288,
            vis_heads=4,
            vis_mlp=304,
            vis_layers=1,
            vis_patch_dim=12,
            vis_patches=16,
            vis_tokens=16 if base.mlp1_kind == "lin" else 4,
            lm_hidden=64,
        )
        self.export = {}
        self.formats = {}
        self.packed = []
        self.tower = base.backbone_prefix + "vision_model.vision_model."
        self.layer = self.tower + "encoder.layers.0."
        self.connector = base.backbone_prefix + "mlp1."
        gen = torch.Generator().manual_seed(7)

        def rand(*shape):
            return (torch.randn(*shape, generator=gen) * 0.05).bfloat16()

        def affine(name, out, *dims, fmt="bf16"):
            w = rand(out, *dims)
            if not dims:
                w += 1
            elif fmt != "bf16":
                w = bfp(w.T, MANTISSA_BITS[fmt]).T.bfloat16()
            self.export[name + ".bias"] = rand(out)
            self.export[name + ".weight"] = w
            if dims:
                self.formats[name + ".weight"] = fmt

        shape = (3, 2, 2) if base.vis_patch_is_conv else (12,)
        affine(self.tower + "embeddings.patch_embedding", 288, *shape)
        self.export[self.tower + "embeddings.position_embedding.weight"] = rand(16, 288)
        for name in ("layer_norm1", "layer_norm2"):
            affine(self.layer + name, 288)
        for name, fmt in (("q", "bfp4"), ("k", "bf16"), ("v", "bfp8"), ("out", "bfp4")):
            affine(self.layer + f"self_attn.{name}_proj", 288, 288, fmt=fmt)
        affine(self.layer + "mlp.fc1", 304, 288, fmt="bfp8")
        affine(self.layer + "mlp.fc2", 288, 304, fmt="bfp4")
        affine(self.tower + "post_layernorm", 288)
        if base.mlp1_kind == "lin":
            affine(self.connector + "0", 64, 288, fmt="bfp8")
        else:
            affine(self.connector + "0", 1152)
            affine(self.connector + "1", 64, 1152, fmt="bfp4")
            affine(self.connector + "3", 64, 64, fmt="bfp8")

    def _fmt(self, key):
        return self.formats[key]

    def _put_matrix(self, matrix, fmt):
        stored = matrix.float() if fmt == "bf16" else bfp(matrix, MANTISSA_BITS[fmt])
        self.packed.append((stored, fmt))
        return stored

    def _put(self, x, dtype=None):
        return x.float()

    def _matmul(self, x, w, bias=None, *, hi_lo, out_dtype=None):
        if bias is not None:
            assert hi_lo
            return x @ w + bias
        assert w.dtype == torch.bfloat16 and out_dtype == torch.float32
        if x.shape[-1] == 96:
            assert x.shape == (1, 4, 16, 96)
            assert torch.count_nonzero(x[..., 72:]) == torch.count_nonzero(w[..., 72:, :]) == 0
        else:
            assert torch.count_nonzero(w[..., 72:]) == 0
        return x @ w.float()


def reference(model, image):
    """Use a strided convolution and unpadded PyTorch attention on the original tensors."""
    tensors = model.export

    def params(name):
        return tensors[name + ".weight"].float(), tensors[name + ".bias"].float()

    patch, bias = params(model.tower + "embeddings.patch_embedding")
    if patch.ndim == 2:
        patch = patch.view(288, 2, 2, 3).permute(0, 3, 1, 2)
    x = F.conv2d(image, patch, bias, stride=2).flatten(2).transpose(1, 2)
    x = x + tensors[model.tower + "embeddings.position_embedding.weight"]
    h = F.layer_norm(x, (288,), *params(model.layer + "layer_norm1"), eps=1e-6)
    att = model.layer + "self_attn."
    qkv = [
        F.linear(h, *params(att + p + "_proj")).view(1, 16, 4, 72).transpose(1, 2) for p in "qkv"
    ]
    a = F.scaled_dot_product_attention(*qkv).transpose(1, 2).reshape(1, 16, 288)
    x = x + F.linear(a, *params(att + "out_proj"))
    h = F.layer_norm(x, (288,), *params(model.layer + "layer_norm2"), eps=1e-6)
    h = F.gelu(F.linear(h, *params(model.layer + "mlp.fc1")), approximate="tanh")
    x = x + F.linear(h, *params(model.layer + "mlp.fc2"))
    x = F.layer_norm(x, (288,), *params(model.tower + "post_layernorm"), eps=1e-6)
    if model.spec.variant == "n1.5-3b":
        return F.linear(x, *params(model.connector + "0"))
    x = x.view(1, 4, 4, 288)
    if model.spec.variant == "n1.6-3b":
        x = F.pixel_unshuffle(x.permute(0, 3, 1, 2), 2).flatten(2).transpose(1, 2)
    else:
        neighbors = [x[:, i::2, j::2] for i in range(2) for j in range(2)]
        x = torch.cat(neighbors, -1).reshape(1, 4, 1152)
    x = F.layer_norm(x, (1152,), *params(model.connector + "0"))
    x = F.gelu(F.linear(x, *params(model.connector + "1")))
    return F.linear(x, *params(model.connector + "3"))


@pytest.mark.parametrize("variant", ["n1.6-3b", "n1.5-3b", "n1-2b"])
def test_native_grids_and_image_tokens(variant, monkeypatch):
    monkeypatch.setattr(ops, "compute_config", lambda fidelity: fidelity)
    model = HostModel(variant)
    vision = Vision(model)
    for (stored, fmt), (key, expected) in zip(model.packed, model.formats.items(), strict=True):
        assert fmt == expected
        assert torch.equal(stored, model.export[key].flatten(1).T.float())
    image = torch.randn((1, 3, 8, 8), generator=torch.Generator().manual_seed(13))
    rows = F.unfold(image, 2, stride=2).transpose(1, 2)
    if variant == "n1.6-3b":
        rows = rows.reshape(1, 16, 3, 4).transpose(2, 3).reshape(1, 16, 12)
    torch.testing.assert_close(vision(rows), reference(model, image), atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="pixel_values"):
        vision(rows[:, :-1])


def test_refuse_wrong_patch_projection_and_token_count():
    model = HostModel("n1-2b")
    key = model.tower + "embeddings.patch_embedding.weight"
    model.export[key] = model.export[key].flatten(1)
    with pytest.raises(ValueError, match="patch_embedding.weight"):
        Vision(model)
    model.spec = replace(model.spec, vis_tokens=16)
    with pytest.raises(ValueError, match="2x2"):
        Vision(model)
