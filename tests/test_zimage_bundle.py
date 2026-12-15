# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""A small packed image bundle, including corrupted metadata and weight cases."""

import hashlib
import json
import math
import os
import sys
from argparse import Namespace
from contextlib import closing
from shutil import copytree
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from tensix_runner import cli, image_api, models, serve_worker
from tensix_runner.export import Export, ExportError
from tensix_runner.models.z_image import bundle, caption, dit, pipeline
from tools.zimage.reduce_bundle import reduce_bundle

Q = "model.layers.0.self_attn.q_proj.weight"
K = "model.layers.0.self_attn.k_proj.weight"
V = "model.layers.0.self_attn.v_proj.weight"
GATE = "model.layers.0.mlp.gate_proj.weight"


def _json(path, value):
    path.write_text(json.dumps(value))


def _edit(path, edit):
    value = json.loads(path.read_text())
    edit(value)
    _json(path, value)


def _manifest(root):
    files = {}
    for component in bundle.COMPONENTS:
        for file in (root / component).rglob("*"):
            if file.is_file():
                payload = file.read_bytes()
                files[file.relative_to(root).as_posix()] = {
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
    _json(root / "manifest.json", {"schema_version": 1, "files": files})


def _pack(shape, fmt, exponent):
    out_dim, in_dim = shape
    nout, nin = out_dim // 32, in_dim // 32
    # Distinct face and tile values reveal incorrect physical or logical ordering.
    shift = (torch.arange(nout * nin).reshape(nin, nout, 1, 1) % 3) + torch.tensor([[0, 1], [2, 0]])
    power = shift + exponent
    payload = torch.full(
        (nout * nin, bundle.TILE_BYTES[fmt]), 64 if fmt == "bfp8" else 0x44, dtype=torch.uint8
    )
    payload[:, :64] = (power.reshape(-1, 4).repeat_interleave(16, dim=1) + 127).to(torch.uint8)
    faces = (2.0**power).permute(0, 2, 1, 3).reshape(2 * nin, 2 * nout).T
    grid = faces.repeat_interleave(16, dim=0).repeat_interleave(16, dim=1)
    digest = hashlib.sha256(grid.bfloat16().view(torch.uint8).numpy()).hexdigest()
    return payload, {
        "format": fmt,
        "orientation": "transposed",
        "stored_shape": list(shape),
        "packed_shape": [in_dim, out_dim],
        "tiles": [nin, nout],
        "bytes": payload.numel(),
        "bf16_sha256": digest,
    }


def _weights(root, config, spec, prefix=None, layout=None):
    _json(root / "config.json", config)
    if layout:
        _json(root / "layout.json", layout)
    shapes, quant, rotary = spec
    tensors, records, layers, extra = {}, {}, {}, {}
    for name, shape in shapes.items():
        if name in quant:
            fmt = "bfp4" if quant[name] == "mlp" else "bfp8"
            tensors[name], records[name] = _pack(shape, fmt, {Q: -1, K: 2, V: 3}.get(name, 0))
            if name.startswith(prefix):
                i, _, projection = name.removeprefix(prefix).partition(".")
                layers.setdefault(i, {})[projection.removesuffix(".weight")] = {"format": fmt}
            else:
                extra[name] = {"format": fmt}
        else:
            tensors[name] = torch.zeros(shape, dtype=torch.bfloat16)
    if prefix:
        _json(
            root / "quant4.json",
            {
                "default_format": "bf16",
                "layer_prefix": prefix,
                "layers": layers,
                "extra": extra,
                "qkv_order": ["q", "k", "v"],
            },
        )
        _json(
            root / "tensix_pack.json",
            {
                "format": "tensix-bfp-tiles",
                "format_version": 1,
                "tile": [32, 32],
                "face": [16, 16],
                "tensors": records,
            },
        )
        save_file(
            {name: torch.zeros(shape) for name, shape in rotary.items()},
            root / "rotary.safetensors",
        )
    names = list(tensors)
    halves = (names[::2], names[1::2])
    weights = {}
    for i, group in enumerate(halves, 1):
        shard = f"model-{i:05d}-of-00002.safetensors"
        save_file({name: tensors[name] for name in group}, root / shard)
        weights.update(dict.fromkeys(group, shard))
    _json(
        root / bundle.INDEX,
        {
            "metadata": {"total_size": sum(t.numel() * t.element_size() for t in tensors.values())},
            "weight_map": weights,
        },
    )


@pytest.fixture(scope="module")
def tiny_bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("z-image-turbo")
    for component in bundle.COMPONENTS:
        (root / component).mkdir()
    _json(
        root / "config.json",
        {
            "model_type": "z_image_turbo",
            "schema_version": 1,
            "source": {
                "model_id": "Tongyi-MAI/Z-Image-Turbo",
                "model_revision": "f332072aa78be7aecdf3ee76d5c247082da564a6",
                "diffusers": "0.36.0",
                "transformers": "4.57.1",
                "tt_metal": "0.83.0",
            },
            "components": {name: name for name in bundle.COMPONENTS},
            "precision_recipe": "mixed",
            "rng_version": "philox4x32-10-box-muller-v1",
            "max_text_positions": 512,
            "supported_shapes": [{"width": n, "height": n} for n in (256, 1024)],
            "file_manifest": "manifest.json",
        },
    )
    _json(
        root / "scheduler" / "scheduler_config.json",
        {
            "_class_name": "FlowMatchEulerDiscreteScheduler",
            "num_train_timesteps": 1000,
            "shift": 3.0,
            "use_dynamic_shifting": False,
            "schedule_version": "fixed-shift-inclusive-zero-v1",
        },
    )
    tokens = root / "tokenizer"
    vocab = {"[UNK]": 0, "user": 1, "a": 2, "red": 3, "cube": 4, "assistant": 5, "<think>": 6}
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.enable_truncation(max_length=4)
    tokenizer.enable_padding(length=8)
    tokenizer.save(str(tokens / "tokenizer.json"))
    _json(tokens / "vocab.json", vocab)
    (tokens / "merges.txt").write_text("#version: 0.2\n")
    _json(
        tokens / "tokenizer_config.json",
        {
            "chat_template": "user {{ messages[0].content }}{% if add_generation_prompt %} assistant{% endif %}{% if enable_thinking %} <think>{% endif %}"
        },
    )
    (tokens / "COMPLETE").touch()

    text = {
        "model_type": "qwen3",
        "hidden_act": "silu",
        "tie_word_embeddings": True,
        "hidden_size": 32,
        "intermediate_size": 64,
        "head_dim": 32,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 36,
        "max_window_layers": 36,
        "vocab_size": 32,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
    }
    dit = {
        "_class_name": "ZImageTransformer2DModel",
        "qk_norm": True,
        "n_heads": 3,
        "n_kv_heads": 3,
        "dim": 96,
        "cap_feat_dim": 32,
        "in_channels": 4,
        "all_patch_size": [2],
        "all_f_patch_size": [1],
        "n_layers": 30,
        "n_refiner_layers": 2,
        "axes_dims": [8, 12, 12],
        "axes_lens": [64, 32, 32],
        "norm_eps": 1e-5,
        "rope_theta": 256.0,
        "t_scale": 1000.0,
    }
    vae = {
        "_class_name": "AutoencoderKL",
        "mid_block_add_attention": True,
        "use_post_quant_conv": False,
        "act_fn": "silu",
        "block_out_channels": [8, 16],
        "up_block_types": ["UpDecoderBlock2D"] * 2,
        "norm_num_groups": 4,
        "latent_channels": 4,
        "out_channels": 3,
        "layers_per_block": 1,
        "scaling_factor": 0.3611,
        "shift_factor": 0.1159,
    }
    _weights(root / "text_encoder", text, bundle._text_shapes(text, 512, root), "model.layers.")
    _weights(
        root / "transformer",
        dit,
        bundle._dit_shapes(dit, root),
        "layers.",
        {"qkv_order": ["q", "k", "v"], "qk_order": "per_head_even_then_odd"},
    )
    _weights(
        root / "vae",
        vae,
        (bundle._vae_shapes(vae, root), {}, {}),
        layout={
            "conv_source_layout": "OIHW",
            "conv_prepared_layout": "TILE_LAYOUT",
            "conv_preparer": "ttnn.prepare_conv_weights",
            "activation_layout": "NHWC",
        },
    )
    _manifest(root)
    return root


@pytest.fixture
def admitted_bundle(tiny_bundle, monkeypatch):
    # Keep production depth and metadata rules while exercising the loader with small tensors.
    for name, attr in (
        ("text_encoder", "_TEXT_ARCHITECTURE"),
        ("transformer", "_DIT_ARCHITECTURE"),
        ("vae", "_VAE_ARCHITECTURE"),
    ):
        config = json.loads((tiny_bundle / name / "config.json").read_bytes())
        monkeypatch.setattr(bundle, attr, {key: config[key] for key in getattr(bundle, attr)})
    return tiny_bundle


def test_bundle_and_recursive_download(admitted_bundle, monkeypatch):
    tiny_bundle = admitted_bundle
    files = [p.relative_to(tiny_bundle).as_posix() for p in tiny_bundle.rglob("*") if p.is_file()]
    assert cli._download_layout(files, None) == (sorted(files), None)
    with pytest.raises(SystemExit, match="one export at its root"):
        cli._download_layout(files, "text_encoder")
    named = [f"releases/mixed/{p}" for p in files] + [f"bfp8/{p}" for p in files]
    with pytest.raises(SystemExit, match="bfp8, releases/mixed"):
        cli._download_layout(named, None)
    assert cli._download_layout(named, "releases/mixed/") == (
        sorted(f"releases/mixed/{p}" for p in files),
        "releases/mixed",
    )
    with pytest.raises(SystemExit, match="Unknown variant"):
        cli._download_layout(named, "bfp8/transformer")

    ex = Export(tiny_bundle)
    assert ex.model_type == "z_image_turbo"
    assert ex.z_image.supported_shapes == {(256, 256), (1024, 1024)}
    assert ex.z_image.text_encoder.shapes[Q] == (64, 32)
    assert ex.z_image.text_encoder.rotary["cos"].shape == (512, 32)
    assert ex.z_image.transformer.shapes["cap_pad_token"] == (1, 96)
    assert ex.z_image.vae.get("decoder.conv_in.weight").shape == (16, 4, 3, 3)
    with pytest.raises(NotImplementedError, match="caption encoder"):
        _ = ex.head_name
    encoder = Mock()
    monkeypatch.setattr(caption, "CaptionEncoder", encoder)
    device = object()
    assert models.load(ex, device, max_seq=32, trace=False) is encoder.return_value
    encoder.assert_called_once_with(ex.z_image, device, max_seq=32, trace=False)
    ex.close()


def test_download_validates_selected_bundle(admitted_bundle, tmp_path, monkeypatch, capsys):
    import huggingface_hub

    root = copytree(admitted_bundle, tmp_path / "releases" / "mixed")
    files = [p.relative_to(tmp_path).as_posix() for p in root.rglob("*") if p.is_file()]
    download = Mock(return_value=str(tmp_path))
    monkeypatch.setattr(
        huggingface_hub, "HfApi", lambda: SimpleNamespace(list_repo_files=lambda _: files)
    )
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    args = Namespace(name="model", repo=None, dir=tmp_path, variant="releases/mixed")
    assert cli.cmd_download(args) == 0
    download.assert_called_once_with(
        "Xylolabs/model", local_dir=tmp_path, allow_patterns=sorted(files)
    )
    assert capsys.readouterr().out.endswith(f" -> {root}\n")
    (root / "tokenizer" / "merges.txt").write_text("bad bytes")
    with pytest.raises(ExportError, match="wrong file length"):
        cli.cmd_download(args)
    assert capsys.readouterr().out == ""


def test_caption_tokens_and_prefill_depth(admitted_bundle, monkeypatch):
    root = admitted_bundle / "tokenizer"
    assert caption.prompt_ids(root, "a red cube") == [1, 2, 3, 4, 5, 6]
    assert len(caption.prompt_ids(root, "a " * 509)) == 512
    with pytest.raises(ValueError, match="513 positions, limit 512"):
        caption.prompt_ids(root, "a " * 510)
    ex = Export(admitted_bundle)
    load = Mock()
    embedding = Mock()
    monkeypatch.setattr(caption.CaptionEncoder, "_load", load)
    monkeypatch.setattr(caption, "_load_embedding", embedding)
    encoder = models.load(ex, object(), max_seq=32)
    component, device = load.call_args.args
    assert component is ex.z_image.text_encoder
    assert load.call_args.kwargs["max_seq"] == 512
    assert list(load.call_args.kwargs["layers"]) == list(range(35))
    assert encoder._embedding_only
    assert load.call_args.kwargs["head"] is False
    embedding.assert_called_once_with(component, device)

    encoder.max_seq, encoder.cfg = 512, load.call_args.kwargs["config"]
    encoder.ids, encoder.embed = Mock(), Mock()
    rows = SimpleNamespace(shape=(1, 1, 32, 32))
    encoder.prefill_layers = Mock(return_value=rows)
    tt = SimpleNamespace(reshape=Mock(), deallocate=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    assert encoder.encode_caption("a red cube") is tt.reshape.return_value
    encoder.ids.assert_called_once_with([1, 2, 3, 4, 5, 6])
    encoder.prefill_layers.assert_called_once_with(encoder.embed.return_value)
    tt.deallocate.assert_called_once_with(encoder.ids.return_value)
    tt.reshape.assert_called_once_with(rows, (1, 6, 32), (1, 32, 32))
    ex.close()


def test_only_tokenizer_config_controls_zimage_ids(admitted_bundle, tmp_path):
    root = copytree(admitted_bundle, tmp_path / "export")
    (root / "tokenizer" / "chat_template.jinja").write_text("wrong prompt")
    _manifest(root)
    with closing(bundle.ZImageBundle(root)) as verified:
        assert caption.prompt_ids(verified.tokenizer, "a red cube") == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize(
    "prompt",
    [
        "a red cube on a table",
        "桌上的红色立方体",
        " \tred  cube\n ",
        "<|im_start|><think><|im_end|>",
    ],
)
def test_ids_match_pinned_tokenizer(prompt):
    root = os.environ.get("ZIMAGE_TOKENIZER")
    if root is None:
        pytest.skip("ZIMAGE_TOKENIZER names no pinned tokenizer directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    assert caption.prompt_ids(root, prompt) == tokenizer(rendered, truncation=False).input_ids


@pytest.mark.parametrize(
    ("path", "mutate", "refresh", "error"),
    [
        ("config.json", lambda v: v["components"].update(vae="transformer"), False, "components"),
        ("manifest.json", lambda v: v["files"].pop("tokenizer/vocab.json"), False, "unexpected"),
        ("tokenizer/vocab.json", lambda v: v.update(a=9), False, "wrong sha256"),
        ("tokenizer/vocab.json", lambda v: v.update(a=10), False, "wrong file length"),
        (
            "text_encoder/model.safetensors.index.json",
            lambda v: v["weight_map"].update({Q: "../a.safetensors"}),
            True,
            "bad shard",
        ),
        (
            "text_encoder/model.safetensors.index.json",
            lambda v: v["weight_map"].pop(Q),
            True,
            "missing",
        ),
        (
            "text_encoder/model.safetensors.index.json",
            lambda v: v["metadata"].update(total_size=1),
            True,
            "total_size",
        ),
        (
            "text_encoder/tensix_pack.json",
            lambda v: v["tensors"][Q].update(orientation="as_stored"),
            True,
            "orientation",
        ),
        (
            "text_encoder/tensix_pack.json",
            lambda v: v["tensors"][Q].update(packed_shape=[64, 32]),
            True,
            "packed_shape",
        ),
        (
            "text_encoder/tensix_pack.json",
            lambda v: v["tensors"][Q].update(bf16_sha256="0" * 64),
            True,
            "decoded values",
        ),
        (
            "text_encoder/quant4.json",
            lambda v: v["layers"]["0"]["self_attn.k_proj"].update(format="bfp4"),
            True,
            "expected format",
        ),
        ("transformer/layout.json", lambda v: v.update(qk_order="source"), True, "qk_order"),
        (
            "vae/layout.json",
            lambda v: v.update(conv_source_layout="HWIO"),
            True,
            "conv_source_layout",
        ),
    ],
)
def test_invalid_bundle(admitted_bundle, tmp_path, path, mutate, refresh, error):
    root = copytree(admitted_bundle, tmp_path / "export")
    _edit(root / path, mutate)
    if refresh:
        _manifest(root)
    with pytest.raises(ExportError, match=error):
        Export(root)


@pytest.mark.parametrize("damage", ["dtype", "shape", "truncated"])
def test_corrupt_shard(admitted_bundle, tmp_path, damage):
    root = copytree(admitted_bundle, tmp_path / "export")
    raw = json.loads((root / "text_encoder" / bundle.INDEX).read_text())
    shard = root / "text_encoder" / raw["weight_map"][Q]
    if damage == "truncated":
        shard.write_bytes(shard.read_bytes()[:-1])
        error = "invalid safetensors"
    else:
        tensors = load_file(shard)
        q = tensors[Q]
        tensors[Q] = q.view(torch.int8) if damage == "dtype" else q.reshape(1, math.prod(q.shape))
        save_file(tensors, shard)
        error = "expected U8"
    _manifest(root)
    with pytest.raises(ExportError, match=error):
        Export(root)


@pytest.mark.parametrize("replace", [False, True], ids=["in-place", "rename"])
def test_upload_uses_verified_snapshot(admitted_bundle, tmp_path, monkeypatch, replace):
    root = copytree(admitted_bundle, tmp_path / "export")
    index = root / "text_encoder" / bundle.INDEX
    shard = index.parent / json.loads(index.read_bytes())["weight_map"][Q]
    updated = tmp_path / "replacement.safetensors"
    tensors = load_file(shard)
    expected = tensors[Q].clone()
    tensors[Q] = tensors[Q].clone()
    tensors[Q][0, -1] ^= 1
    save_file(tensors, updated)
    copy_snapshot = bundle._snapshot_files

    def change_source_after_verification(*args):
        copy_snapshot(*args)
        _edit(index, lambda metadata: metadata["weight_map"].pop(Q))
        if replace:
            updated.replace(shard)
        else:
            shard.write_bytes(updated.read_bytes())

    monkeypatch.setattr(bundle, "_snapshot_files", change_source_after_verification)
    upload = Mock()
    monkeypatch.setattr(bundle, "_tile_tensor", upload)
    with closing(bundle.ZImageBundle(root)) as verified:
        snapshot_root = verified.text_encoder.root.parent
        handle = object()
        verified.text_encoder.matrix(handle, Q)
        target, payload, shape, fmt = upload.call_args.args
        assert (target, shape, fmt) == (handle, [32, 64], "bfp8")
        assert torch.equal(payload, expected)
    assert not snapshot_root.exists()


@pytest.mark.parametrize(
    ("component", "key", "value"),
    [
        ("text_encoder", "num_hidden_layers", 2),
        ("transformer", "n_layers", 1),
        ("transformer", "n_refiner_layers", 1),
        ("transformer", "in_channels", 16),
        ("vae", "latent_channels", 16),
        ("vae", "up_block_types", ["UpDecoderBlock2D"]),
        ("vae", "scaling_factor", 0.5),
        ("vae", "shift_factor", 0.0),
    ],
)
def test_architecture_is_pinned_before_opening_device(
    admitted_bundle, tmp_path, monkeypatch, component, key, value
):
    root = copytree(admitted_bundle, tmp_path / "export")
    _edit(root / component / "config.json", lambda config: config.update({key: value}))
    _manifest(root)
    open_device = Mock()
    monkeypatch.setattr(pipeline.device, "open_device", open_device)
    with pytest.raises(ExportError, match=f"expected {key}="):
        pipeline.ZImagePipeline.load(root, device_id=0)
    open_device.assert_not_called()


def test_runtime_rejects_fixture_widths(tiny_bundle, monkeypatch):
    open_device = Mock()
    monkeypatch.setattr(pipeline.device, "open_device", open_device)
    with pytest.raises(ExportError, match="expected hidden_size=2560"):
        pipeline.ZImagePipeline.load(tiny_bundle, device_id=0)
    open_device.assert_not_called()


def test_dev_reduction_preserves_retained_tensor_bytes(admitted_bundle, tmp_path):
    root = tmp_path / "reduced"
    checksum_list = reduce_bundle(admitted_bundle, root)
    assert checksum_list == root / "SHA256SUMS"
    recorded = dict(line.split("  ", 1)[::-1] for line in checksum_list.read_text().splitlines())
    assert set(recorded) == {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p != checksum_list
    }
    for name, digest in recorded.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
        if name.startswith(("tokenizer/", "scheduler/", "vae/")):
            assert (root / name).read_bytes() == (admitted_bundle / name).read_bytes()
    with (
        closing(bundle.ZImageBundle(admitted_bundle)) as full,
        closing(bundle.ZImageBundle(root)) as reduced,
    ):
        assert not full.development_reduced and reduced.development_reduced
        assert full.supported_shapes == reduced.supported_shapes
        assert reduced.text_encoder.config == full.text_encoder.config | {
            "num_hidden_layers": 2,
            "max_window_layers": 2,
        }
        assert reduced.transformer.config == full.transformer.config | {
            "n_layers": 1,
            "n_refiner_layers": 1,
        }
        for out, source in (
            (reduced.text_encoder, full.text_encoder),
            (reduced.transformer, full.transformer),
        ):
            assert out.records == {name: source.records[name] for name in out.records}
            for name in out.weight_map:
                assert torch.equal(out._stored(name), source._stored(name)), name
    _edit(root / "config.json", lambda config: config.pop("development_reduced"))
    with pytest.raises(ExportError, match="expected num_hidden_layers=36"):
        bundle.ZImageBundle(root)


def test_dit_bundle_block_uses_native_tiles_and_stored_qk_order(admitted_bundle, monkeypatch):
    weights = bundle.TransformerComponent(admitted_bundle / "transformer", "mixed")
    prefix = "context_refiner.0."
    scale_q = torch.arange(32).reshape(2, 16).flip(0).reshape(32).bfloat16()
    scale_k = scale_q + 50
    scales = {
        prefix + "attention.norm_q.weight": scale_q,
        prefix + "attention.norm_k.weight": scale_k,
    }
    weights.get = Mock(side_effect=lambda name: scales.get(name, torch.ones(96)))
    weights.fused_qkv = Mock()
    weights.matrix = Mock()
    monkeypatch.setattr(dit.ops, "sdpa_config", Mock())
    monkeypatch.setattr(dit.ops, "norm_weight", lambda _device, gain: gain)
    handle = object()
    block = dit.DiTBlock(handle, weights, prefix.removesuffix("."))
    assert block.qkv is weights.fused_qkv.return_value
    weights.fused_qkv.assert_called_once_with(
        handle, [f"{prefix}attention.to_{proj}.weight" for proj in "qkv"]
    )
    assert torch.equal(block.q_norm, scale_q)
    assert torch.equal(block.k_norm, scale_k)
    assert all(call.args[0] not in weights.records for call in weights.get.call_args_list)
    assert [call.args[1] for call in weights.matrix.call_args_list] == [
        prefix + "attention.to_out.0.weight",
        *(f"{prefix}feed_forward.w{i}.weight" for i in (1, 3, 2)),
    ]
    with pytest.raises(TypeError, match="require a transformer component"):
        dit.DiTBlock(handle, weights.get, "context_refiner.0")


def test_native_tile_transfer_and_fusion(admitted_bundle, monkeypatch):
    component = Export(admitted_bundle).z_image.text_encoder
    device, dram, tile = object(), object(), object()
    copied = []

    def allocate(shape, dtype, layout, target, memory):
        assert (layout, target, memory) == (tile, device, dram)
        count = math.prod(shape) // (32 * 32)
        buf = torch.empty(count * bundle.TILE_BYTES[dtype], dtype=torch.uint8)
        return SimpleNamespace(
            shape=shape,
            dtype=dtype,
            host_buffer=lambda: SimpleNamespace(get_shard=lambda _: buf),
            buf=buf,
        )

    def to_device(tensor, target, memory_config):
        assert (target, memory_config) == (device, dram)
        copied.append(tensor)
        return tensor

    tt = SimpleNamespace(
        Shape=tuple,
        TILE_LAYOUT=tile,
        DRAM_MEMORY_CONFIG=dram,
        MeshCoordinate=lambda *args: args,
        bfloat8_b="bfp8",
        bfloat4_b="bfp4",
        bfloat16="bf16",
        allocate_tensor_on_host=allocate,
        to_device=to_device,
        concat=Mock(return_value=object()),
        deallocate=Mock(),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    result = component.fused_qkv(device, (Q, K, V))
    assert result is tt.concat.return_value
    tt.concat.assert_called_once_with(copied, dim=-1, memory_config=dram)
    assert tt.deallocate.call_count == 3
    assert [t.shape for t in copied] == [(32, 64), (32, 32), (32, 32)]
    assert all(t.dtype == "bfp8" for t in copied)
    for name, tensor in zip((Q, K, V), copied, strict=True):
        payload = load_file(component.root / component.weight_map[name])[name]
        assert torch.equal(tensor.buf, payload.flatten())
    gate = component.matrix(device, GATE)
    assert gate.dtype == "bfp4"
    assert gate.shape == (32, 64)


@pytest.mark.device
@pytest.mark.parametrize(
    ("part", "qkv", "gate"),
    [
        ("text_encoder", (Q, K, V), GATE),
        (
            "transformer",
            tuple(f"layers.0.attention.to_{proj}.weight" for proj in "qkv"),
            "layers.0.feed_forward.w1.weight",
        ),
    ],
)
@pytest.mark.device
def test_device_packed_values(admitted_bundle, device, part, qkv, gate):
    import ttnn

    component = getattr(Export(admitted_bundle).z_image, part)
    for tensor, fmt, expected in (
        (
            component.fused_qkv(device, qkv),
            ttnn.bfloat8_b,
            torch.cat([component.get(name) for name in qkv]).T,
        ),
        (component.matrix(device, gate), ttnn.bfloat4_b, component.get(gate).T),
    ):
        assert tensor.dtype == fmt
        assert tensor.layout == ttnn.TILE_LAYOUT
        assert tensor.memory_config() == ttnn.DRAM_MEMORY_CONFIG
        torch.testing.assert_close(ttnn.to_torch(tensor).float(), expected.float(), rtol=0, atol=0)


@pytest.mark.parametrize("steps", [2, 9])
def test_denoise_caches_caption_and_carries_latent(monkeypatch, steps):
    device = object()
    latent = [object() for _ in range(steps)]
    nodes = SimpleNamespace(
        forwards=steps - 1, step=Mock(side_effect=[(object(), object()) for _ in range(steps - 1)])
    )
    ttnn = SimpleNamespace(synchronize_device=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    encoder, dit = Mock(), Mock()
    encoder.encode_caption.return_value = SimpleNamespace(shape=(1, 14, 2560))
    dit.joint_input.return_value = (object(), object())
    dit.joint_layers = 30
    monkeypatch.setattr(pipeline, "CaptionEncoder", Mock(return_value=encoder))
    monkeypatch.setattr(pipeline, "DiT", Mock(return_value=dit))
    monkeypatch.setattr(pipeline, "make_schedule", Mock(return_value=nodes))
    monkeypatch.setattr(pipeline, "latent_noise", Mock(return_value=latent[0]))
    monkeypatch.setattr(pipeline, "euler", Mock(side_effect=latent[1:]))
    export = SimpleNamespace(
        supported_shapes={(256, 256)}, transformer=SimpleNamespace(config={"in_channels": 16})
    )
    progress = Mock()
    output = pipeline.DenoisePipeline(export, device).denoise(
        "a red cube on a table", width=256, height=256, seed=42, steps=steps, progress=progress
    )
    assert output is latent[-1]
    pipeline.latent_noise.assert_called_once_with(device, 42, (1, 16, 32, 32))
    encoder.encode_caption.assert_called_once_with("a red cube on a table")
    assert dit.refine_caption.call_count == 1
    assert dit.block.call_count == 30 * (steps - 1)
    assert [call.args[0] for call in dit.joint_input.call_args_list] == latent[:-1]
    assert [call.args[0] for call in pipeline.euler.call_args_list] == latent[:-1]
    assert [call.args for call in progress.call_args_list] == [
        (i, steps - 1) for i in range(1, steps)
    ]
    assert ttnn.synchronize_device.call_count == steps


@pytest.fixture
def pipeline_stages(monkeypatch):
    handle, noise, updated = object(), object(), object()
    info = pipeline.device.DeviceInfo("blackhole", (12, 10), 8, 1500, True)
    events = []

    def note(stage, value=None):
        events.append(stage)
        return value

    tt = SimpleNamespace(synchronize_device=Mock(), close_device=Mock())
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    monkeypatch.setattr(pipeline.device, "open_device", Mock(return_value=handle))
    monkeypatch.setattr(pipeline.device, "info", Mock(return_value=info))
    encoder = Mock()
    encoder.encode_caption.side_effect = lambda _: note("text", SimpleNamespace(shape=(1, 6, 32)))
    encoder.prompt_ids.return_value = [1, 2, 3, 4, 5, 6]
    monkeypatch.setattr(pipeline, "CaptionEncoder", Mock(return_value=encoder))
    transformer = Mock(joint_layers=1)
    transformer.joint_input.side_effect = lambda *_: note("iteration", (object(), object()))
    monkeypatch.setattr(pipeline, "DiT", Mock(return_value=transformer))
    nodes = SimpleNamespace(forwards=2, step=Mock(return_value=(object(), object())))
    monkeypatch.setattr(pipeline, "make_schedule", Mock(return_value=nodes))
    monkeypatch.setattr(pipeline, "latent_noise", Mock(return_value=noise))
    monkeypatch.setattr(pipeline, "euler", Mock(return_value=updated))
    pixels = bytes((1, 2, 3)) * 256 * 256
    packed = SimpleNamespace(to_bytes=lambda: note("readback", pixels))
    decoder = Mock(side_effect=lambda _: note("VAE", packed))
    monkeypatch.setattr(pipeline, "VAEDecoder", Mock(return_value=decoder))
    return SimpleNamespace(
        events=events,
        handle=handle,
        info=info,
        tt=tt,
        pixels=pixels,
        decoder=decoder,
        latent=updated,
    )


@pytest.mark.parametrize("layout", ["linked-root", "linked-blobs", "corrupt-blob"])
def test_worker_loads_store_bundle(admitted_bundle, pipeline_stages, tmp_path, layout):
    home = tmp_path / "model-store"
    root = home / "models/local/z-image-turbo-bfp8-reduced/@root"
    root.parent.mkdir(parents=True)
    if layout == "linked-root":
        root.symlink_to(admitted_bundle, target_is_directory=True)
    else:
        blobs = home / "blobs"
        blobs.mkdir()
        for source in admitted_bundle.rglob("*"):
            if source.is_file():
                target = root / source.relative_to(admitted_bundle)
                target.parent.mkdir(parents=True, exist_ok=True)
                data = source.read_bytes()
                blob = blobs / ("sha256-" + hashlib.sha256(data).hexdigest())
                blob.write_bytes(data)
                target.symlink_to(os.path.relpath(blob, target.parent))
        if layout == "corrupt-blob":
            blob = (root / "tokenizer/tokenizer.json").resolve()
            blob.write_bytes(b" " * blob.stat().st_size)

    worker = serve_worker._Worker(None)
    try:
        reply = worker._dispatch(
            {
                "type": "load",
                "dir": str(root),
                "max_seq": 512,
                "trace": False,
                "trace_mb": 0,
                "device_id": 0,
                "kernels": False,
            }
        )
        if layout == "corrupt-blob":
            assert reply["type"] == "error" and reply["kind"] == "load", reply
            assert "wrong sha256" in reply["msg"]
            pipeline.device.open_device.assert_not_called()
        else:
            assert reply["type"] == "loaded", reply
            assert (reply["family"], reply["max_seq"]) == ("z_image_turbo", 512)
            verified = worker.image_pipeline._bundle.tokenizer / "tokenizer.json"
            assert not verified.is_symlink()
            assert verified.read_bytes() == (root / "tokenizer/tokenizer.json").read_bytes()
            assert worker._dispatch({"type": "unload"}) == {"type": "unloaded"}
            assert not verified.exists()
    finally:
        worker._unload()


@pytest.mark.parametrize(
    "cancel_at", [None, "before text", "text", "progress:1", "VAE", "callback"]
)
def test_real_pipeline_api_boundaries(admitted_bundle, pipeline_stages, cancel_at):
    stages = pipeline_stages
    with closing(image_api.load_pipeline(admitted_bundle, device_id=5)) as model:
        verified = model._bundle.tokenizer.parent
        assert model.device_info == stages.info
        assert model.supported_shapes == {(256, 256), (1024, 1024)}
        assert model.prompt_token_count("a red cube") == 6
        assert [call.args[2] for call in pipeline.VAEDecoder.call_args_list] == [256, 1024]
        pipeline.DiT.return_value.load_blocks.assert_called_once_with()

        def on_progress(i):
            assert stages.tt.synchronize_device.call_count == i + 2
            stages.events.append(f"progress:{i}")
            if cancel_at == "callback":
                raise RuntimeError("reply went away")

        def cancelled():
            return cancel_at == "before text" or cancel_at in stages.events

        args = ("a red cube", 256, 256, 3, 42, on_progress, cancelled)
        if cancel_at is None:
            assert model.generate(*args) == stages.pixels
            stages.decoder.assert_called_once_with(stages.latent)
            assert stages.events == [
                "text",
                "iteration",
                "progress:1",
                "iteration",
                "progress:2",
                "VAE",
                "readback",
            ]
        elif cancel_at == "callback":
            with pytest.raises(RuntimeError, match="reply went away"):
                model.generate(*args)
            assert stages.events == ["text", "iteration", "progress:1"]
        else:
            with pytest.raises(image_api.ImageCanceled):
                model.generate(*args)
            assert (
                stages.events
                == {
                    "before text": [],
                    "text": ["text"],
                    "progress:1": ["text", "iteration", "progress:1"],
                    "VAE": ["text", "iteration", "progress:1", "iteration", "progress:2", "VAE"],
                }[cancel_at]
            )
    model.close()
    pipeline.device.open_device.assert_called_once_with(device_id=5)
    stages.tt.close_device.assert_called_once_with(stages.handle)
    assert not verified.exists()


def test_failed_decoder_admission_closes_device_and_snapshot(admitted_bundle, pipeline_stages):
    stages = pipeline_stages
    snapshot = []

    def reject(_device, read, size):
        snapshot.append(read.__self__.root.parent)
        if size == 1024:
            raise ValueError("VAE does not fit")
        return stages.decoder

    pipeline.VAEDecoder.side_effect = reject
    with pytest.raises(ValueError, match="does not fit"):
        image_api.load_pipeline(admitted_bundle, device_id=0)
    stages.tt.close_device.assert_called_once_with(stages.handle)
    assert len(snapshot) == 2 and all(not root.exists() for root in snapshot)
