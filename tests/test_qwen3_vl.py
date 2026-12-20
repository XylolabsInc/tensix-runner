# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen3-VL image preparation, positions, packing and request boundaries on the host."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import write_export
from PIL import Image

from tensix_runner import rope, serve_worker
from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES
from tensix_runner.models.qwen3 import Qwen3
from tensix_runner.models.qwen3_vl import (
    Qwen3VL,
    TextConfig,
    image_rope,
    rotary_axes,
    splice,
    text_storage,
    vision_storage,
)
from tensix_runner.models.qwen3_vl_vision import (
    VisionConfig,
    _rotate,
    axial_tables,
    pack_parameter,
    parameters,
    patch_coordinates,
    storage_shape,
    unpack_matrix,
)
from tensix_runner.qwen3_vl_check import ValueCheck, layout_checks
from tensix_runner.qwen3_vl_input import ImagePrompt, image_prompt, patch_rows, resized_shape

PNG = Path(__file__).parent / "data/tensor.png"
ROPE = {"rope_type": "default", "mrope_interleaved": True, "mrope_section": [24, 20, 20]}
TEXT = {
    "model_type": "qwen3_vl_text",
    "hidden_size": 128,
    "intermediate_size": 256,
    "vocab_size": 256,
    "num_hidden_layers": 4,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 128,
    "rope_theta": 5000000,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 262144,
    "rope_scaling": ROPE,
}
VISION = {
    "model_type": "qwen3_vl",
    "depth": 3,
    "hidden_size": 64,
    "num_heads": 1,
    "intermediate_size": 80,
    "out_hidden_size": 128,
    "hidden_act": "gelu_pytorch_tanh",
    "spatial_merge_size": 2,
    "patch_size": 16,
    "temporal_patch_size": 2,
    "in_channels": 3,
    "num_position_embeddings": 16,
    "deepstack_visual_indexes": [0, 1, 2],
}
IDS = {
    "vision_start_token_id": 200,
    "vision_end_token_id": 201,
    "image_token_id": 202,
    "video_token_id": 203,
}
CONFIG = dict(model_type="qwen3_vl", text_config=TEXT, vision_config=VISION, **IDS)


def test_pinned_image_and_processor_grid():
    assert (
        hashlib.sha256(PNG.read_bytes()).hexdigest()
        == "6112230de3507d7ca43ac9bc7bd79f12c8cf098b43592ee6cfecf77a1fe2fd3f"
    )
    with Image.open(PNG) as image:
        assert image.size == (395, 219)
        pixels, grid = patch_rows(image)
    assert grid == (1, 14, 24) and pixels.shape == (336, 1536)
    # Reference words from the antialiased uint8 resize and transformers' Qwen2-VL
    # normalization and patch packing on that 384 x 224 RGB image.
    words = pixels.view(torch.int16).numpy().astype("<i2", copy=False).tobytes()
    assert hashlib.sha256(words).hexdigest() == (
        "5c247460e5ee7fefa0b3cd1e57a7dd0e4ccdce453c25c7e2dbfe79f273ac95bc"
    )
    req = ImagePrompt(pixels, grid, 31)
    ids = [7] * 30 + [200] + [202] * 84 + [201, 9]
    req.validate(IDS, ids)
    positions, delta = req.positions(len(ids))
    assert req.count == 84 and delta == -72
    assert positions[:, [30, 31, 42, 43, 114, 115]].tolist() == [
        [30, 31, 31, 31, 31, 43],
        [30, 31, 31, 32, 37, 43],
        [30, 31, 42, 31, 42, 43],
    ]
    assert req.token_types(len(ids)) == [0] * 31 + [1] * 84 + [0, 0]


@pytest.mark.parametrize(
    "size,want",
    [
        ((219, 395), (224, 384)),
        ((80, 1040), (64, 1024)),
        ((112, 752), (128, 768)),
        ((32, 32), (256, 256)),
        ((8192, 8192), (4096, 4096)),
        ((32, 6400), (32, 6400)),
    ],
)
def test_resize_rules(size, want):
    assert resized_shape(*size) == want


def test_aspect_ratio_and_empty_image():
    for shape in ((1, 201), (201, 1), (0, 32)):
        with pytest.raises(ValueError, match="size"):
            resized_shape(*shape)


def test_marked_group_channels_time_and_pixel_order():
    # All three channels, four patches and sixteen rows/columns have distinguishable bytes.
    y, x = np.indices((256, 256))
    rgb = np.stack((y, x, (16 * (y // 16) + x // 16) % 256), -1).astype("uint8")
    pixels, _ = patch_rows(Image.fromarray(rgb))
    unflat = pixels.reshape(256, 3, 2, 16, 16)
    for row, (h, w) in enumerate(((0, 0), (0, 16), (16, 0), (16, 16), (0, 32))):
        expected = (
            torch.from_numpy(rgb[h : h + 16, w : w + 16]).permute(2, 0, 1).float() / 255 * 2 - 1
        ).bfloat16()
        for time in (0, 1):
            assert torch.equal(unflat[row, :, time].view(torch.int16), expected.view(torch.int16))


def test_reference_processor_patch_words_without_resize():
    hf = pytest.importorskip("transformers.models.qwen2_vl.image_processing_pil_qwen2_vl")
    processor = hf.Qwen2VLImageProcessorPil(
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        size={"shortest_edge": 65536, "longest_edge": 16777216},
        image_mean=[0.5] * 3,
        image_std=[0.5] * 3,
    )
    raw = (np.arange(256**2).reshape(256, 256) % 251).astype("uint8")
    image = Image.fromarray(raw).convert("RGBA")
    expected = processor(images=image, return_tensors="pt")
    pixels, grid = patch_rows(image)
    assert expected.image_grid_thw.tolist() == [list(grid)]
    assert torch.equal(expected.pixel_values.bfloat16().view(torch.int16), pixels.view(torch.int16))


@pytest.fixture
def prompt_export(tmp_path):
    from tokenizers import Tokenizer, models

    vocab = {"?": 0, "x": 1, "u": 2, "a": 3}
    special = {
        "<|vision_start|>": 200,
        "<|vision_end|>": 201,
        "<|image_pad|>": 202,
        "<|video_pad|>": 203,
    }
    vocab.update({f"unused{i}": i for i in range(4, 200)})
    tok = Tokenizer(models.WordLevel({**vocab, **special}, unk_token="?"))
    tok.add_special_tokens(list(special))
    tok.save(str(tmp_path / "tokenizer.json"))
    template = (
        "u{% for item in messages[0].content %}{% if item.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ item.text }}{% endif %}"
        "{% endfor %}{% if add_generation_prompt %}a{% endif %}"
    )
    (tmp_path / "chat_template.json").write_text(json.dumps({"chat_template": template}))
    (tmp_path / "tokenizer_config.json").write_text("{}")
    return SimpleNamespace(root=tmp_path, model_type="qwen3_vl_text", config=IDS)


def test_render_and_expand(prompt_export):
    tokens, image = image_prompt(prompt_export, "x", [PNG])
    assert tokens == [2, 200] + [202] * 84 + [201, 0]
    assert image.start == 2
    tokens, image = image_prompt(
        prompt_export, "x<|vision_start|><|image_pad|><|vision_end|>a", [PNG], raw=True
    )
    assert tokens == [1, 200] + [202] * 84 + [201, 3]
    assert image.token_types(len(tokens)) == [0, 0] + [1] * 84 + [0, 0]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "<|image_pad|>",
        "<|vision_start|><|image_pad|>",
        "<|vision_start|>x<|image_pad|><|vision_end|>",
        "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>",
    ],
)
def test_malformed_wrapper(prompt_export, text):
    with pytest.raises(ValueError, match="placeholder|span"):
        image_prompt(prompt_export, text, [PNG], raw=True)


def test_unsupported_media(prompt_export):
    for files in ([], [PNG, PNG], ["x.mp4"], ["x.wav"]):
        with pytest.raises(NotImplementedError):
            image_prompt(prompt_export, "x", files)
    wrap = "<|vision_start|><|image_pad|><|vision_end|>"
    for raw in (wrap + wrap, wrap + "<|video_pad|>", wrap + "<|audio_pad|>"):
        with pytest.raises(NotImplementedError):
            image_prompt(prompt_export, raw, [PNG], raw=True)
    prompt_export.model_type = "qwen3"
    with pytest.raises(NotImplementedError, match="image"):
        image_prompt(prompt_export, "x", [PNG])


@pytest.fixture
def image_worker(prompt_export):
    worker = serve_worker._Worker(None)
    worker.export = prompt_export
    worker.vocab_size = TEXT["vocab_size"]
    worker.model = SimpleNamespace(max_seq=96, image_inputs=True)
    return worker


def _worker_generate(worker, **fields):
    request = {
        "type": "generate",
        "id": "image-test",
        "tokens": [2, 200, 202, 201, 0],
        "max_new": 2,
        "stop_ids": [],
    } | fields
    action, payload = serve_worker._parse_request(json.dumps(request).encode())
    if action == "error":
        return payload
    worker.queued_ids[request["id"]] = 1
    return worker._dispatch(payload)


def test_worker_hello_advertises_images_before_load():
    worker = serve_worker._Worker(None)
    hello = worker._dispatch({"type": "hello", "proto": 1})
    assert "image" in hello["features"]
    assert hello["device"] is None


def test_worker_uses_cli_image_rows_and_caps_expanded_budget(image_worker, tmp_path):
    expected_ids, expected_image = image_prompt(image_worker.export, "x", [PNG])
    path = tmp_path / "still.img"
    path.write_bytes(PNG.read_bytes())
    emitted = []
    image_worker._send = emitted.append

    def prefill(tokens, *, image):
        assert tokens == expected_ids
        assert (image.grid, image.start) == (expected_image.grid, expected_image.start)
        assert torch.equal(image.pixels, expected_image.pixels)
        return 1

    def decode(token, position):
        assert position == len(expected_ids) + token - 1
        return token + 1

    image_worker.model.prefill = prefill
    image_worker.model.decode = decode
    reply = _worker_generate(image_worker, image=str(path), max_new=20)
    assert reply["type"] == "done" and reply["reason"] == "length"
    assert reply["n_prompt"] == len(expected_ids) == 88
    assert reply["n_new"] == 9
    assert emitted == [{"type": "token", "id": "image-test", "t": t} for t in range(1, 10)]


def test_worker_queued_image_cancel_reports_expanded_length(image_worker):
    image_worker.pending_cancels.add("image-test")
    assert _worker_generate(image_worker, image=str(PNG)) == {
        "type": "done",
        "id": "image-test",
        "reason": "cancel",
        "n_prompt": 88,
        "n_new": 0,
        "prefill_s": 0.0,
        "decode_s": 0.0,
        "cpu_s": 0.0,
    }


def _assert_worker_image_error(worker, match, **fields):
    model = worker.model
    reply = _worker_generate(worker, **fields)
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "generate", "image-test")
    assert match in reply["msg"]
    assert worker.model is model


def test_worker_rejects_image_on_text_model_and_still_generates_text(image_worker):
    del image_worker.model.image_inputs
    _assert_worker_image_error(image_worker, "does not support image", image=str(PNG))
    emitted = []
    image_worker._send = emitted.append

    def prefill(tokens):
        assert tokens == [2, 12]
        return 7

    image_worker.model.prefill = prefill
    reply = _worker_generate(image_worker, tokens=[2, 12], stop_ids=[7])
    assert reply["type"] == "done" and reply["reason"] == "stop"
    assert reply["n_prompt"] == 2 and reply["n_new"] == 1
    assert emitted == [{"type": "token", "id": "image-test", "t": 7}]


@pytest.mark.parametrize("image", [None, True, 123, []])
def test_worker_image_field_requires_string(image_worker, image):
    reply = _worker_generate(image_worker, image=image)
    assert (reply["type"], reply["kind"], reply["id"]) == ("error", "protocol", "image-test")
    assert "image" in reply["msg"]


def test_worker_image_path_must_be_absolute(image_worker):
    _assert_worker_image_error(image_worker, "absolute path", image="tests/data/tensor.png")


@pytest.mark.parametrize(
    "name,match",
    [
        ("missing.png", "No such file"),
        ("unreadable.img", "cannot identify image file"),
        ("video.MP4", "video and audio"),
        ("audio.wav", "video and audio"),
    ],
)
def test_worker_rejects_bad_image_files(image_worker, tmp_path, name, match):
    path = tmp_path / name
    if name == "unreadable.img":
        path.write_bytes(b"invalid image data")
    _assert_worker_image_error(image_worker, match, image=str(path))


@pytest.mark.parametrize(
    "tokens,match",
    [
        ([2, 0], "placeholder"),
        ([200, 202, 201, 200, 202, 201], "exactly one image"),
        ([200, 202, 202, 201], "placeholder"),
        ([200, 202, 0, 201], "span"),
        ([200, 202, 201, 203], "video"),
    ],
)
def test_worker_rejects_invalid_image_spans(image_worker, tokens, match):
    _assert_worker_image_error(image_worker, match, image=str(PNG), tokens=tokens)


@pytest.mark.parametrize("max_new", [0, 2])
def test_worker_rejects_overfull_expanded_prompt(image_worker, max_new):
    image_worker.model.max_seq = 64
    _assert_worker_image_error(
        image_worker, "exceeding max_seq 64", image=str(PNG), max_new=max_new
    )


def test_worker_checks_image_processor(image_worker):
    processor = image_worker.export.root / "preprocessor_config.json"
    processor.write_text(json.dumps({"merge_size": 4}))
    _assert_worker_image_error(image_worker, "merge_size", image=str(PNG))


@pytest.mark.parametrize(
    "update",
    [
        {"rope_scaling": {**ROPE, "mrope_interleaved": False}},
        {"rope_scaling": {**ROPE, "rope_type": "linear"}},
        {"rope_scaling": {**ROPE, "factor": 2}},
        {"partial_rotary_factor": 0.5},
        *(
            {"rope_scaling": {**ROPE, "mrope_section": value}}
            for value in ([24, 20], [24, 20, 19], [-1, 21, 44], [0, 32, 32])
        ),
        {"attention_bias": True},
        {"mlp_bias": True},
        {"sliding_window": 128},
        {"layer_types": ["sliding_attention"]},
        {"hidden_act": "gelu"},
    ],
)
def test_text_refusals(update):
    with pytest.raises(NotImplementedError):
        TextConfig({**TEXT, **update})


@pytest.mark.parametrize(
    "update",
    [
        {"patch_size": 14},
        {"temporal_patch_size": 1},
        {"spatial_merge_size": 4},
        {"in_channels": 1},
        {"hidden_act": "gelu"},
        {"out_hidden_size": 256},
        {"rope_parameters": {"rope_type": "linear"}},
        {"partial_rotary_factor": 0.5},
        {"window_size": 128},
        {"fullatt_block_indexes": [0]},
        {"deepstack_visual_indexes": [0, 0, 2]},
        {"deepstack_visual_indexes": [0, 1]},
        {"deepstack_visual_indexes": [0, 2, 1]},
        {"deepstack_visual_indexes": [0, 1, 3]},
        {"merger_hidden_act": "silu"},
        {"interpolation_align_corners": False},
    ],
)
def test_vision_refusals(update):
    with pytest.raises(NotImplementedError):
        VisionConfig({**VISION, **update}, 128)


def test_nonsquare_learned_table():
    with pytest.raises(ValueError, match="square"):
        VisionConfig({**VISION, "num_position_embeddings": 15}, 128)


@pytest.mark.parametrize(
    "key,value", [("online", True), ("online_block", 128), ("online_signs", [])]
)
def test_global_rotations(tiny_export, key, value):
    cfg = tiny_export / "config.json"
    cfg.write_text(json.dumps(CONFIG))
    manifest = tiny_export / "quant4.json"
    manifest.write_text(json.dumps({**json.loads(manifest.read_text()), key: value}))
    with pytest.raises(ExportError, match="rotation"):
        Export(tiny_export)


@pytest.fixture
def torch_ops(monkeypatch):
    """Torch stand-ins for the device operations that join rows and select RoPE streams."""
    fake = SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        uint32=torch.int32,
        TILE_LAYOUT="tile",
        ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram",
        from_torch=lambda x, dtype, **kw: x.to(dtype),
        embedding=lambda idx, table, **kw: table[idx.long()],
        where=lambda cond, x, y: torch.where(cond.bool(), x, y),
        concat=torch.cat,
        reshape=lambda x, shape, *args: x.reshape(shape),
        typecast=lambda x, dtype: x.to(dtype),
        neg=torch.neg,
        add=torch.add,
        multiply=torch.mul,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    return fake


def test_text_rope_against_transformers(torch_ops):
    hf = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    cfg = TextConfig(TEXT)
    ref = hf.Qwen3VLTextRotaryEmbedding(hf.Qwen3VLTextConfig(**TEXT))
    cos, sin = rope.tables(128, 128, cfg.theta)
    model = SimpleNamespace(
        cfg=cfg,
        device=None,
        rope=SimpleNamespace(cos_rows=cos.bfloat16(), sin_rows=sin.bfloat16()),
        ids=lambda ids: torch.tensor([ids]),
    )
    axes = rotary_axes(128, cfg.sections)
    assert axes[58:].tolist() == [1, 2, 0, 0, 0, 0]
    pos = torch.arange(32).repeat(3, 1)
    for unequal in (False, True):
        if unequal:
            pos[1] += 13
            pos[2] += 31
        got = image_rope(model, pos)
        want = ref(torch.zeros(1, 32, 128, dtype=torch.bfloat16), pos[:, None])
        for a, b in zip(got, want):
            assert torch.equal(a[0].view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("dim", [64, 72])
def test_axial_rope_against_transformers(torch_ops, dim):
    hf = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
    ref = hf.Qwen3VLVisionRotaryEmbedding(
        hf.Qwen3VLVisionConfig(hidden_size=dim * 16, num_heads=16)
    )
    y, x = patch_coordinates(4, 8)
    actual = []
    for table in axial_tables(8, dim):
        half = torch.cat([table[y], table[x]], 1)
        actual.append(half.repeat(1, 2))
    want = ref(torch.empty(0), torch.stack([y, x], 1))
    for a, b in zip(actual, want):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    vals = torch.arange(32 * dim).reshape(32, dim).sin().bfloat16()
    got = _rotate(vals, *actual)
    lo, hi = vals.float().chunk(2, 1)
    expected = torch.cat(
        [
            lo * want[0][:, : dim // 2] - hi * want[1][:, : dim // 2],
            hi * want[0][:, dim // 2 :] + lo * want[1][:, dim // 2 :],
        ],
        1,
    ).bfloat16()
    assert torch.equal(got, expected)


@pytest.mark.parametrize("add", [False, True])
def test_splice_across_tile(torch_ops, add):
    x = torch.arange(128 * 64).reshape(1, 1, 128, 64).bfloat16()
    visual = torch.linspace(-3, -1, 84 * 64).reshape(1, 1, 84, 64).bfloat16()
    got = splice(x, visual, 31, add=add)
    assert torch.equal(got[:, :, :31].view(torch.int16), x[:, :, :31].view(torch.int16))
    assert torch.equal(got[:, :, 115:].view(torch.int16), x[:, :, 115:].view(torch.int16))
    assert torch.equal(got[:, :, 31:115], x[:, :, 31:115] + visual if add else visual)


def test_next_text_request_resets_image_offset(monkeypatch, torch_ops):
    model = Qwen3VL.__new__(Qwen3VL)
    model.export = SimpleNamespace(config=IDS)
    model.max_seq, model.delta, model.device, model.cfg = 64, -72, None, TextConfig(TEXT)
    monkeypatch.setattr("tensix_runner.models.qwen3_vl._require_dram", lambda *args: None)
    monkeypatch.setattr(Qwen3, "prefill", lambda self, tokens: (self.delta, tokens))
    assert model.prefill([5, 6]) == (0, [5, 6])
    with pytest.raises(ValueError, match="max_seq"):
        model.prefill([1] * 65)
    with pytest.raises(ValueError, match="placeholders"):
        model.prefill([200, 202, 201])


def test_kv_position_and_decode_rope_offset(monkeypatch):
    monkeypatch.setattr(
        Qwen3,
        "position",
        lambda self, pos, device=True, *, rope_pos=None: (pos, rope_pos or pos, device),
    )
    model = Qwen3VL.__new__(Qwen3VL)
    model.delta = -72
    assert model.position(110, device=False) == (110, 38, False)
    model.delta = 0
    assert model.position(110) == (110, 110, True)


@pytest.fixture
def vl_export(tmp_path):
    torch.manual_seed(23)
    c = TextConfig(TEXT)
    vc = VisionConfig(VISION, c.dim)
    text_prefix = "model.language_model."
    layer = text_prefix + "layers.0."
    tensors = {
        layer + name + ".weight": torch.randn(shape, dtype=torch.bfloat16)
        for name, shape in c.shapes().items()
    }
    tensors[text_prefix + "embed_tokens.weight"] = torch.randn(c.vocab, c.dim, dtype=torch.bfloat16)
    tensors[text_prefix + "norm.weight"] = torch.randn(c.dim, dtype=torch.bfloat16)
    manifest = {"0": {name: "bf16" for name, shape in c.shapes().items() if len(shape) == 2}}
    for name, shape, _ in parameters(vc):
        tensors["model.visual." + name] = torch.randn(shape, dtype=torch.bfloat16)
    return Export(
        write_export(
            tmp_path / "vl",
            tensors,
            manifest,
            {**CONFIG, "tie_word_embeddings": True},
            lm_head_tensor="model.embed_tokens.weight",
        )
    )


def test_dispatch_shapes_layouts_and_head(vl_export):
    ex = vl_export
    assert FAMILIES[ex.model_type] == FAMILIES["qwen3_vl"] == "qwen3_vl"
    assert ex.prefix == "model.language_model."
    assert ex.head_name == ex.embed_name == "model.language_model.embed_tokens.weight"
    c = TextConfig(TEXT)
    assert text_storage(ex, c, [0], 64, True, 6) > text_storage(ex, c, [0], 64, True, 1)
    vc = VisionConfig(VISION, c.dim)
    assert vision_storage(vc, 6) > vision_storage(vc, 1)
    result = dict(layout_checks(ex, [0], host=True))
    assert all(result.values())
    assert set(ex.weight_map) == {k for k in result if k.startswith("model.visual.")} | {
        ex.name(0, name) for name in c.shapes()
    } | {ex.embed_name, ex.prefix + "norm.weight"}


@pytest.mark.device
def test_host_ttnn_round_trip(vl_export):
    pytest.importorskip("ttnn")
    try:
        result = dict(layout_checks(vl_export, [0]))
    except RuntimeError as err:
        if "No chips detected in the cluster" not in str(err):
            raise
        pytest.skip("the TT-NN host packer needs a chip or simulator for tile alignment")
    assert all(result.values()), [k for k, v in result.items() if not v]


@pytest.mark.device
@pytest.mark.parametrize("width", [1024, 1152])
def test_wide_deepstack_affines_use_tiled_rows(width):
    """The streaming LayerNorm kernel needs a tiled scale and bias over each full group."""
    ttnn = pytest.importorskip("ttnn")
    vc = VisionConfig({**VISION, "hidden_size": width, "num_heads": 16}, TEXT["hidden_size"])
    affines = [
        (shape, kind)
        for name, shape, kind in parameters(vc)
        if name.startswith("deepstack_merger_list.") and ".norm." in name
    ]
    assert affines == [((4 * width,), "tiled_vector")] * 6
    value = torch.arange(4 * width).bfloat16()
    value[0] = -0.0
    try:
        packed = pack_parameter(None, value, *affines[0])
    except RuntimeError as err:
        if "No chips detected in the cluster" not in str(err):
            raise
        pytest.skip("the TT-NN host packer needs a chip or simulator for tile alignment")
    assert packed.layout == ttnn.TILE_LAYOUT
    assert tuple(packed.padded_shape) == (1, 1, 32, 4 * width)
    full = ttnn.reshape(packed, packed.padded_shape, packed.padded_shape)
    assert ValueCheck().vision(ttnn.to_torch(full), value, "tiled_vector")


@pytest.mark.device
@pytest.mark.parametrize(
    "shape,kind", [((4304, 32), "matrix"), ((32, 4304), "matrix"), ((4304,), "tiled_vector")]
)
def test_8b_mlp_padding(shape, kind):
    ttnn = pytest.importorskip("ttnn")
    value = torch.randn(shape, dtype=torch.bfloat16)
    try:
        packed = pack_parameter(None, value, shape, kind)
    except RuntimeError as err:
        if "No chips detected in the cluster" not in str(err):
            raise
        pytest.skip("the TT-NN host packer needs a chip or simulator for tile alignment")
    got = unpack_matrix(packed) if kind == "matrix" else ttnn.to_torch(packed)
    assert tuple(got.shape) == storage_shape(shape, kind) and 4320 in got.shape
    assert ValueCheck().vision(got, value, kind)


@pytest.mark.export
def test_export_processor(export_dir):
    """Run the export's full fast processor and tokenizer as an independent image-input oracle."""
    pytest.importorskip("torchvision")
    from transformers import AutoProcessor

    ex = Export(export_dir)
    if ex.model_type not in ("qwen3_vl_text", "qwen3_vl"):
        pytest.skip("requires a Qwen3-VL export")
    processor = AutoProcessor.from_pretrained(ex.root, local_files_only=True)
    text = "Describe this image."
    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": str(PNG)}, {"type": "text", "text": text}],
        }
    ]
    ref = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        return_mm_token_type_ids=True,
    )
    tokens, req = image_prompt(ex, text, [PNG])
    assert ref.input_ids.tolist() == [tokens]
    assert ref.mm_token_type_ids.tolist() == [req.token_types(len(tokens))]
    assert ref.image_grid_thw.tolist() == [list(req.grid)]
    assert torch.equal(ref.pixel_values.bfloat16().view(torch.int16), req.pixels.view(torch.int16))


@pytest.fixture
def small_model(monkeypatch):
    """An in-memory BFP8/BFP4 decoder and bf16 tower with 72-wide vision heads."""
    hf = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")

    from tensix_runner import pcc
    from tensix_runner.bfp import MANTISSA_BITS, bfp

    torch.manual_seed(42)
    vc = {**VISION, "num_heads": 4, "hidden_size": 288, "intermediate_size": 304}
    cfg = {**CONFIG, "vision_config": vc}
    ref = hf.Qwen3VLForConditionalGeneration(hf.Qwen3VLConfig(**cfg)).eval()
    formats = {}
    with torch.no_grad():
        for name, weight in ref.named_parameters():
            if name.startswith("model.visual.") and name.endswith(".bias"):
                weight.normal_(std=0.02)
            if name.startswith("model.visual.") and "norm" in name and name.endswith(".weight"):
                weight.normal_(mean=1.0, std=0.05)
            weight.copy_(weight.bfloat16())
        for i, layer in enumerate(ref.model.language_model.layers):
            for name, weight in layer.named_parameters():
                if weight.ndim != 2:
                    continue
                fmt = "bfp8" if name.startswith("self_attn.") else "bfp4"
                formats[i, name.removesuffix(".weight")] = fmt
                weight.copy_(bfp(weight.T.contiguous(), MANTISSA_BITS[fmt]).T.bfloat16())
    tensors = {name: value.bfloat16() for name, value in ref.state_dict().items()}

    class MemoryShard:
        def __init__(self, name):
            self.value = tensors[name]

        def get_shape(self):
            return self.value.shape

        def get_dtype(self):
            return "BF16"

    ex = SimpleNamespace(
        config=cfg,
        text_config=TEXT,
        model_type="qwen3_vl_text",
        prefix="model.language_model.",
        head_format="bf16",
        head_name="lm_head.weight",
        embed_name="model.language_model.embed_tokens.weight",
        weight_map=tensors,
        get=tensors.__getitem__,
        part=MemoryShard,
        name=lambda i, proj: f"model.language_model.layers.{i}.{proj}.weight",
        formats=formats,
    )
    monkeypatch.setattr(pcc, "_hf_model", lambda _: ref)
    image = ImagePrompt(torch.randn(48, 1536).bfloat16(), (1, 6, 8), 31)
    tokens = [7] * 30 + [200] + [202] * 12 + [201, 9]
    return ex, tokens, image


@pytest.mark.device
def test_two_image_layers(device, small_model):
    """Two device layers on a small in-memory checkpoint, including an unaligned 72-wide head."""
    from tensix_runner.models import load
    from tensix_runner.qwen3_vl_pcc import check_image

    ex, tokens, image = small_model
    model = load(ex, device, max_seq=len(tokens) + 2, layers=[0, 1], head=False)
    fused = unpack_matrix(model.layers[0].wqkv).bfloat16()
    stored = torch.cat([ex.get(ex.name(0, f"self_attn.{k}_proj")) for k in "qkv"])
    assert torch.equal(fused, stored)
    changed = int(
        (fused.contiguous().view(torch.int16) != stored.view(torch.int16)).count_nonzero()
    )
    assert changed == int((stored.view(torch.int16) == -32768).count_nonzero()) > 0
    print(f"fused QKV readback: signed zeros normalized = {changed}, all values exact", flush=True)
    scores, wrong = check_image(
        model, tokens, image, [0, 1], 2, 0, lambda line: print(line, flush=True)
    )
    assert not wrong
    assert all(score >= 0.99 for score in scores.values()), scores


def test_vision_stages_against_transformers(small_model, torch_ops, monkeypatch):
    """Check the vision intermediates on torch tensors, including the padded SDPA heads."""
    from torch.nn import functional as F

    from tensix_runner import ops, pcc
    from tensix_runner.models.qwen3_vl_vision import VisionTower
    from tensix_runner.qwen3_vl_pcc import reference

    ex, tokens, image = small_model
    expected_positions, expected_delta = pcc._hf_model(ex).model.get_rope_index(
        input_ids=torch.tensor([tokens]),
        mm_token_type_ids=torch.tensor([image.token_types(len(tokens))]),
        image_grid_thw=torch.tensor([image.grid]),
    )
    positions, delta = image.positions(len(tokens))
    assert torch.equal(positions, expected_positions[:, 0])
    assert delta == expected_delta.item()
    expected, steps, logits = reference(ex, tokens, image, [0, 1], 2)
    assert len(steps) == len(logits) == 3
    fake = torch_ops

    def as_tensor(x, *, device, memory_config, **kw):
        assert device is not None and memory_config == fake.DRAM_MEMORY_CONFIG
        return fake.from_torch(x, **kw)

    fake.as_tensor = as_tensor
    fake.expand = lambda x, shape: x.expand(shape)
    fake.gather = lambda x, axis, indices: torch.gather(x, axis, indices.long())
    fake.floor, fake.clamp, fake.rsub = torch.floor, torch.clamp, torch.rsub
    fake.subtract, fake.transpose = torch.subtract, torch.transpose
    fake.to_layout = lambda x, layout: x
    fake.pad = lambda x, pads, value: F.pad(
        x, [p for pair in reversed(pads) for p in pair], value=value
    )
    fake.layer_norm = lambda x, epsilon, weight, bias, **kw: F.layer_norm(
        x, (x.shape[-1],), weight.flatten(), bias.flatten(), epsilon
    )
    fake.GeluVariant = SimpleNamespace(Tanh="tanh", Accurate="none")
    fake.gelu = lambda x, variant: F.gelu(x, approximate=variant)

    def attention(q, k, v, *, scale, is_causal, **kw):
        assert not is_causal and q.shape == k.shape == v.shape == (1, 4, 48, 96)
        assert scale == pytest.approx(72**-0.5)
        assert all(t[..., 72:].count_nonzero() == 0 for t in (q, k, v))
        return F.scaled_dot_product_attention(q, k, v, scale=scale)

    fake.transformer = SimpleNamespace(scaled_dot_product_attention=attention)
    monkeypatch.setattr(ops, "matrix", lambda dev, w, fmt: w.T.contiguous())
    monkeypatch.setattr(ops, "linear", torch.matmul)
    monkeypatch.setattr(ops, "compute_config", lambda: None)
    monkeypatch.setattr(ops, "sdpa_config", lambda dev: None)
    tower = VisionTower(ex, object(), VisionConfig(ex.config["vision_config"], 128))

    def compare(name, got):
        ref = expected.pop(name)
        assert pcc.pcc(got.float().reshape_as(ref), ref) >= 0.99, name

    final, taps = tower(image, compare)
    assert len(taps) == 3 and all(t.shape == (1, 1, 12, 128) for t in [final, *taps])
    assert list(expected) == ["text splice"]


def test_bad_grid_and_span(prompt_export):
    tokens, image = image_prompt(prompt_export, "x", [PNG])
    for grid in ((1, 13, 24), (1, 14, 23), (1, 14, 26)):
        with pytest.raises(ValueError):
            ImagePrompt(image.pixels, grid, image.start).validate(IDS, tokens)
    with pytest.raises(NotImplementedError):
        ImagePrompt(image.pixels, (2, 14, 24), image.start).validate(IDS, tokens)
    with pytest.raises(ValueError, match="span"):
        ImagePrompt(image.pixels, image.grid, image.start + 1).validate(IDS, tokens)


def test_untied_vl_head(vl_export):
    vl_export.config["tie_word_embeddings"] = False
    vl_export.manifest["lm_head_tensor"] = "lm_head.weight"
    with pytest.raises(ExportError, match="lm_head_tensor"):
        _ = vl_export.head_name
    vl_export.weight_map["lm_head.weight"] = "head.safetensors"
    assert vl_export.head_name == "lm_head.weight"


def test_missing_tensor_and_bad_shape(vl_export):
    from tensix_runner.models.qwen3_vl_vision import checked_value

    with pytest.raises(ExportError, match="expected bf16"):
        checked_value(vl_export, "model.visual.patch_embed.proj.weight", (64, 1536))
    missing = vl_export.name(0, "self_attn.q_norm")
    del vl_export.weight_map[missing]
    with pytest.raises(ExportError, match="q_norm"):
        text_storage(vl_export, TextConfig(TEXT), [0], 64, False, 1)


def test_context_and_free_dram_checked_before_loading(vl_export, monkeypatch):
    with pytest.raises(ValueError, match="max_seq"):
        Qwen3VL(vl_export, None, max_seq=262145, layers=[0])
    mock = SimpleNamespace(
        BufferType=SimpleNamespace(DRAM="dram"),
        get_memory_view=lambda dev, kind: SimpleNamespace(num_banks=2, total_bytes_free_per_bank=1),
    )
    monkeypatch.setitem(sys.modules, "ttnn", mock)
    monkeypatch.setattr("tensix_runner.models.qwen3_vl.info", lambda dev: "test device")
    with pytest.raises(MemoryError, match="2 bytes of DRAM free"):
        Qwen3VL(vl_export, None, max_seq=33, layers=[0])


@pytest.mark.device
@pytest.mark.export
def test_text_parity_after_image(export_dir, device):
    """Check real hidden rows and selected IDs against Qwen3, immediately after an image request."""
    import ttnn

    from tensix_runner import pcc
    from tensix_runner.models import load

    export = Export(export_dir)
    if export.model_type not in ("qwen3_vl", "qwen3_vl_text"):
        pytest.skip("requires a Qwen3-VL export")
    tokens, image = image_prompt(export, "Describe this image.", [PNG])
    opts = {"max_seq": 256, "layers": [0, 1]}
    model = load(export, device, **opts)
    plain = Qwen3(export, device, **opts)
    model.prefill(tokens, image=image)
    prompt = pcc.prompt_tokens(export, 32)

    def text_steps(m):
        hidden = []

        def observe(x):
            hidden.append(ttnn.to_torch(x).bfloat16().view(torch.int16).clone())
            return x

        prefill, decode = m.prefill_layers, m._decode_layers
        m.prefill_layers = lambda *args: observe(prefill(*args))
        m._decode_layers = lambda *args: observe(decode(*args))
        first = m.prefill(prompt)
        second = m.decode(first, len(prompt))
        return hidden, [first, second]

    got, ids = text_steps(model)
    want, expected = text_steps(plain)
    assert ids == expected and len(got) == len(want) == 2
    assert all(torch.equal(a, b) for a, b in zip(got, want))


def test_cli_rejects_unsupported_media(prompt_export, monkeypatch):
    from tensix_runner.cli import main

    with pytest.raises(NotImplementedError, match="video"):
        main(["run", "unused", "describe", "--video", "media"])
    prompt_export.close = lambda: None
    monkeypatch.setattr("tensix_runner.export.Export", lambda path: prompt_export)
    with pytest.raises(NotImplementedError, match="audio"):
        main(["run", "export", "describe", "--audio", "media.wav"])


def test_declared_patch_layout(prompt_export):
    (prompt_export.root / "preprocessor_config.json").write_text(json.dumps({"merge_size": 4}))
    with pytest.raises(NotImplementedError, match="merge_size"):
        image_prompt(prompt_export, "x", [PNG])


def test_cli_expanded_length_and_pcc_prefix(prompt_export, monkeypatch):
    from tensix_runner import cli

    monkeypatch.setattr("tensix_runner.export.Export", lambda path: prompt_export)
    monkeypatch.setattr("tensix_runner.qwen3_vl_pcc.Export", lambda path: prompt_export)
    prompt_export.close = lambda: None
    tokens, image = image_prompt(prompt_export, "x", [PNG])

    def opened(*args):
        raise AssertionError("device open")

    monkeypatch.setattr(cli, "_open_model", opened)
    run = ["run", "export", "x", "--image", str(PNG), "--max-seq", str(len(tokens))]
    with pytest.raises(ValueError, match="max-seq"):
        cli.main([*run, "--max-new", "2"])
    with pytest.raises(AssertionError, match="device open"):
        cli.main([*run, "--max-new", "1"])
    with pytest.raises(ValueError, match="complete image wrapper"):
        cli.main(
            [
                "pcc",
                "export",
                "--image",
                str(PNG),
                "--layers",
                "0,1",
                "--prefill",
                str(image.start + image.count),
            ]
        )
    monkeypatch.setattr("tensix_runner.device.open_device", opened)
    with pytest.raises(SystemExit, match="--max-seq"):
        cli.main(["pcc", "export", "--image", str(PNG), "--greedy", "1", "--max-seq", "32"])


def test_run_encodes_image_once_then_decodes_text(prompt_export, monkeypatch):
    from tensix_runner import cli

    calls = []
    prompt_export.text_config = {"eos_token_id": [7, 8]}
    prompt_export.close = lambda: calls.append("close export")
    monkeypatch.setattr("tensix_runner.export.Export", lambda path: prompt_export)
    monkeypatch.setitem(
        sys.modules, "ttnn", SimpleNamespace(close_device=lambda dev: calls.append("close device"))
    )

    def prefill(tokens, *, image):
        image.validate(prompt_export.config, tokens)
        calls.append(("prefill", len(tokens), image.count))
        return 1

    def decode(token, position):
        calls.append(("decode", token, position))
        return token + 1

    model = SimpleNamespace(max_seq=90, image_inputs=True, prefill=prefill, decode=decode)
    monkeypatch.setattr(cli, "_open_model", lambda args, ex: (ex, None, model))
    assert cli.main(["run", "export", "x", "--image", str(PNG), "--max-new", "3"]) == 0
    assert calls == [
        ("prefill", 88, 84),
        ("decode", 1, 88),
        ("decode", 2, 89),
        "close device",
        "close export",
    ]


def test_mixed_fused_formats_and_indexed_text_bias(vl_export):
    config = TextConfig(TEXT)
    vl_export.formats[0, "self_attn.k_proj"] = "bfp4"
    with pytest.raises(NotImplementedError, match="share one format"):
        text_storage(vl_export, config, [0], 32, False, 1)
    vl_export.weight_map[vl_export.prefix + "layers.0.self_attn.q_proj.bias"] = "a.safetensors"
    with pytest.raises(NotImplementedError, match="biases"):
        text_storage(vl_export, config, [0], 32, False, 1)


@pytest.mark.device
@pytest.mark.export
@pytest.mark.parametrize("dense_reader", [False, True])
def test_export_weight_layouts(export_dir, device, dense_reader, monkeypatch):
    """Read back both packing paths, including the real vision shard and resolved head."""
    from tensix_runner import kernels

    export = Export(export_dir)
    try:
        if export.model_type not in ("qwen3_vl", "qwen3_vl_text"):
            pytest.skip("requires a Qwen3-VL export")
        monkeypatch.setitem(kernels._STATE, "dr", None)
        monkeypatch.setitem(kernels._STATE, "path", None)
        if dense_reader and not kernels.enable():
            pytest.skip("TENSIX_KERNELS names no dense-reader checkout")
        mismatches = [label for label, exact in layout_checks(export, [0, 1], device) if not exact]
        assert not mismatches, mismatches
    finally:
        export.close()


@pytest.mark.parametrize("fmt,normalized", [("bf16", 0), ("bfp4", 1), ("bfp8", 1)])
def test_host_matrix_counts_the_signed_zeros_its_format_normalizes(fmt, normalized):
    w = torch.zeros(32, 32, dtype=torch.bfloat16)
    w[1, 8] = -0.0
    check = ValueCheck()
    assert check.matrix("QKV", w, fmt, None, True) == ("QKV", True)
    assert check.normalized_zeros == normalized


def test_value_check_counts_changed_zero_signs_and_rejects_any_other_difference():
    want = torch.tensor([-0.0, 0.0, -0.0, 1.0, -2.0], dtype=torch.bfloat16)
    got = torch.tensor([0.0, -0.0, -0.0, 1.0, -2.0], dtype=torch.float32)
    check = ValueCheck()
    assert check.equal(got, want)
    assert check.normalized_zeros == 2
    got[3] = torch.nextafter(torch.tensor(1.0), torch.tensor(2.0))
    assert not check.equal(got, want)
    assert check.normalized_zeros == 4
    got[3], got[4] = 1.0, 2.0
    assert not check.equal(got, want)
    assert not check.equal(got[:-1], want)


def test_value_check_includes_padding_and_counts_each_element_once(monkeypatch):
    w = torch.ones(32, 32, dtype=torch.bfloat16)
    stored = torch.zeros(64, 64)
    stored[:32, :32] = w
    stored[-1, -1] = stored[0, -1] = stored[-1, 0] = -0.0
    monkeypatch.setattr("tensix_runner.qwen3_vl_check.unpack_matrix", lambda packed: stored[:, :32])
    check = ValueCheck()
    assert check.matrix("QKV", w, "bfp8", None, False, object()) == ("QKV", True)
    assert check.normalized_zeros == 1
    assert check.vision(stored, w, "matrix")
    assert check.normalized_zeros == 4
    stored[-1, 0] = torch.finfo(torch.float32).tiny / 512
    assert check.matrix("QKV", w, "bfp8", None, False, object()) == ("QKV (nonzero padding)", False)
    assert not check.vision(stored, w, "matrix")


def test_check_reports_normalized_zeros_and_still_fails_off_grid(vl_export, monkeypatch, capsys):
    from tensix_runner.cli import main

    proj = "mlp.down_proj"
    name = vl_export.name(0, proj)
    read = vl_export.get
    w = torch.zeros_like(read(name))
    w[0, 0] = -0.0
    vl_export.formats[0, proj] = "bfp4"
    monkeypatch.setattr(vl_export, "get", lambda key: w if key == name else read(key))
    monkeypatch.setattr("tensix_runner.export.Export", lambda root: vl_export)
    command = ["check", str(vl_export.root), "--host", "--layers", "0"]
    assert main(command) == 0
    assert "signed zeros normalized = 1" in capsys.readouterr().out
    w[1, 0], w[2, 0] = 1, 2**-12
    assert main(command) == 1
    output = capsys.readouterr().out
    assert "MOVED layer 0 mlp.down_proj" in output and "signed zeros normalized = 1" in output


def test_other_family_check_keeps_its_result_and_summary(tiny_export, capsys):
    from tensix_runner.cli import main

    assert main(["check", str(tiny_export), "--host"]) == 0
    output = capsys.readouterr().out
    assert "5 of 5 matrices exact (torch's grid check)" in output
    assert "signed zeros" not in output
