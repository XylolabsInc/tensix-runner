# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Packed `tensix_pack.json` exports load to exactly the bf16 grid of the unpacked export.

Each test packs a family's synthetic export with tensix_bfp.packed and compares every decoded
tensor, its stored shape and its dtype with the unpacked export; the negative tests corrupt the
packed copy one field at a time and expect a refusal."""

import json
from typing import ClassVar

import pytest
import torch
from conftest import write_export
from packed_twin import assert_twin, bits, pack_twin
from safetensors.torch import load_file, save_file
from test_chronos3 import export_path  # noqa: F401
from test_embedding import export_dir as embedding_dir  # noqa: F401
from test_gemma4_moe import make_export as make_gemma4_moe
from test_gpt_oss import write_gpt_export
from test_hunyuan import checkpoint as hunyuan_checkpoint
from test_nemotron_h import small_export  # noqa: F401
from test_qwen3_vl import vl_export  # noqa: F401
from test_qwen4_moe import make_qwen4_export
from test_qwen35_moe import make_export as make_qwen35_moe

from tensix_runner.export import Export, ExportError

AT_PACK = [(r"\.weight$", "bfp8")]


@pytest.mark.parametrize("model_type", ["qwen3", "qwen2", "llama", "mistral", "granite"])
def test_dense_families(tiny_export, tmp_path, model_type):
    config = json.loads((tiny_export / "config.json").read_text())
    (tiny_export / "config.json").write_text(json.dumps({**config, "model_type": model_type}))
    _, records = assert_twin(tiny_export, tmp_path, at_least=4)
    assert {r["format"] for r in records.values()} == {"bfp4", "bfp8"}


def test_packed_export_runs_in_transformers(tmp_path):
    """pcc's CPU reference builds a packed export's model from its decoded tensors, with the
    unpacked export's logits (AutoModelForCausalLM.from_pretrained(None) fails in transformers 5)."""
    transformers = pytest.importorskip("transformers")
    from tensix_runner import pcc
    from tensix_runner.bfp import bfp

    cfg = transformers.Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(cfg)
    tensors = {
        k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if k != "lm_head.weight"
    }
    layers = {"0": {"self_attn.q_proj": "bfp8", "mlp.down_proj": "bfp4"}}
    for name, mantissa in (("self_attn.q_proj", 7), ("mlp.down_proj", 3)):  # on their grids
        w = tensors[f"model.layers.0.{name}.weight"].float()
        tensors[f"model.layers.0.{name}.weight"] = (
            bfp(w.T.contiguous(), mantissa).T.contiguous().to(torch.bfloat16)
        )
    root = write_export(tmp_path / "src", tensors, layers, json.loads(cfg.to_json_string()))
    out, _ = assert_twin(root, tmp_path, at_least=2)
    index = root / "model.safetensors.index.json"  # transformers reads the index's metadata
    index.write_text(json.dumps({"metadata": {}, **json.loads(index.read_text())}))
    logits = []
    for path in (root, out):
        ex = Export(path)
        try:
            with torch.no_grad():
                logits.append(pcc._hf_model(ex)(input_ids=torch.tensor([[1, 2, 3, 4]])).logits)
        finally:
            ex.close()
    assert torch.equal(logits[0], logits[1])


def test_packed_reference_takes_the_text_config_of_a_composite_config():
    """A text-only class gets the text part of a composite config, as Auto*.from_pretrained gives
    it: Qwen3.5's Qwen3_5Config keeps vocab_size in text_config (an AttributeError otherwise)."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Qwen3_5Config"):
        pytest.skip("transformers without Qwen3.5")
    from tensix_runner import pcc

    config = transformers.Qwen3_5Config()
    cls, got = pcc.model_class(transformers.AutoModelForCausalLM, config)
    assert cls.config_class is type(config.get_text_config())
    assert got is config.get_text_config() and got.vocab_size == config.get_text_config().vocab_size
    qwen3 = transformers.Qwen3Config()
    cls, got = pcc.model_class(transformers.AutoModelForCausalLM, qwen3)
    assert cls is transformers.Qwen3ForCausalLM and got is qwen3
    assert pcc.model_class(transformers.Qwen3ForCausalLM, qwen3) == (
        transformers.Qwen3ForCausalLM,
        qwen3,
    )


def test_packed_reference_loads_local_auto_map_with_trust_remote_code(tmp_path):
    """Packed exports with custom `auto_map` modules (e.g. Flung) forward `trust_remote_code`
    when building the CPU reference model, and refuse when `trust_remote_code` is false."""
    transformers = pytest.importorskip("transformers")
    from tensix_runner import pcc

    src = tmp_path / "custom_packed"
    src.mkdir()
    (src / "configuration_dummy.py").write_text(
        "from transformers import PretrainedConfig\n"
        "class DummyConfig(PretrainedConfig):\n"
        "    model_type = 'dummy_custom'\n"
        "    def __init__(self, hidden_size=4, **kw):\n"
        "        super().__init__(**kw)\n"
        "        self.hidden_size = hidden_size\n"
    )
    (src / "modeling_dummy.py").write_text(
        "import torch\n"
        "from transformers import PreTrainedModel\n"
        "from .configuration_dummy import DummyConfig\n"
        "class DummyModel(PreTrainedModel):\n"
        "    config_class = DummyConfig\n"
        "    def __init__(self, config):\n"
        "        super().__init__(config)\n"
        "        self.proj = torch.nn.Linear(config.hidden_size, config.hidden_size, bias=False)\n"
        "        self.post_init()\n"
        "    def forward(self, x):\n"
        "        return self.proj(x)\n"
    )
    (src / "config.json").write_text(
        json.dumps(
            {
                "model_type": "dummy_custom",
                "hidden_size": 4,
                "auto_map": {
                    "AutoConfig": "configuration_dummy.DummyConfig",
                    "AutoModel": "modeling_dummy.DummyModel",
                },
            }
        )
    )
    weight = torch.eye(4, dtype=torch.bfloat16)

    class FakePackedExport:
        records: ClassVar[dict] = {"proj.weight": {"format": "bfp8"}}
        weight_map: ClassVar[dict] = {"proj.weight": "model.safetensors"}

        def get(self, name):
            return weight

    ex = FakePackedExport()
    model = pcc.from_export(
        transformers.AutoModel, ex, str(src), dtype=torch.float32, trust_remote_code=True
    )
    assert type(model).__name__ == "DummyModel"
    x = torch.arange(4, dtype=torch.float32).unsqueeze(0)
    assert torch.allclose(model(x), x)
    with pytest.raises(NotImplementedError):
        pcc.model_class(transformers.AutoModel, model.config, path=src, trust_remote_code=False)


def test_qwen3_vl(vl_export, tmp_path):  # noqa: F811
    assert_twin(vl_export.root, tmp_path, at_pack=AT_PACK, at_least=4)


@pytest.mark.parametrize("nested", [False, True])
def test_qwen35_moe(tmp_path, nested):
    root = make_qwen35_moe(tmp_path / "src", nested=nested)
    _, records = assert_twin(root, tmp_path, at_least=3)
    assert any(len(r["stored_shape"]) == 3 for r in records.values())


@pytest.mark.parametrize("nested", [False, True])
def test_qwen4_moe(tmp_path, nested):
    root = make_qwen4_export(tmp_path / "src", nested=nested)
    assert_twin(root, tmp_path)


def test_gemma4_moe(tmp_path):
    assert_twin(make_gemma4_moe(tmp_path / "src").root, tmp_path)


def test_gpt_oss(tmp_path):
    """The bfp8 export puts its grid on the other axis, which pack() (transposed only) refuses."""
    _, records = assert_twin(write_gpt_export(tmp_path / "src", "bfp4"), tmp_path)
    assert any(len(r["stored_shape"]) == 3 for r in records.values())


@pytest.mark.parametrize("variant", ["bfp4", "bfp8"])
@pytest.mark.parametrize("index", [True, False])
def test_hunyuan(tmp_path, monkeypatch, variant, index):
    monkeypatch.setenv("TENSIX_RUNNER_CACHE_DIR", str(tmp_path / "cache"))
    root = hunyuan_checkpoint(tmp_path / "src", variant, index=index, declared=True)[0]
    out, _ = assert_twin(root, tmp_path)
    # Without quant4.json the formats come from tensix_pack.json records without decoding shards.
    (root / "quant4.json").unlink()
    (out / "quant4.json").unlink()
    expected_formats = Export(root).formats
    packed_ex = Export(out)
    monkeypatch.setattr(
        packed_ex,
        "get",
        lambda name: (_ for _ in ()).throw(AssertionError(f"decoded packed tensor {name}")),
    )
    assert packed_ex.formats == expected_formats


def test_nemotron_h(small_export, tmp_path):  # noqa: F811
    assert_twin(small_export.root, tmp_path)


def test_chronos3(export_path, tmp_path):  # noqa: F811
    assert_twin(export_path[0], tmp_path, at_pack=AT_PACK, bare=True, at_least=4)


def test_embedding(embedding_dir, tmp_path):  # noqa: F811
    save_file(
        {"model.layers.0.self_attn.q_proj.weight": torch.ones(64, 64, dtype=torch.bfloat16)},
        embedding_dir / "model.safetensors",
    )
    (embedding_dir / "quant4.json").write_text(
        json.dumps({"layers": {"0": {"self_attn.q_proj": {"format": "bfp8"}}}})
    )
    assert_twin(embedding_dir, tmp_path)


def flat_export(root, config, formats, extra):
    """A flat `formats` manifest (flung, Gr00tN1d7) of power-of-two matrices, packed at pack time."""
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(config))
    (root / "quant4.json").write_text(json.dumps({"variant": "bfp4", "formats": formats}))
    tensors = {k: torch.ones((32, 32), dtype=torch.bfloat16) * 0.5 for k in (*formats, *extra)}
    save_file(tensors, str(root / "model.safetensors"))
    return root


def test_flung(tmp_path):
    from test_flung import _cfg

    formats = {"blocks.0.mod1.lin.weight": "bfloat4_b", "self_cond_proj.weight": "bfloat8_b"}
    extra = ("embed_table.weight", "output_head.proj.weight")
    root = flat_export(tmp_path / "src", _cfg(depth=1), formats, extra)
    assert_twin(root, tmp_path, at_pack=AT_PACK, at_least=4)


def test_gr00t_n17(tmp_path):
    from test_gr00t_n17 import _base_config

    names = (
        "backbone.model.model.visual.blocks.0.attn.qkv.weight",
        "backbone.model.model.language_model.layers.0.self_attn.q_proj.weight",
        "action_head.model.transformer_blocks.0.attn1.to_q.weight",
    )
    root = flat_export(tmp_path / "src", _base_config(), {}, names)
    assert_twin(root, tmp_path, at_pack=AT_PACK, at_least=3)


# --- records, one field at a time --------------------------------------------------------------


@pytest.fixture
def twin(tiny_export, tmp_path):
    from packed_twin import dict_formats

    dict_formats(tiny_export)
    out = tmp_path / "packed"
    pack_twin(tiny_export, out)
    return out


def edit(root, change):
    path = root / "tensix_pack.json"
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


NAME = "model.layers.0.mlp.down_proj.weight"


def first(data):
    return data["tensors"][NAME]


@pytest.mark.parametrize(
    "change, text",
    [
        (lambda d: d.update(format="other"), "unsupported tile format"),
        (lambda d: d.update(format_version=2), "unsupported tile format"),
        (lambda d: d.update(tile=[16, 16]), "unsupported tile format"),
        (lambda d: first(d).update(format="bfp2"), "neither bfp4 nor bfp8"),
        (lambda d: first(d).update(orientation="rotated"), "orientation"),
        (lambda d: first(d).update(stored_shape=[32]), "stored_shape"),
        (lambda d: first(d).update(stored_shape=[32, 48]), "multiple of 32"),
        (lambda d: first(d).update(stored_shape=[64, 32]), "disagree with stored_shape"),
        (lambda d: first(d).update(tiles=[1, 1]), "disagree with stored_shape"),
        (lambda d: first(d).update(bytes=1), "byte length"),
        (lambda d: first(d).update(bf16_sha256="0" * 64), "bf16_sha256"),
        (lambda d: first(d).update(bf16_sha256="xyz"), "bf16_sha256"),
        (lambda d: d["tensors"].update(missing=first(d)), "invalid packed tensor directory"),
    ],
)
def test_records_are_refused(twin, change, text):
    edit(twin, change)
    with pytest.raises(ExportError, match=text):
        ex = Export(twin)
        ex.get(NAME)


def test_corrupt_tile_bytes_fail_the_hash(twin):
    shard = next(twin.glob("*.safetensors"))
    tensors = load_file(shard)
    tensors[NAME][0, 0] ^= 1
    save_file(tensors, shard, metadata={"format": "pt"})
    ex = Export(twin)
    with pytest.raises(ExportError, match="bf16_sha256"):
        ex.get(NAME)


def test_unlisted_u8_tensor_is_refused(twin):
    shard = next(twin.glob("*.safetensors"))
    tensors = load_file(shard)
    tensors["model.stray"] = torch.zeros(3, dtype=torch.uint8)
    save_file(tensors, shard, metadata={"format": "pt"})
    index = twin / "model.safetensors.index.json"
    if index.exists():
        data = json.loads(index.read_text())
        data["weight_map"]["model.stray"] = shard.name
        index.write_text(json.dumps(data))
    with pytest.raises(ExportError, match="U8 tensor"):
        Export(twin)


def test_listed_tensor_must_be_u8_of_the_tile_shape(twin):
    shard = next(s for s in twin.glob("*.safetensors") if NAME in load_file(s))
    tensors = load_file(shard)
    tensors[NAME] = tensors[NAME][:-1]
    save_file(tensors, shard, metadata={"format": "pt"})
    with pytest.raises(ExportError, match="the record needs U8"):
        Export(twin)


def test_listed_tensor_stored_as_bf16_is_refused(twin):
    shard = next(s for s in twin.glob("*.safetensors") if NAME in load_file(s))
    tensors = load_file(shard)
    tensors[NAME] = torch.zeros(32, 64, dtype=torch.bfloat16)
    save_file(tensors, shard, metadata={"format": "pt"})
    with pytest.raises(ExportError, match="the record needs U8"):
        Export(twin)


def test_duplicate_record_keys_are_refused(twin):
    path = twin / "tensix_pack.json"
    path.write_text(path.read_text().replace('"tensors": {', '"tensors": {"a": {}, "a": {}, ', 1))
    with pytest.raises(ExportError, match="duplicate"):
        Export(twin)


def test_without_records_the_export_loads_as_before(tiny_export):
    ex = Export(tiny_export)
    assert ex.records is None
    assert ex.get(NAME).dtype == torch.bfloat16
    assert ex.dtype(NAME) == "BF16"


def test_u8_without_a_directory_is_not_inspected(tiny_export):
    """No tensix_pack.json: no header scan, so a bf16-grid export loads exactly as before."""
    shard = next(tiny_export.glob("*.safetensors"))
    tensors = load_file(shard)
    tensors["extra.u8"] = torch.zeros(3, dtype=torch.uint8)
    save_file(tensors, shard, metadata={"format": "pt"})
    assert Export(tiny_export).records is None


def test_negative_zero_is_stored_as_positive_zero(tmp_path):
    root = write_export(
        tmp_path / "src",
        {
            "model.layers.0.mlp.down_proj.weight": torch.full((32, 32), -0.0, dtype=torch.bfloat16),
            "model.embed_tokens.weight": torch.ones(32, 32, dtype=torch.bfloat16),
        },
        {"0": {"mlp.down_proj": {"format": "bfp8"}}},
        {"model_type": "qwen3", "num_hidden_layers": 1, "tie_word_embeddings": True},
    )
    out = tmp_path / "packed"
    pack_twin(root, out)
    got = Export(out).get("model.layers.0.mlp.down_proj.weight")
    assert not torch.signbit(got).any() and not got.any()


@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
@pytest.mark.parametrize("orientation", ["transposed", "as_stored"])
@pytest.mark.parametrize("shape", [(64, 96), (3, 32, 64)])
def test_orientations_and_expert_matrices(tmp_path, fmt, orientation, shape):
    """Records the packer's CLI never writes (as_stored) decode like the ones it does."""
    packed = pytest.importorskip("tensix_bfp.packed")

    gen = torch.Generator().manual_seed(5)
    w = torch.randn(shape, generator=gen).bfloat16()
    flip = orientation == "transposed"
    grid = []
    for m in w.reshape(-1, *shape[-2:]):
        m = m.T if flip else m
        m = packed.decode(packed.encode(m, fmt, exact=False), fmt, m.shape)
        grid.append(m.T if flip else m)
    w = torch.stack(grid).reshape(shape)
    tile, record = packed.pack_tensor(w, fmt, orientation)
    root = tmp_path / "export"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "tie_word_embeddings": True})
    )
    (root / "quant4.json").write_text(json.dumps({"layers": {"0": {"mlp.down_proj": "bf16"}}}))
    save_file(
        {NAME: tile, "model.embed_tokens.weight": torch.ones(3, dtype=torch.bfloat16)},
        root / "model.safetensors",
    )
    (root / "tensix_pack.json").write_text(
        json.dumps(
            {
                "format": "tensix-bfp-tiles",
                "format_version": 1,
                "tile": [32, 32],
                "face": [16, 16],
                "tensors": {NAME: record},
            }
        )
    )
    ex = Export(root)
    assert torch.equal(bits(ex.get(NAME)), bits(w))
    assert ex.shape(NAME) == list(shape) and ex.dtype("model.embed_tokens.weight") == "BF16"
    if len(shape) == 3:
        assert torch.equal(bits(ex.part(NAME)[1]), bits(w[1]))


@pytest.mark.parametrize("which", ["gr00t_eagle", "lemondecider"])
def test_standalone_readers(tmp_path, which):
    """Exercise the readers used by GR00T and LemonDecider on packed tensors."""
    from tensix_runner.models import lemondecider

    root = tmp_path / "src"
    root.mkdir()
    if which == "gr00t_eagle":
        cls = Export
        config = {"model_type": "Gr00tN1d6"}
        name = "action_head.model.transformer_blocks.0.attn1.to_v.weight"
    else:
        cls = lemondecider._SafeReader
        config, name = {}, "w.weight"
    (root / "config.json").write_text(json.dumps(config))
    (root / "quant4.json").write_text("{}")
    save_file(
        {name: torch.full((32, 64), 0.5, dtype=torch.bfloat16), "b": torch.ones(2)},
        root / "model.safetensors",
    )
    out = tmp_path / "packed"
    pack_twin(root, out, AT_PACK)
    packed, original = cls(out), cls(root)
    try:
        assert packed.records[name]["format"] == "bfp8"
        assert torch.equal(bits(packed.get(name)), bits(original.get(name)))
        assert packed.get("b").dtype == torch.float32
    finally:
        if which == "gr00t_eagle":
            packed.close()
            original.close()


def test_inkling_refuses_tile_records(tmp_path):
    from test_inkling2_loop import _text_cfg

    save_file(
        {"embed.weight": torch.zeros(16, 32, dtype=torch.bfloat16)}, tmp_path / "top.safetensors"
    )
    (tmp_path / "config.json").write_text(json.dumps(_text_cfg()))
    (tmp_path / "export.json").write_text(
        json.dumps(
            {
                "format": "inkling-upload-grid-v1",
                "files": [{"path": "top.safetensors", "tensors": {"embed.weight": {}}}],
            }
        )
    )
    assert Export(tmp_path).inkling is not None
    (tmp_path / "tensix_pack.json").write_text("{}")
    with pytest.raises(ExportError, match="does not read tensix_pack.json"):
        Export(tmp_path)


def test_standalone_reader_refuses_a_shard_outside_the_export(tmp_path):
    from tensix_runner.packed_export import read_records

    (tmp_path / "tensix_pack.json").write_text(
        json.dumps(
            {
                "format": "tensix-bfp-tiles",
                "format_version": 1,
                "tile": [32, 32],
                "face": [16, 16],
                "tensors": {},
            }
        )
    )
    with pytest.raises(ExportError, match="not a file name"):
        read_records(tmp_path, {"w": "../x.safetensors"})


@pytest.mark.parametrize("module", ["kandinsky_sr2", "cohere_transcribe_v2"])
def test_component_readers_refuse_tile_records(tmp_path, module, monkeypatch):
    """These loaders read their safetensors directly, so a packed directory is refused."""
    import importlib
    import sys
    from unittest.mock import MagicMock

    monkeypatch.setitem(sys.modules, "ttnn", MagicMock())
    loader = importlib.import_module(f"tensix_runner.models.{module}")
    cls = loader.KandinskySR2DiT if module == "kandinsky_sr2" else loader.CohereTranscribeV2
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "tensix_pack.json").write_text("{}")
    with pytest.raises(NotImplementedError, match="tensix_pack.json"):
        cls(tmp_path, MagicMock())


def test_get_carries_the_checked_tiles(twin):
    """The tile bytes come with the tensor they were checked as, and only with that very tensor."""
    ex = Export(twin)
    try:
        name = next(n for n, r in ex.records.items() if len(r["stored_shape"]) == 2)
        rec = ex.records[name]
        w = ex.get(name)
        fmt, tiles, version = w.packed_tiles
        assert version == w._version
        assert fmt == rec["format"] and list(tiles.shape[:2]) == rec["tiles"]
        assert torch.equal(tiles.reshape(-1), ex.packed_source(name)[:].reshape(-1))
        for other in (
            w.T,
            w[:],
            w.float(),
            w.clone(),
            torch.cat((w, w)),
            w + 0,
            w.contiguous().detach(),
        ):
            assert not hasattr(other, "packed_tiles")
        # A second read is not hashed again, so its bytes are not vouched for.
        assert not hasattr(ex.get(name), "packed_tiles")
    finally:
        ex.close()
    ex = Export(twin)
    try:
        with torch.inference_mode():  # edits there leave no trace, so no tiles
            first = ex.get(name)
            assert torch.equal(first, w) and not hasattr(first, "packed_tiles")
    finally:
        ex.close()


@pytest.mark.parametrize("supported", [True, False])
def test_kernel_weights_pass_the_tiles_on(twin, monkeypatch, supported):
    from types import SimpleNamespace

    from tensix_runner import device, kernels

    ttnn = SimpleNamespace(bfloat16="bf16", bfloat8_b="bfp8", bfloat4_b="bfp4")
    monkeypatch.setitem(__import__("sys").modules, "ttnn", ttnn)
    seen, n_chips = [], [1]

    def with_tiles(_dev, w, dtype, *, tiles=None, glu_tiles=None, glu_up=None, mesh_chips=1):
        seen.append((dtype, tiles, glu_tiles))
        return {"w": None}

    def without(_dev, w, dtype, *, glu_up=None, mesh_chips=1):
        seen.append((dtype, None, None))
        return {"w": None}

    fl = SimpleNamespace(pack_weight=with_tiles if supported else without)
    monkeypatch.setattr(kernels, "fast_linear_mod", lambda: fl)
    monkeypatch.setattr(device, "chips", lambda _d: n_chips[0])
    w = torch.zeros(64, 32, dtype=torch.bfloat16)
    w.packed_tiles = ("bfp4", torch.zeros(1, 2, 576, dtype=torch.uint8), w._version)
    u = torch.zeros(64, 32, dtype=torch.bfloat16)
    u.packed_tiles = ("bfp4", torch.ones(1, 2, 576, dtype=torch.uint8), u._version)

    kernels.Weight(None, w, "bfp4")
    kernels.Weight.glu_fused(None, w, u, "bfp4")
    if supported:
        assert seen[0][1] is w.packed_tiles[1] and seen[0][2] is None
        assert seen[1][1] is w.packed_tiles[1] and seen[1][2] is u.packed_tiles[1]
    else:
        assert seen == [("bfp4", None, None)] * 2
    seen.clear()
    kernels.Weight(None, w, "bfp8")  # another format: packed from the values
    kernels.Weight.glu_fused(None, w, u.clone(), "bfp4")  # one half was changed
    n_chips[0] = 2
    kernels.Weight(None, w, "bfp4")  # a mesh splits the matrix
    n_chips[0] = 1
    w.add_(1)  # edited in place: the tiles no longer hold its values
    kernels.Weight(None, w, "bfp4")
    assert [s[1:] for s in seen] == [(None, None)] * 4
