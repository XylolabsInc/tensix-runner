# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Qwen4 MoE host tests and Blackhole ttsim verification.

Covers configuration parsing, manifest and manifest-less HF export loading, weight validation,
mHC/PLE/router/sigmoid-GDN math parity against pure PyTorch and upstream transformers references,
INT2-b32 symmetric PLE packing, two-region boundary safety checks, optional v2 kernel discovery,
refusals, and a 3-layer Blackhole ttsim PCC check (GDN + mHC, GDN + PLE + mHC, full attention + mHC).
"""

import json
import sys
import types
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from conftest import write_export
from safetensors.torch import save_file

from tensix_runner import kernels
from tensix_runner.bfp import bfp
from tensix_runner.cli import main
from tensix_runner.export import EXPERT_DOWN, EXPERT_GATE_UP, Export, ExportError
from tensix_runner.models import FAMILIES, check_modes, qwen4_moe
from tensix_runner.pcc import check_layers, pcc


def qwen4_text_config(
    *,
    h=64,
    layers=3,
    ple_layer_ids=(2,),
    num_experts=32,
    k=4,
    moe_i=32,
    shared_i=32,
    vocab=128,
    head_dim=64,
    partial_rotary_factor=1.0,
    k_heads=4,
    v_heads=8,
    kv_dim=32,
    ple_embed_dim=64,
    heads_per_ngram=8,
    split_ngram_parts=2,
):
    types_list = ["linear_attention" if i < layers - 1 else "full_attention" for i in range(layers)]
    return {
        "model_type": "qwen4_moe_text",
        "hidden_size": h,
        "num_hidden_layers": layers,
        "layer_types": types_list,
        "vocab_size": vocab,
        "eos_token_id": 2,
        "bos_token_id": 1,
        "pad_token_id": None,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "max_position_embeddings": 4096,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "attention_bias": False,
        "partial_rotary_factor": partial_rotary_factor,
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": partial_rotary_factor,
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
        },
        "linear_num_key_heads": k_heads,
        "linear_num_value_heads": v_heads,
        "linear_key_head_dim": kv_dim,
        "linear_value_head_dim": kv_dim,
        "linear_conv_kernel_dim": 4,
        "mamba_ssm_dtype": "float32",
        "output_gate_type": "sigmoid",
        "num_experts": num_experts,
        "num_experts_per_tok": k,
        "moe_intermediate_size": moe_i,
        "shared_expert_intermediate_size": shared_i,
        "norm_topk_prob": True,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": list(ple_layer_ids),
        "ple_embed_dim": ple_embed_dim,
        "ple_conv_kernel_size": 4,
        "ngram_size": 3,
        "heads_per_ngram": heads_per_ngram,
        "ngram_vocab_size_base": 16,
        "make_ngram_vocab_size_divisible_by": 16,
        "split_ngram_parts": split_ngram_parts,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": head_dim,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 2,
        "tie_word_embeddings": False,
    }


def _ple_prime_layout(base: int, n_heads: int, divisor: int):
    """Exact prime head sizes, offsets, and padded total rows matching Qwen4MoeTextNGramEmbedding."""

    def is_prime(v: int) -> bool:
        if v < 2:
            return False
        if v % 2 == 0:
            return v == 2
        d = 3
        while d * d <= v:
            if v % d == 0:
                return False
            d += 2
        return True

    sizes, offsets, total = [], [], 0
    cand = base - 1
    for _ in range(n_heads):
        cand += 1
        while not is_prime(cand):
            cand += 1
        sizes.append(cand)
        offsets.append(total)
        total += cand
    padded = ((total + divisor - 1) // divisor) * divisor
    return sizes, offsets, padded


def make_qwen4_export(
    root: Path,
    *,
    nested=True,
    with_manifest=True,
    sharded_ple=True,
    corrupt_expert=False,
    tc_overrides=None,
    seed=404,
):
    """Build a tiny 3-layer synthetic Qwen4 MoE export with grid-exact BF16 tensors."""
    tc = qwen4_text_config(**(tc_overrides or {}))
    cfg = (
        {"model_type": "qwen4_moe", "tie_word_embeddings": False, "text_config": tc}
        if nested
        else tc
    )
    prefix = "model.language_model." if nested else "model."
    c = qwen4_moe.Config(tc)
    gen = torch.Generator().manual_seed(seed)

    def make_w(shape, fmt):
        w = torch.randn(shape, generator=gen) * 0.06
        if fmt != "bf16":
            bits = {"bfp4": 3, "bfp8": 7}[fmt]
            w = bfp(w.transpose(-1, -2).contiguous(), bits).transpose(-1, -2)
        return w.bfloat16().contiguous()

    ple_sizes, ple_offsets, ple_padded = (
        _ple_prime_layout(
            tc["ngram_vocab_size_base"],
            c.ngram_heads,
            tc["make_ngram_vocab_size_divisible_by"],
        )
        if c.ple_layers
        else ([], [], 0)
    )

    layers_man, tensors = {}, {}
    for i in range(c.layers):
        p = f"{prefix}layers.{i}."
        projs, other = qwen4_moe.layer_shapes(c, i)
        layer_entry = {}
        for proj, shape in projs.items():
            fmt = qwen4_moe.default_projection_format(proj)
            layer_entry[proj] = {"format": fmt, "online": False}
            suffix = "" if proj in (EXPERT_GATE_UP, EXPERT_DOWN) else ".weight"
            tensors[p + proj + suffix] = make_w(shape, fmt)
        for suffix, shape in other.items():
            if suffix.endswith("layer_multipliers"):
                tensors[p + suffix] = torch.tensor([131, 257, 521], dtype=torch.int64)
            elif suffix.endswith("ngram_heads_vocab_sizes"):
                tensors[p + suffix] = torch.tensor(ple_sizes, dtype=torch.int64)
            elif suffix.endswith("ngram_heads_offsets"):
                tensors[p + suffix] = torch.tensor(ple_offsets, dtype=torch.int64)
            elif "norm" in suffix:
                tensors[p + suffix] = (torch.randn(shape, generator=gen) * 0.1).bfloat16()
            elif suffix.endswith("A_log"):
                tensors[p + suffix] = (torch.randn(shape, generator=gen) * 0.2).bfloat16()
            else:
                tensors[p + suffix] = (torch.randn(shape, generator=gen) * 0.1).bfloat16()
        if i in c.ple_layers:
            ple_w = make_w((ple_padded, c.ple_head_dim), "bf16")
            ep = p + "ple.ple_embedding.ngram_embedding."
            if sharded_ple:
                half = ple_padded // 2
                tensors[ep + "shard_0.weight"] = ple_w[:half].contiguous()
                tensors[ep + "shard_1.weight"] = ple_w[half:].contiguous()
            else:
                tensors[ep + "weight"] = ple_w
        if c.types[i] == qwen4_moe.ATTN:
            # Include QSA indexer weights that text-only mode skips for seq <= indexer_budget.
            qsa_dim = tc["indexer_head_dim"]
            qsa_out = (tc["indexer_n_heads"] + tc["indexer_kv_heads"]) * qsa_dim
            tensors[p + "self_attn.indexer.index_qk_proj.weight"] = make_w((qsa_out, c.dim), "bf16")
            tensors[p + "self_attn.indexer.q_layernorm.weight"] = torch.zeros(
                qsa_dim, dtype=torch.bfloat16
            )
            tensors[p + "self_attn.indexer.k_layernorm.weight"] = torch.zeros(
                qsa_dim, dtype=torch.bfloat16
            )
        layers_man[str(i)] = layer_entry

    if corrupt_expert:
        tensors[f"{prefix}layers.0.{EXPERT_GATE_UP}"][c.moe.experts - 1, 0, 3] = 0.000127

    hc = c.hc_count * c.dim
    tensors[prefix + "embed_tokens.weight"] = make_w((c.vocab, c.dim), "bf16")
    tensors[f"{prefix}{qwen4_moe.HC_MIXER}.hc_norm.weight"] = (
        torch.randn(hc, generator=gen) * 0.1
    ).bfloat16()
    tensors[f"{prefix}{qwen4_moe.HC_MIXER}.input_mix_weight_down.weight"] = make_w(
        (c.hc_lowrank, hc), "bf16"
    )
    tensors[f"{prefix}{qwen4_moe.HC_MIXER}.input_mix_weight_up.weight"] = make_w(
        (hc, c.hc_lowrank), "bf16"
    )
    tensors["lm_head.weight"] = make_w((c.vocab, c.dim), "bfp8")

    if nested:
        tensors["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(32, 32, dtype=torch.bfloat16)
        tensors["mtp.layers.0.mlp.gate.weight"] = torch.zeros(32, 32, dtype=torch.bfloat16)

    if with_manifest:
        out = write_export(
            root,
            tensors,
            layers_man,
            cfg,
            lm_head="bfp8",
            variant="router=bf16",
            lm_head_tensor="lm_head.weight",
        )
        idx_path = out / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text())
            idx.setdefault("metadata", {})
            idx_path.write_text(json.dumps(idx))
        return out

    # Manifest-less HF layout (as shipped in Xylolabs/Qwen4-35B-A3B-Tenstorrent-Tensix/bfp4/).
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    names = sorted(tensors)
    half = len(names) // 2
    wm = {}
    for shard, subset in (("a.safetensors", names[:half]), ("b.safetensors", names[half:])):
        save_file({k: tensors[k] for k in subset}, root / shard)
        wm.update(dict.fromkeys(subset, shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": wm})
    )
    return root


# --- config parsing & refusals ------------------------------------------------------------------


def test_config_parsing_and_layer_normalization():
    tc = qwen4_text_config()
    tc["layer_types"] = ["linear_attention", "linear_attention", "indexed_attention"]
    c = qwen4_moe.Config(tc)
    assert FAMILIES["qwen4_moe"] == FAMILIES["qwen4_moe_text"] == "qwen4_moe"
    assert c.types == ["linear_attention", "linear_attention", "full_attention"]
    assert c.ple_layers == frozenset({1})
    assert c.ngram_heads == 16
    assert c.ple_head_dim == 4
    assert c.ple_conv_state_len == 9
    assert c.hc_count == 4 and c.hc_lowrank == 32


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("output_gate_type", "silu", "output_gate_type"),
        ("output_gate_type", None, "output_gate_type"),
        ("hc_count", 2, "hc_count"),
        ("hc_lowrank", 48, "hc_lowrank"),
        ("ngram_size", 2, "ngram_size"),
        ("ple_conv_kernel_size", 3, "ple_conv_kernel_size"),
        (
            "layer_types",
            ["linear_attention", "linear_attention", "sliding_attention"],
            "layer_types",
        ),
        ("indexer_budget", 16, "indexer_budget"),
        ("hidden_act", "gelu", "hidden_act"),
        ("attention_bias", True, "attention_bias"),
        ("norm_topk_prob", False, "norm_topk_prob"),
    ],
)
def test_unsupported_config_refusals(field, value, match):
    tc = qwen4_text_config()
    tc[field] = value
    with pytest.raises(NotImplementedError, match=match):
        qwen4_moe.Config(tc)


def test_runtime_mode_and_device_refusals(tmp_path, monkeypatch):
    root = make_qwen4_export(tmp_path / "exp", with_manifest=True)
    ex = Export(root)

    check_modes(ex, trace=True)
    with pytest.raises(NotImplementedError, match="speculative"):
        check_modes(ex, speculative=True)
    with pytest.raises(NotImplementedError, match="speculative verification"):
        qwen4_moe.Qwen4Moe.verify(SimpleNamespace(), [1, 2], 0)

    tt = types.ModuleType("ttnn")
    tt.device = SimpleNamespace(Arch=SimpleNamespace(BLACKHOLE="bh"))
    monkeypatch.setitem(sys.modules, "ttnn", tt)
    wh = SimpleNamespace(arch=lambda: "wh")
    with pytest.raises(NotImplementedError, match="Blackhole"):
        qwen4_moe.Qwen4Moe(ex, wh, max_seq=64)

    bh = SimpleNamespace(arch=lambda: "bh")
    with pytest.raises(NotImplementedError, match="indexer_budget"):
        qwen4_moe.Qwen4Moe(ex, bh, max_seq=4096)


def test_dram_budget_refusal_on_tight_card(tmp_path):
    root = make_qwen4_export(tmp_path / "exp", with_manifest=True)
    ex = Export(root)
    c = qwen4_moe.Config(ex.text_config)
    dev_info = SimpleNamespace(grid=(8, 8), dram_banks=8, l1_bytes=1024 * 1024)
    tight_view = SimpleNamespace(total_bytes_free_per_bank=1024)
    with pytest.raises(MemoryError, match="DRAM"):
        qwen4_moe.check_dram_budget(
            ex, c, [0, 1, 2], True, 256, dev_info, tight_view, ple_bits=None
        )
    generous_view = SimpleNamespace(total_bytes_free_per_bank=1024**3)
    qwen4_moe.check_dram_budget(ex, c, [0, 1, 2], True, 256, dev_info, generous_view, ple_bits=None)


def test_ngram_table_bits(tmp_path, monkeypatch):
    monkeypatch.delenv("TENSIX_PLE_BITS", raising=False)
    old, new = SimpleNamespace(), SimpleNamespace(pack_ple_bfp4_pages=None)
    choices = qwen4_moe.ple_bit_choices
    assert [choices(old, False), choices(new, False), choices(new, True)] == [(2,), (4, 2), (2,)]
    monkeypatch.setenv("TENSIX_PLE_BITS", "2")
    assert choices(new, False) == (2,)
    monkeypatch.setenv("TENSIX_PLE_BITS", "4")
    assert choices(new, False) == (4,)
    with pytest.raises(NotImplementedError, match="newer tensix-kernels"):
        choices(old, False)
    assert [qwen4_moe.ple_table_bytes(17, b) for b in (2, 4, None)] == [1280, 1728, 4352]

    # Qwen4-35B-A3B: bytes a bank for one chip and for two; 4 bits fit one chip only without the reserve.
    def budget(need, ple_bits, reserve=0):
        if need - (640 * 2**20 if ple_bits == 2 else 0) + reserve > 2**32:
            raise MemoryError

    one, two = partial(budget, 4_199_058_944), partial(budget, 3_070_000_000)
    pick = qwen4_moe.pick_ple_bits
    assert [pick((4, 2), one), pick((4, 2), two), pick((4,), one), pick((2,), two)] == [2, 4, 4, 2]
    with pytest.raises(MemoryError):
        pick((4, 2), partial(budget, 2**33))

    # The 2-bit table of several shards, packed piece by piece, is the table packed at once.
    parts = {
        name: torch.randn(rows, 128).to(torch.bfloat16) for name, rows in (("a", 24), ("b", 9))
    }
    layer = qwen4_moe.PleLayer.__new__(qwen4_moe.PleLayer)
    layer.ple_gather_k = None
    out = torch.zeros(qwen4_moe.ple_table_bytes(33, 2) // 4, dtype=torch.int32)
    got = qwen4_moe.PleLayer._pack_table(layer, parts, {"names": ["a", "b"]}, 2, out)
    whole = qwen4_moe.pack_ple_int2_b32_sym(torch.cat(list(parts.values())))
    assert torch.equal(got, qwen4_moe.pack_ple_int2_pages(*whole))
    parts["b"].zero_()
    with pytest.raises(ExportError, match="b: only zeros from row 0"):
        qwen4_moe.PleLayer._pack_table(layer, parts, {"names": ["a", "b"]}, 2, out)


# --- export loading & validation contract -------------------------------------------------------


@pytest.mark.parametrize("with_manifest", [True, False], ids=["manifest", "no_manifest"])
@pytest.mark.parametrize("nested", [True, False], ids=["nested", "text_only"])
def test_export_loading_and_host_check(tmp_path, with_manifest, nested):
    root = make_qwen4_export(tmp_path / "exp", nested=nested, with_manifest=with_manifest)
    ex = Export(root)
    assert ex.is_qwen4_moe
    assert ex.prefix == ("model.language_model." if nested else "model.")
    assert ex.head_name == "lm_head.weight"
    assert ex.head_format == "bfp8"
    assert ex.formats[0, EXPERT_GATE_UP] == "bfp4"
    assert ex.formats[0, "linear_attn.in_proj_qkv"] == "bfp8"
    assert ex.formats[0, "linear_attn.in_proj_a"] == "bf16"
    assert ex.formats[0, "mlp.gate"] == "bf16"
    assert ex.formats[0, "attn_hyper_connection.input_mix_weight_down"] == "bf16"
    assert ex.formats[1, "ple.key_proj"] == "bf16"
    assert ex.formats[2, "self_attn.q_proj"] == "bfp8"
    assert main(["check", str(root), "--layers", "0,1,2", "--host"]) == 0


def test_qwen4_manifest_omits_bf16_in_proj_ab(tmp_path):
    """Exports that keep GDN in_proj_a/b and routing/mHC/PLE projections in BF16 omit them."""
    root = make_qwen4_export(tmp_path / "exp", nested=True, with_manifest=True)
    man_path = root / "quant4.json"
    man = json.loads(man_path.read_text())
    for layer_entry in man["layers"].values():
        for k in list(layer_entry):
            if layer_entry[k]["format"] == "bf16":
                del layer_entry[k]
    man_path.write_text(json.dumps(man))

    ex = Export(root)
    c = qwen4_moe.Config(ex.text_config)
    assert ex.formats[0, "linear_attn.in_proj_a"] == "bf16"
    assert ex.formats[0, "linear_attn.in_proj_b"] == "bf16"
    assert (2, "linear_attn.in_proj_a") not in ex.formats
    assert ex.formats[1, "ple.key_proj"] == "bf16"
    assert ex.formats[1, "ple.value_proj"] == "bf16"
    qwen4_moe.validate_weights(ex, c, list(range(c.layers)), head=True, kernel_experts=True)


def test_qwen4_tensix_packed_summary_manifest(tmp_path):
    """Summary quant4.json (`format: tensix-packed`, integer `layers`) reads formats from tensix_pack.json."""
    import hashlib

    from safetensors.torch import load_file

    from tensix_runner.packed_export import FORMAT as PACK_FORMAT
    from tensix_runner.packed_export import PACK, TILE_BYTES

    root = make_qwen4_export(tmp_path / "packed", nested=True, with_manifest=True)
    man = json.loads((root / "quant4.json").read_text())
    index = json.loads((root / "model.safetensors.index.json").read_text())

    records = {}
    for shard_name in sorted(set(index["weight_map"].values())):
        tensors = load_file(root / shard_name)
        packed_tensors = dict(tensors)
        for name, w in tensors.items():
            if name == "lm_head.weight":
                fmt = "bfp8"
            elif ".layers." in name and not name.startswith("mtp."):
                rest = name.split(".layers.", 1)[1]
                _, proj = rest.split(".", 1)
                proj_key = proj.removesuffix(".weight")
                fmt = qwen4_moe.default_projection_format(proj_key)
                if fmt == "bf16":
                    continue
            else:
                continue
            stored = list(w.shape)
            rows, cols = stored[-2], stored[-1]
            p_rows, p_cols = cols, rows
            tiles = [p_rows // 32, p_cols // 32]
            n_tiles = tiles[0] * tiles[1]
            tb = TILE_BYTES[fmt]
            if len(stored) == 3:
                u8_shape = [stored[0], n_tiles, tb]
                n_bytes = stored[0] * n_tiles * tb
            else:
                u8_shape = [n_tiles, tb]
                n_bytes = n_tiles * tb
            packed_tensors[name] = torch.zeros(u8_shape, dtype=torch.uint8)
            zeros_bf16 = torch.zeros(stored, dtype=torch.bfloat16)
            sha = hashlib.sha256(
                zeros_bf16.reshape(-1).view(torch.uint8).numpy().tobytes()
            ).hexdigest()
            records[name] = {
                "format": fmt,
                "stored_shape": stored,
                "orientation": "transposed",
                "packed_shape": [p_rows, p_cols],
                "tiles": tiles,
                "bytes": n_bytes,
                "bf16_sha256": sha,
            }
        save_file(packed_tensors, root / shard_name, metadata={"format": "pt"})
    (root / PACK).write_text(
        json.dumps(
            {
                "format": PACK_FORMAT,
                "format_version": 1,
                "tile": [32, 32],
                "face": [16, 16],
                "tensors": records,
            }
        )
    )
    summary = {
        "format": "tensix-packed",
        "variant": "bfp4",
        "tile_format": PACK_FORMAT,
        "tile_version": 1,
        "layers": len(man["layers"]),
        "dense_format": "bfloat8_b",
        "expert_format": "bfloat4_b",
        "lm_head_format": "bfloat8_b",
    }
    (root / "quant4.json").write_text(json.dumps(summary))

    ex = Export(root)
    c = qwen4_moe.Config(ex.text_config)
    assert ex.head_format == "bfp8"
    assert ex.formats[0, EXPERT_GATE_UP] == "bfp4"
    assert ex.formats[0, "linear_attn.in_proj_qkv"] == "bfp8"
    assert ex.formats[0, "linear_attn.in_proj_a"] == "bf16"
    assert ex.formats[0, "linear_attn.in_proj_b"] == "bf16"
    assert ex.formats[1, "ple.key_proj"] == "bf16"
    assert ex.formats[2, "self_attn.q_proj"] == "bfp8"
    qwen4_moe.validate_weights(ex, c, [0, 1, 2], head=True, kernel_experts=True)
    assert main(["check", str(root), "--layers", "0,1,2", "--host"]) == 0

    (root / "quant4.json").write_text(json.dumps({**summary, "lm_head_format": "bfloat4_b"}))
    with pytest.raises(ExportError, match="disagrees"):
        _ = Export(root).head_format

    (root / "quant4.json").write_text(json.dumps({**summary, "layers": 4}))
    with pytest.raises(ExportError, match="config declares"):
        Export(root)

    (root / "quant4.json").write_text(json.dumps(summary))
    (root / PACK).unlink()
    with pytest.raises(ExportError, match="requires tensix_pack.json"):
        Export(root)


def test_corrupt_expert_caught_by_host_check(tmp_path, capsys):
    root = make_qwen4_export(tmp_path / "bad", corrupt_expert=True)
    assert main(["check", str(root), "--layers", "0", "--host"]) == 1
    out = capsys.readouterr().out
    assert "MOVED layer 0 expert 31 mlp.experts.gate_proj (bfp4)" in out


def test_validate_weights_refuses_bad_shapes_bias_and_ties(tmp_path):
    root = make_qwen4_export(tmp_path / "exp")
    ex = Export(root)
    c = qwen4_moe.Config(ex.text_config)

    ex.formats[0, "mlp.gate"] = "bfp8"
    with pytest.raises(NotImplementedError, match="mlp.gate"):
        qwen4_moe.validate_weights(ex, c, [0])
    ex.formats[0, "mlp.gate"] = "bf16"

    ex.formats[0, EXPERT_DOWN] = "bfp8"
    with pytest.raises(NotImplementedError, match="bfp4"):
        qwen4_moe.validate_weights(ex, c, [0], kernel_experts=True)
    ex.formats[0, EXPERT_DOWN] = "bfp4"

    ex.weight_map[ex.prefix + "layers.0.mlp.gate.bias"] = "unused"
    with pytest.raises(NotImplementedError, match="bias"):
        qwen4_moe.validate_weights(ex, c, [0])
    del ex.weight_map[ex.prefix + "layers.0.mlp.gate.bias"]

    del ex.weight_map[f"{ex.prefix}{qwen4_moe.HC_MIXER}.hc_norm.weight"]
    with pytest.raises(ExportError, match="hyper_connection_mixer.hc_norm"):
        qwen4_moe.validate_weights(ex, c, [0], head=True)


def test_ple_sidecar_and_two_region_invariants(tmp_path):
    root = make_qwen4_export(tmp_path / "sidecar", tc_overrides={"ple_embed_dim": 2048})
    # Write a valid INT2-b32 sidecar for 48 rows (3 pages = 1920 bytes).
    rows = 48
    w = torch.randn(rows, 128, dtype=torch.bfloat16) * 0.05
    p_i32, sc = qwen4_moe.pack_ple_int2_b32_sym(w)
    pages = qwen4_moe.pack_ple_int2_pages(p_i32, sc)
    raw_bytes = pages.numpy().tobytes()
    assert len(raw_bytes) == 3 * 640
    (root / qwen4_moe.PLE_SIDECAR_BIN).write_bytes(raw_bytes)
    (root / qwen4_moe.PLE_SIDECAR_JSON).write_text(
        json.dumps(
            {
                "file": qwen4_moe.PLE_SIDECAR_BIN,
                "total_rows": rows,
                "row_dim": 128,
                "page_bytes": 640,
            }
        )
    )
    ex = Export(root)
    c = qwen4_moe.Config(ex.text_config)
    info = qwen4_moe.ple_table_info(ex, 1, c)
    assert info["mode"] == "int2_sidecar" and info["total_rows"] == rows

    # Two-region boundary validation.
    qwen4_moe.validate_ple_regions(160, 128, overflow_rows=32, overflow_bytes=32 * 40)
    with pytest.raises(ValueError, match="multiple of 16"):
        qwen4_moe.validate_ple_regions(160, 130, overflow_rows=32, overflow_bytes=32 * 40)
    with pytest.raises(ValueError, match="exceeds overflow_bytes"):
        qwen4_moe.validate_ple_regions(160, 128, overflow_rows=32, overflow_bytes=32 * 40 - 1)
    with pytest.raises(ValueError, match="total_rows"):
        qwen4_moe.validate_ple_regions(160, 128, overflow_rows=16, overflow_bytes=16 * 40)


# --- math parity against PyTorch & upstream transformers ----------------------------------------


def test_mhc_parity_against_transformers():
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    torch.manual_seed(11)
    tc = Qwen4MoeTextConfig(**qwen4_text_config())
    for use_combine in (True, False):
        mod = modeling.Qwen4MoeTextGatedResidual(tc, use_combine=use_combine).float().eval()
        with torch.no_grad():
            for p in mod.parameters():
                p.normal_(0.0, 0.1)
            x = torch.randn(1, 7, tc.hc_count * tc.hidden_size)
            ref = mod(x)
        w_inj = mod.block_inject_weight.weight if use_combine else None
        got = qwen4_moe.mhc_forward_ref(
            x[0],
            mod.hc_norm.weight,
            mod.input_mix_weight_down.weight,
            mod.input_mix_weight_up.weight,
            w_inj,
            hc_count=tc.hc_count,
            eps=tc.rms_norm_eps,
        )
        if use_combine:
            ref_mixed, _, ref_inj = ref
            got_mixed, got_inj = got
            assert torch.allclose(got_mixed, ref_mixed[0], atol=1e-5, rtol=1e-5)
            assert torch.allclose(got_inj, ref_inj[0], atol=1e-5, rtol=1e-5)
        else:
            assert torch.allclose(got, ref[0], atol=1e-5, rtol=1e-5)


def test_ngram_hash_eos_continuity_and_transformers_parity():
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    tc = Qwen4MoeTextConfig(**qwen4_text_config())
    emb = modeling.Qwen4MoeTextNGramEmbedding(tc, tc.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    eos = tc.eos_token_id
    # Sequence with multiple EOS resets, consecutive EOS tokens, and long run.
    seq = [5, 6, 7, eos, 8, 9, eos, eos, 10, 11, 12]

    ids_full, prev_full = qwen4_moe.ngram_row_ids(
        seq,
        emb.layer_multipliers,
        emb.ngram_heads_vocab_sizes,
        emb.ngram_heads_offsets,
        eos_token_id=eos,
    )
    # Chunked prefill + step-by-step decode must match single-pass full sequence bit-for-bit.
    ids_p, prev = qwen4_moe.ngram_row_ids(
        seq[:5],
        emb.layer_multipliers,
        emb.ngram_heads_vocab_sizes,
        emb.ngram_heads_offsets,
        eos_token_id=eos,
    )
    step_ids = [ids_p]
    for tok in seq[5:]:
        step, prev = qwen4_moe.ngram_row_ids(
            [tok],
            emb.layer_multipliers,
            emb.ngram_heads_vocab_sizes,
            emb.ngram_heads_offsets,
            eos_token_id=eos,
            prev_context=prev,
        )
        step_ids.append(step)
    assert torch.equal(torch.cat(step_ids, dim=0), ids_full)
    assert torch.equal(prev, prev_full)

    # Compare gathered embeddings directly against upstream Qwen4MoeTextNGramEmbedding.
    with torch.no_grad():
        emb.ngram_embedding.weight.normal_(0.0, 0.2)
        ref_out = emb(torch.tensor([seq], dtype=torch.long), cache=None)[0]
        got_out = emb.ngram_embedding.weight[ids_full].flatten(-2)
    assert torch.equal(got_out, ref_out)


def test_ple_int2_b32_sym_pack_roundtrip_and_layout():
    gen = torch.Generator().manual_seed(77)
    rows = 35  # non-multiple of 16 to exercise partial page zero-padding
    w = torch.randn((rows, 128), generator=gen).bfloat16()
    w[0].zero_()  # explicit zero row

    packed_i32, scales = qwen4_moe.pack_ple_int2_b32_sym(w)
    assert packed_i32.shape == (rows, 8) and packed_i32.dtype == torch.int32
    assert scales.shape == (rows, 4) and scales.dtype == torch.bfloat16

    pages = qwen4_moe.pack_ple_int2_pages(packed_i32, scales)
    assert pages.shape == (3, 160) and pages.element_size() * pages.shape[1] == 640
    p2, s2 = qwen4_moe.unpack_ple_int2_pages(pages, rows)
    assert torch.equal(p2, packed_i32) and torch.equal(s2, scales)

    recon = qwen4_moe.dequant_ple_int2_b32_sym(p2, s2)
    assert recon.shape == w.shape and recon.dtype == torch.bfloat16
    assert torch.equal(recon[0], torch.zeros_like(recon[0]))
    # Lloyd-Max 2-bit symmetric Gaussian MSE is ~0.118 * var; verify tight bound.
    mse = (recon[1:].float() - w[1:].float()).pow(2).mean().item()
    var = w[1:].float().pow(2).mean().item()
    assert mse / var < 0.14


def test_ple_dilated_conv_ring_continuity_and_transformers_parity():
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    torch.manual_seed(23)
    tc = Qwen4MoeTextConfig(**qwen4_text_config())
    ple = modeling.Qwen4MoeTextPLELayer(tc, layer_idx=1, ple_layer_index=0).float().eval()
    with torch.no_grad():
        for p in ple.parameters():
            p.normal_(0.0, 0.1)
        seq = [1, 5, 6, 7, 2, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        hyper = torch.randn(1, len(seq), tc.hc_count * tc.hidden_size)
        ref_delta = ple(hyper, torch.tensor([seq], dtype=torch.long), cache=None)
        ref_out = (hyper + ref_delta)[0]

        ids, _ = qwen4_moe.ngram_row_ids(
            seq,
            ple.ple_embedding.layer_multipliers,
            ple.ple_embedding.ngram_heads_vocab_sizes,
            ple.ple_embedding.ngram_heads_offsets,
            eos_token_id=tc.eos_token_id,
        )
        emb = ple.ple_embedding.ngram_embedding.weight[ids].flatten(-2)

    kwargs = {
        "key_w": ple.key_proj.weight,
        "val_w": ple.value_proj.weight,
        "norm_k_w": ple.norm_key.weight,
        "norm_q_w": ple.norm_query.weight,
        "norm_c_w": ple.norm_conv.weight,
        "conv_w": ple.conv1d.weight,
        "hc_count": tc.hc_count,
        "eps": tc.rms_norm_eps,
        "dilation": tc.ngram_size,
    }
    full_out, full_state = qwen4_moe.ple_forward_ref(hyper[0], emb, **kwargs)
    assert torch.allclose(full_out, ref_out, atol=1e-5, rtol=1e-5)

    # Chunked prefill (10 tokens) + step-by-step decode (4 tokens) must match full pass.
    p_out, state = qwen4_moe.ple_forward_ref(hyper[0, :10], emb[:10], **kwargs)
    parts = [p_out]
    for t in range(10, len(seq)):
        step_out, state = qwen4_moe.ple_forward_ref(
            hyper[0, t : t + 1], emb[t : t + 1], conv_state=state, **kwargs
        )
        parts.append(step_out)
    assert torch.allclose(torch.cat(parts, dim=0), ref_out, atol=1e-5, rtol=1e-5)
    assert torch.allclose(state, full_state, atol=1e-6)


def test_sigmoid_vs_silu_gdn_gate_diff():
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

    torch.manual_seed(5)
    x = torch.randn(4, 32)
    z = torch.randn(4, 32)
    g_sig = modeling.Qwen4MoeTextRMSNormGated(32, eps=1e-6, activation="sigmoid").float().eval()
    g_silu = modeling.Qwen4MoeTextRMSNormGated(32, eps=1e-6, activation="silu").float().eval()
    with torch.no_grad():
        g_sig.weight.uniform_(0.5, 1.5)
        g_silu.weight.copy_(g_sig.weight)
        out_sig = g_sig(x, z)
        out_silu = g_silu(x, z)
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * g_sig.weight
    assert torch.allclose(out_sig, normed * torch.sigmoid(z), atol=1e-6)
    assert not torch.allclose(out_sig, out_silu)


def test_router_and_sparse_moe_parity_against_transformers(tmp_path):
    modeling = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    root = make_qwen4_export(tmp_path / "moe_ref", nested=False)
    ex = Export(root)
    tc = Qwen4MoeTextConfig(**ex.text_config)
    block = modeling.Qwen4MoeTextSparseMoeBlock(tc).float().eval()
    prefix = ex.prefix + "layers.0.mlp."
    block.load_state_dict(
        {k[len(prefix) :]: ex.get(k).float() for k in ex.weight_map if k.startswith(prefix)}
    )
    x = torch.randn(9, tc.hidden_size, generator=torch.Generator().manual_seed(91))
    with torch.no_grad():
        _ref_logits, ref_w, ref_ids = block.gate(x)
        ref_out = block(x.unsqueeze(0))[0]

    # Reference router + routed + sigmoid-gated shared computation.
    router_w = ex.get(ex.name(0, "mlp.gate")).float()
    sg_w = ex.get(ex.name(0, "mlp.shared_expert_gate")).float()
    logits = x @ router_w.T
    probs = logits.softmax(-1)
    top_w, top_ids = probs.topk(tc.num_experts_per_tok, dim=-1)
    top_w = top_w / top_w.sum(-1, keepdim=True)
    assert torch.equal(top_ids, ref_ids)
    assert torch.allclose(top_w, ref_w, atol=1e-6)

    gu = ex.get(ex.name(0, EXPERT_GATE_UP)).float()
    down = ex.get(ex.name(0, EXPERT_DOWN)).float()
    routed = torch.zeros_like(x)
    for slot in range(tc.num_experts_per_tok):
        chosen = top_ids[:, slot]
        g, u = torch.bmm(gu[chosen], x.unsqueeze(-1)).squeeze(-1).chunk(2, dim=-1)
        mid = (torch.nn.functional.silu(g) * u * top_w[:, slot, None]).unsqueeze(-1)
        routed += torch.bmm(down[chosen], mid).squeeze(-1)
    sg_gate = ex.get(ex.name(0, qwen4_moe.SHARED + "gate_proj")).float()
    sg_up = ex.get(ex.name(0, qwen4_moe.SHARED + "up_proj")).float()
    sg_down = ex.get(ex.name(0, qwen4_moe.SHARED + "down_proj")).float()
    shared = (torch.nn.functional.silu(x @ sg_gate.T) * (x @ sg_up.T)) @ sg_down.T
    got_out = routed + torch.sigmoid(x @ sg_w.T) * shared
    assert pcc(got_out, ref_out) > 0.99999


def test_optional_v2_kernel_probe(monkeypatch):
    monkeypatch.setattr(kernels, "enabled", lambda: False)
    off = qwen4_moe.probe_optional_kernels()
    assert off == qwen4_moe.OptionalKernels()

    # Mock v2 kernel packages and confirm clean discovery + signature gating.
    monkeypatch.setattr(kernels, "enabled", lambda: True)
    mhc_pkg = types.ModuleType("mhc")
    mhc4_mod = SimpleNamespace(
        pack_w_down_splitk=lambda *a, **k: None,
        pack_w_up_grouped=lambda *a, **k: None,
        mhc_pre=lambda *a, **k: None,
        mhc_inject_pre=lambda *a, **k: None,
        mhc_down_up=lambda *a, **k: None,
    )
    mhc_pkg.mhc4 = mhc4_mod

    moe_pkg = types.ModuleType("moe")
    rf_mod = SimpleNamespace(
        pack_router_splitk=lambda *a, **k: None,
        moe_router_fused=lambda *a, **k: None,
    )
    moe8_mod = SimpleNamespace(append_shared_expert=lambda *a, **k: None)
    moe_pkg.router_fused = rf_mod
    moe_pkg.moe8 = moe8_mod

    gd_pkg = types.ModuleType("gated_delta")
    gd_scan_mod = SimpleNamespace(gated_delta_rule=lambda q, k, v, output_gate_type="silu": None)
    gd_dec_mod = SimpleNamespace(gated_delta_decode=lambda q, k, v: None)  # lacks output_gate_type
    gd_pkg.gdn_scan = gd_scan_mod
    gd_pkg.gdn_decode = gd_dec_mod

    ple_pkg = types.ModuleType("ple")
    ple_g = SimpleNamespace(PleTable=object, ple_gather_int2=lambda *a, **k: None)
    ple_f = SimpleNamespace(
        ple_gate_fused=lambda *a, **k: None,
        ple_conv_ring_add_fused=lambda *a, **k: None,
    )
    ple_pkg.gather = ple_g
    ple_pkg.fused = ple_f

    for name, mod in (
        ("mhc", mhc_pkg),
        ("mhc.mhc4", mhc4_mod),
        ("moe", moe_pkg),
        ("moe.router_fused", rf_mod),
        ("moe.moe8", moe8_mod),
        ("gated_delta", gd_pkg),
        ("gated_delta.gdn_scan", gd_scan_mod),
        ("gated_delta.gdn_decode", gd_dec_mod),
        ("ple", ple_pkg),
        ("ple.gather", ple_g),
        ("ple.fused", ple_f),
        ("mhc.mega", None),
        ("moe.moe_fast", None),
        ("attention", types.ModuleType("attention")),
        ("attention.prep_kv", None),
        ("lm_head_topk", types.ModuleType("lm_head_topk")),
        ("lm_head_topk.fast_head", None),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    got = qwen4_moe.probe_optional_kernels()
    assert got.mhc is mhc4_mod
    assert got.mhc_mega is None
    assert got.router_fused is rf_mod
    assert got.moe_fast is None
    assert got.append_shared_expert is moe8_mod.append_shared_expert
    assert got.attn_prep_kv is None
    assert got.gdn_scan is gd_scan_mod
    assert got.gdn_decode is None  # rejected cleanly because output_gate_type is absent
    assert got.ple_gather is ple_g
    assert got.ple_fused is ple_f
    assert got.fast_head is None

    # Now add the fused single-dispatch kernels and confirm clean discovery.
    mega_mod = SimpleNamespace(
        pack_w_down_mega=lambda *a, **k: None,
        pack_w_up_mega=lambda *a, **k: None,
        pack_gamma_mega=lambda *a, **k: None,
        pack_router_mega=lambda *a, **k: None,
        mhc_mega_op=lambda *a, **k: None,
    )
    mhc_pkg.mega = mega_mod
    mf_mod = SimpleNamespace(gate_up_fast=lambda *a, **k: None, down_fast=lambda *a, **k: None)
    moe_pkg.moe_fast = mf_mod
    attn_pkg = types.ModuleType("attention")
    pkv_mod = SimpleNamespace(attn_prep_kv=lambda *a, **k: None)
    attn_pkg.prep_kv = pkv_mod
    lmh_pkg = types.ModuleType("lm_head_topk")
    fh_mod = SimpleNamespace(pack_lmhead_subblock=lambda *a, **k: None, FastDeviceHead=object)
    lmh_pkg.fast_head = fh_mod

    for name, mod in (
        ("mhc.mega", mega_mod),
        ("moe.moe_fast", mf_mod),
        ("attention", attn_pkg),
        ("attention.prep_kv", pkv_mod),
        ("lm_head_topk", lmh_pkg),
        ("lm_head_topk.fast_head", fh_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    got2 = qwen4_moe.probe_optional_kernels()
    assert got2.mhc_mega is mega_mod
    assert got2.moe_fast is mf_mod
    assert got2.attn_prep_kv is pkv_mod
    assert got2.fast_head is fh_mod


def test_pick_mega_grid_and_fast_head_adapter():
    # 8 DRAM banks with H=2048 (wt=64), lowrank=256 (lr_t=8): 8x3 grid (cpb=3) or 8x2 grid (cpb=2).
    assert qwen4_moe._pick_mega_grid(8, 64, 8, use_combine=True) == (8, 2)
    assert qwen4_moe._pick_mega_grid(8, 32, 8, use_combine=True) == (8, 2)
    assert qwen4_moe._pick_mega_grid(8, 80, 8, use_combine=True) == (8, 3)
    assert qwen4_moe._pick_mega_grid(8, 16, 8, use_combine=True) == (8, 2)
    assert qwen4_moe._pick_mega_grid(8, 2, 1, use_combine=True) == (2, 1)
    assert qwen4_moe._pick_mega_grid(8, 4, 8, use_combine=True) is None

    # FastHeadAdapter converts 1D torch tensor output to list[int].
    adapter = qwen4_moe._FastHeadAdapter(lambda _x, rows=1: torch.tensor([42], dtype=torch.int64))
    assert adapter(None, 1) == [42]


# --- Blackhole ttsim 3-layer PCC check ----------------------------------------------------------


@pytest.mark.device
def test_blackhole_ttsim_3layer_pcc(tmp_path, device):
    """3-layer synthetic Qwen4 MoE (GDN+mHC, GDN+PLE+mHC, full-attn+mHC) on Blackhole ttsim.

    Verifies PCC >= 0.99 against CPU FP32 transformers Qwen4MoeForCausalLM across prefill (32)
    and 2 decode steps, plus whole-model prefill/decode execution.
    """
    import ttnn

    if device.arch() != ttnn.device.Arch.BLACKHOLE:
        pytest.skip("Qwen4 MoE runs on Blackhole only")
    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

    root = make_qwen4_export(
        tmp_path / "qwen4_tiny",
        nested=False,
        with_manifest=True,
        sharded_ple=False,
        tc_overrides={
            "h": 64,
            "layers": 3,
            "ple_layer_ids": [2],
            "num_experts": 32,
            "k": 4,
            "moe_i": 32,
            "shared_i": 32,
            "vocab": 128,
            "head_dim": 64,
            "partial_rotary_factor": 1.0,
            "k_heads": 4,
            "v_heads": 8,
            "kv_dim": 32,
            "ple_embed_dim": 64,
            "heads_per_ngram": 8,
            "split_ngram_parts": 1,
        },
        seed=2026,
    )
    ex = Export(root)
    try:
        tokens = [1, 5, 6, 7, 2, 8, 9, 10] * 4 + [11, 12]  # 32 prefill + 2 decode (with EOS resets)
        model = qwen4_moe.Qwen4Moe(ex, device, max_seq=64, layers=[0, 1, 2], head=True)
        res = check_layers(model, tokens, prefill_n=32, layers=[0, 1, 2], log=print)
        for key, (r, _) in res.items():
            assert r >= 0.99, f"{key}: PCC {r:.6f} < 0.99"

        # Whole-model prefill + decode runs end-to-end without error and produces valid token ids.
        t0 = model.prefill(tokens[:32])
        t1 = model.decode(tokens[32], 32)
        assert 0 <= t0 < 128 and 0 <= t1 < 128
        assert pcc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0])) > 0.9999
    finally:
        ex.close()
