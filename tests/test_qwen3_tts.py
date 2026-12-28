# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Speech manifests, processor turns, frame scheduling, sampled ranks and WAV I/O on the host."""

import hashlib
import json
import struct
import sys
import wave
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from tensix_runner.export import Export, ExportError
from tensix_runner.models import FAMILIES, load
from tensix_runner.models import qwen3_tts as speech
from tensix_runner.models import speech_audio as audio
from tensix_runner.models.qwen3 import Config
from tensix_runner.speech_export import DECODER, HEAD, PREDICTOR, PROJECTIONS, TALKER, unpack
from tensix_runner.speech_pcc import compare_waveform

VOICES = [
    ("0b6", "custom_voice"),
    ("1b7", "custom_voice"),
    ("1b7", "voice_design"),
    ("0b6", "base"),
    ("1b7", "base"),
]


def config(size="0b6", voice="custom_voice"):
    return {
        "model_type": "qwen3_tts",
        "tokenizer_type": "qwen3_tts_tokenizer_12hz",
        "tts_model_size": size,
        "tts_model_type": voice,
        "tts_pad_token_id": 151671,
        "tts_bos_token_id": 151672,
        "tts_eos_token_id": 151673,
        "talker_config": {
            "num_hidden_layers": 1,
            "hidden_size": 32 if size == "0b6" else 64,
            "num_code_groups": 16,
            "code_predictor_config": {
                "num_hidden_layers": 1,
                "hidden_size": 32,
                "num_code_groups": 16,
            },
            "codec_think_id": 2154,
            "codec_nothink_id": 2155,
            "codec_think_bos_id": 2156,
            "codec_think_eos_id": 2157,
            "codec_pad_id": 2148,
            "codec_bos_id": 2149,
            "codec_eos_token_id": 2150,
            "spk_id": {"ryan": 3061, "eric": 2875, "dylan": 2878},
            "spk_is_dialect": {"ryan": False, "eric": "sichuan", "dylan": "beijing"},
            "codec_language_id": {
                "english": 2050,
                "chinese": 2055,
                "beijing": 2074,
                "sichuan": 2062,
            },
        },
    }


def fixture_export(root, size, voice, fmt):
    cfg = config(size, voice)
    pred = {f"{PREDICTOR}layers.0.{p}.weight": {"format": "bfp8"} for p in PROJECTIONS}
    glob = {f"talker.text_projection.linear_fc{i}.weight" for i in (1, 2)}
    glob.update(f"talker.code_predictor.lm_head.{i}.weight" for i in range(15))
    if size == "1b7":
        glob.add("talker.code_predictor.small_to_mtp_projection.weight")

    def write(path, cfg, prefix, fmt, extra, glob, head):
        path.mkdir(exist_ok=True)
        layers = {"0": {p: {"format": fmt, "online": False} for p in PROJECTIONS}}
        man = {
            "layer_prefix": prefix + "layers.",
            "variant": precision,
            "default_format": "bf16",
            "layers": layers,
            "extra": extra,
            "global_linears": {k: {"format": "bf16"} for k in glob},
        }
        if head:
            man.update(lm_head_tensor=HEAD, lm_head="bf16")
        names = {f"{prefix}layers.0.{p}.weight" for p in PROJECTIONS} | set(extra) | set(glob)
        if head:
            names.add(HEAD)
        tensors = {
            k: torch.full((32, 32), i % 4, dtype=torch.bfloat16)
            for i, k in enumerate(sorted(names))
        }
        save_file(tensors, path / "model.safetensors")
        (path / "quant4.json").write_text(json.dumps(man))
        (path / "config.json").write_text(json.dumps(cfg))

    precision = fmt
    write(root, cfg, TALKER, fmt, pred, glob, True)
    write(
        root / "speech_tokenizer",
        {"model_type": "qwen3_tts_tokenizer_12hz", "decoder_config": {"num_hidden_layers": 1}},
        DECODER,
        "bfp8",
        {},
        {"decoder.pre_transformer.input_proj.weight", "decoder.pre_transformer.output_proj.weight"},
        False,
    )


@pytest.mark.parametrize("size,voice", VOICES)
@pytest.mark.parametrize("fmt", ["bfp4", "bfp8"])
def test_indices(tmp_path, size, voice, fmt):
    fixture_export(tmp_path, size, voice, fmt)
    ex = Export(tmp_path)
    assert FAMILIES[ex.model_type] == "qwen3_tts" and ex.head_name == HEAD
    assert ex.tensor_formats[ex.name(0, PROJECTIONS[0])] == fmt
    assert ex.tensor_formats[f"{PREDICTOR}layers.0.{PROJECTIONS[0]}.weight"] == "bfp8"
    assert ex.codec.tensor_formats[ex.codec.name(0, PROJECTIONS[-1])] == "bfp8"
    assert ("talker.code_predictor.small_to_mtp_projection.weight" in ex.weight_map) == (
        size == "1b7"
    )
    with pytest.raises(NotImplementedError, match="speak"):
        load(ex, None)
    ex.close()


@pytest.mark.parametrize(
    "damage", ["prefix", "group", "extra", "global", "online", "conflict", "head"]
)
def test_bad_declarations(tmp_path, damage):
    fixture_export(tmp_path, "1b7", "base", "bfp4")
    path = tmp_path / "quant4.json"
    man = json.loads(path.read_bytes())
    if damage == "prefix":
        man["layer_prefix"] = PREDICTOR + "layers."
    if damage == "group":
        del man["layers"]["0"][PROJECTIONS[0]]
    if damage == "extra":
        man["extra"].popitem()
    if damage == "global":
        man["global_linears"].popitem()
    if damage == "online":
        man["layers"]["0"][PROJECTIONS[-1]]["online"] = True
    if damage == "conflict":
        k = next(iter(man["extra"]))
        man["global_linears"][k] = {"format": "bf16"}
    if damage == "head":
        man["lm_head_tensor"] = "missing"
    path.write_text(json.dumps(man))
    with pytest.raises(NotImplementedError if damage == "online" else ExportError):
        Export(tmp_path)


@pytest.mark.parametrize("fmt,bits", [("bfp4", 3), ("bfp8", 7)])
def test_packed_faces_and_hash(fmt, bits):
    size = 576 if bits == 3 else 1088
    t = torch.zeros(1, size, dtype=torch.uint8)
    t[0, :64] = 127
    # Face-row zero of the top right face is stored at output channels 16..31 of input row zero.
    t[0, 64 + (128 if bits == 3 else 256)] = 1
    w = torch.zeros(32, 32, dtype=torch.bfloat16)
    w[16, 0] = 2 ** (1 - bits)
    record = {
        "format": fmt,
        "orientation": "transposed",
        "stored_shape": [32, 32],
        "packed_shape": [32, 32],
        "tiles": [1, 1],
        "bytes": size,
        "bf16_sha256": hashlib.sha256(w.view(torch.uint8).numpy()).hexdigest(),
    }
    assert torch.equal(unpack("weight", t, record), w)
    t[0, -1] = 17
    with pytest.raises(ExportError, match="bf16_sha256"):
        unpack("weight", t, record)


def test_packed_speech_export_checks_both_indices(tmp_path):
    fixture_export(tmp_path, "1b7", "base", "bfp4")
    ex = Export(tmp_path)
    zero = torch.zeros(32, 32, dtype=torch.bfloat16)
    digest = hashlib.sha256(zero.view(torch.uint8).numpy()).hexdigest()
    for part in (ex, ex.codec):
        shard = part.root / "model.safetensors"
        tensors = load_file(shard)
        records = {}
        for name, fmt in part.tensor_formats.items():
            if fmt == "bf16":
                continue
            size = 576 if fmt == "bfp4" else 1088
            tensors[name] = torch.zeros((1, size), dtype=torch.uint8)
            records[name] = {
                "format": fmt,
                "orientation": "transposed",
                "stored_shape": [32, 32],
                "packed_shape": [32, 32],
                "tiles": [1, 1],
                "bytes": size,
                "bf16_sha256": digest,
            }
        save_file(tensors, shard)
        (part.root / "tensix_pack.json").write_text(
            json.dumps(
                {
                    "format": "tensix-bfp-tiles",
                    "format_version": 1,
                    "tile": [32, 32],
                    "face": [16, 16],
                    "tensors": records,
                }
            )
        )
    ex.close()
    packed = Export(tmp_path)
    for part in (packed, packed.codec):
        assert all(torch.equal(part.get(name), zero) for name in part.records)
    packed.close()
    path = tmp_path / "speech_tokenizer" / "tensix_pack.json"
    meta = json.loads(path.read_bytes())
    name = next(iter(meta["tensors"]))
    meta["tensors"][name]["bf16_sha256"] = "0" * 64
    path.write_text(json.dumps(meta))
    with pytest.raises(ExportError, match="bf16_sha256"):
        Export(tmp_path).codec.get(name)
    meta["tensors"][name].pop("stored_shape")
    path.write_text(json.dumps(meta))
    with pytest.raises(ExportError, match="packed matrix record"):
        Export(tmp_path)
    path.unlink()
    with pytest.raises(ExportError, match="both levels"):
        Export(tmp_path)


class Tokenizer:
    def __init__(self):
        self.seen = []

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        self.seen.append(text)
        role = 77091 if text.startswith("<|im_start|>assistant") else 872
        words = text.split("\n", 1)[1].partition("<|im_end|>")[0].split()
        ids = [151644, role, 198, *range(100, 100 + len(words)), 151645, 198]
        if text.endswith("<|im_start|>assistant\n"):
            ids += [151644, 77091, 198]
        return SimpleNamespace(ids=ids)


@pytest.mark.parametrize("size,voice", VOICES)
def test_turns(size, voice):
    tok = Tokenizer()
    args = {"ref_audio": "a.wav", "ref_text": "a phrase"} if voice == "base" else {}
    if voice == "voice_design":
        args["instruct"] = "Read clearly."
    t = speech.turns(config(size, voice), tok, "Hello there.", **args)
    assert tok.seen[0] == "<|im_start|>assistant\nHello there.<|im_end|>\n<|im_start|>assistant\n"
    assert (t.header, t.content, t.codec_prefix) == (
        [151644, 77091, 198],
        [100, 101],
        [2155, 2156, 2157],
    )
    assert t.speaker == (3061 if voice == "custom_voice" else None)
    assert t.full == (voice != "base")
    if voice == "base":
        assert tok.seen[-1] == "<|im_start|>assistant\na phrase<|im_end|>\n"
    if voice == "voice_design":
        assert tok.seen[1] == "<|im_start|>user\nRead clearly.<|im_end|>\n"


@pytest.mark.parametrize(
    "speaker,lang,id",
    [("ErIc", "Auto", 2062), ("DYLAN", "Chinese", 2074), ("eric", "English", 2050)],
)
def test_dialect(speaker, lang, id):
    turn = speech.turns(config(), Tokenizer(), "word", speaker=speaker, language=lang)
    assert turn.codec_prefix == [2154, 2156, id, 2157]


@pytest.mark.parametrize(
    "voice,kwargs",
    [
        ("base", {"speaker": "ryan", "ref_audio": "a.wav"}),
        ("voice_design", {"speaker": "ryan"}),
        ("custom_voice", {"instruct": "soft"}),
        ("custom_voice", {"ref_audio": "a.wav"}),
        ("voice_design", {"ref_audio": "a.wav"}),
        ("custom_voice", {"speaker": "missing"}),
        ("custom_voice", {"language": "missing"}),
        ("base", {"ref_audio": "a.wav"}),
    ],
)
def test_condition_refusals(voice, kwargs):
    with pytest.raises((ValueError, NotImplementedError)):
        speech.turns(config("0b6", voice), Tokenizer(), "welcome", **kwargs)


@pytest.mark.parametrize(
    "component,key,value",
    [
        ("family", "tts_model_type", "other"),
        ("family", "tokenizer_type", "qwen3_tts_tokenizer_25hz"),
        ("talker", "model_type", "other"),
        ("talker", "rope_scaling", {"rope_type": "scaled"}),
        ("talker", "use_sliding_window", True),
        ("predictor", "num_code_groups", 8),
        ("predictor", "num_key_value_heads", 16),
        ("decoder", "sliding_window", 128),
        ("encoder", "num_quantizers", 8),
    ],
)
def test_topology_refusals(component, key, value):
    cfg = config("0b6", "base")
    talker = cfg["talker_config"]
    predictor = talker["code_predictor_config"]
    decoder = {"num_quantizers": 16, "num_semantic_quantizers": 1}
    encoder = {"num_quantizers": 32, "num_semantic_quantizers": 1, "num_hidden_layers": 8}
    for stack, heads, kv, dim, window in (
        (talker, 16, 8, 128, None),
        (predictor, 16, 8, 128, None),
        (decoder, 16, 16, 64, 72),
        (encoder, 8, 8, 64, 250),
    ):
        stack.update(
            num_attention_heads=heads,
            num_key_value_heads=kv,
            head_dim=dim,
            sliding_window=window,
            hidden_act="gelu" if stack is encoder else "silu",
        )
    talker["model_type"] = "qwen3_tts_talker"
    predictor["model_type"] = "qwen3_tts_talker_code_predictor"
    talker["rope_scaling"] = {
        "rope_type": "default",
        "interleaved": True,
        "mrope_section": [24, 20, 20],
    }
    ex = SimpleNamespace(
        config=cfg,
        text_config=talker,
        codec=SimpleNamespace(text_config=decoder, config={"encoder_config": encoder}),
    )
    speech.validate_config(ex)
    parts = {
        "family": cfg,
        "talker": talker,
        "predictor": predictor,
        "decoder": decoder,
        "encoder": encoder,
    }
    parts[component][key] = value
    with pytest.raises(NotImplementedError):
        speech.validate_config(ex)


@pytest.mark.parametrize(
    "hidden,layers,intermediate", [(1024, 28, 3072), (2048, 28, 6144)], ids=["0b6", "1b7"]
)
def test_talker_rope_of_the_published_configurations(hidden, layers, intermediate):
    """The three-axis keys pass the speech check and don't reach the text families' strict one."""
    rope = {
        "interleaved": True,
        "mrope_section": [24, 20, 20],
        "rope_type": "default",
        "type": "default",
    }
    stack = {
        "hidden_size": hidden,
        "num_hidden_layers": layers,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": intermediate,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000,
        "vocab_size": 3072,
    }
    talker = {**stack, "rope_scaling": rope}
    got, plain = speech.stack_config(talker), Config(stack)
    assert vars(got) == vars(plain)
    assert (got.theta, got.vocab) == (1000000, 3072)
    assert talker["rope_scaling"] is rope and len(rope) == 4  # the export's own mapping stays
    assert speech.stack_config({**stack, "rope_scaling": None}).theta == 1000000
    with pytest.raises(NotImplementedError, match="interleaved"):
        Config(talker)
    with pytest.raises(NotImplementedError, match="unsupported rope_type"):
        speech.stack_config(
            {**stack, "rope_scaling": {**rope, "rope_type": "dynamic", "type": "dynamic"}}
        )


@pytest.fixture
def tt(monkeypatch):
    """Torch stand-in for elementwise operations, indexing and time concatenation."""
    t = SimpleNamespace(
        float32=torch.float32,
        int32=torch.int32,
        uint32=torch.int32,
        int64=torch.int64,
        TILE_LAYOUT=None,
        ROW_MAJOR_LAYOUT=None,
        to_layout=lambda x, layout: x,
        reshape=torch.reshape,
        expand=lambda x, shape: x.expand(shape),
        arange=torch.arange,
        typecast=lambda x, d: x.to(d),
        zeros_like=torch.zeros_like,
        eq=torch.eq,
        ne=torch.ne,
        lt=torch.lt,
        ge=torch.ge,
        gt=torch.gt,
        where=torch.where,
        maximum=torch.maximum,
        sort=torch.sort,
        softmax=torch.softmax,
        cumsum=torch.cumsum,
        gather=lambda x, d, idx: torch.gather(x, d, idx.long()),
        argmax=torch.argmax,
        logical_or=torch.logical_or,
        to_torch=lambda x: x,
        concat=lambda xs, dim: torch.cat(list(xs), dim=dim),
        slice=lambda x, a, b: x[tuple(slice(s, e) for s, e in zip(a, b, strict=True))],
    )
    monkeypatch.setitem(sys.modules, "ttnn", t)
    return t


@pytest.mark.parametrize("row_major", [False, True])
def test_device_inputs_specify_dram_and_layout(tt, row_major):
    tt.ROW_MAJOR_LAYOUT, tt.TILE_LAYOUT, tt.DRAM_MEMORY_CONFIG = object(), object(), object()

    def transfer(value, *, device, dtype, layout, memory_config):
        assert device == "chip" and dtype == tt.float32
        assert layout is (tt.ROW_MAJOR_LAYOUT if row_major else tt.TILE_LAYOUT)
        assert memory_config is tt.DRAM_MEMORY_CONFIG
        return value

    tt.as_tensor = transfer
    scores = torch.zeros(1, 1, 1, 2048)
    assert speech.data_tensor("chip", scores, row_major=row_major, dtype=tt.float32) is scores


def test_lookup_preserves_normalized_codebook_precision(tt):
    table = (torch.arange(35).reshape(7, 5) + 0.03125) / 37
    ids = torch.tensor([5, 1, 5], dtype=torch.int32)
    assert torch.equal(speech.lookup(table, ids).reshape(3, 5), table[ids])


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_frame_sum_rounds_after_all_sixteen_embeddings(tt, monkeypatch, dtype):
    gen = object.__new__(speech.Generator)
    gen.talker = SimpleNamespace(activation_dtype=dtype)
    gen.codec = torch.ones(1, 1, 1, 1, dtype=torch.bfloat16)
    gen.tables = [gen.codec * (2**-10)] * 15
    monkeypatch.setattr(speech, "lookup", lambda table, ids: table)
    got = gen.frame_rows(torch.zeros(1, 1, 1, 16))
    assert got.dtype == dtype and got.item() == torch.tensor(1 + 15 * 2**-10, dtype=dtype).item()


def test_predictor_retains_roundoff_at_the_native_attention_boundary(tt):
    tt.bfloat16 = torch.bfloat16
    layer = object.__new__(speech.GenerationLayer)
    layer.key_remainder = object()
    values = torch.tensor([1 + 2**-10, -2 - 2**-9, 2**-16])
    high, low = layer._split_row(values)
    assert not torch.equal(high.float(), values)
    assert torch.equal(high.float() + low.float(), values)
    layer.key_remainder = None
    assert layer._split_row(values)[1] is None


def test_short_predictor_corrects_native_probabilities_with_the_same_causal_mask(tt, monkeypatch):
    tt.bfloat16 = torch.bfloat16
    tt.transpose, tt.le, tt.repeat_interleave = torch.transpose, torch.le, torch.repeat_interleave
    tt.DRAM_MEMORY_CONFIG = None
    tt.to_memory_config = lambda x, mc: x
    tt.softmax = lambda x, dim, compute_kernel_config: x.softmax(dim)
    monkeypatch.setattr(speech.ops, "compute_config", lambda *args, **kwargs: None)

    def matmul(a, b, *, transpose_b, dtype, compute_kernel_config):
        return a.to(dtype) @ (b.transpose(-2, -1) if transpose_b else b).to(dtype)

    tt.matmul = matmul
    cfg = SimpleNamespace(heads=4, kv_heads=2, head_dim=32)
    rule = speech.PredictorProbabilities("cpu", cfg)
    identity = torch.eye(32, dtype=torch.bfloat16).expand(1, 2, 32, 32)
    assert torch.equal(rule.basis, identity)
    rng = torch.Generator().manual_seed(7)
    q = speech.split_bf16(torch.randn(1, 4, 32, 32, generator=rng))
    k = speech.split_bf16(torch.randn(1, 2, 32, 32, generator=rng))
    v = speech.split_bf16(torch.randn(1, 2, 32, 32, generator=rng))

    def joined(pair):
        return pair[0].float() + pair[1].float()

    def scores(query, key):
        dots = (query @ key.repeat_interleave(2, dim=1).transpose(-2, -1)) * rule.scale
        return dots.masked_fill(~rule.causal, float("-inf"))

    wanted = scores(joined(q), joined(k)).softmax(-1) @ joined(v).repeat_interleave(2, dim=1)
    native = scores(q[0].float(), k[0].float()) + 0.1 * (torch.arange(32) % 2)
    measured = native.softmax(-1).bfloat16()
    base = measured.float() @ v[0].float().repeat_interleave(2, dim=1)
    assert not torch.allclose(base, wanted, atol=1e-3)
    got = rule.refine(q, k, v, base, measured)
    torch.testing.assert_close(got, wanted)
    pos = 5

    def token(x):
        return x[:, :, pos : pos + 1].transpose(1, 2)

    got = rule.refine(tuple(map(token, q)), k, v, token(base), token(measured), torch.tensor([pos]))
    torch.testing.assert_close(got, token(wanted))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_codec_heads_keep_close_greedy_logits_distinct(tt, monkeypatch, dtype):
    tt.bfloat16 = torch.bfloat16
    weight = torch.tensor([[1, 0], [1, 2**-10]], dtype=torch.bfloat16)
    ex = SimpleNamespace(get=lambda key: weight, tensor_formats={}, weight_map={})
    monkeypatch.setattr(speech.ops, "matrix", lambda dev, w, fmt, kernel: w.T)
    monkeypatch.setattr(speech.ops, "compute_config", lambda *a, **kw: object())

    def linear(x, w, *, dtype, compute_kernel_config):
        return (x.bfloat16().float() @ w.float()).to(dtype)

    tt.linear = linear
    x = torch.tensor([1 + 2**-12, 1], dtype=dtype)
    scores = speech.Linear(ex, "chip", "talker.codec_head", logits=True)(x)
    assert torch.equal(scores, x.float() @ weight.float().T)
    assert scores.bfloat16().argmax() == 0
    assert scores.dtype == torch.float32 and scores.argmax() == 1


def settings():
    return {
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 1.0,
        "do_sample": True,
        "subtalker_temperature": 0.9,
        "subtalker_top_k": 50,
        "subtalker_top_p": 1.0,
        "subtalker_dosample": True,
        "repetition_penalty": 1.05,
    }


def test_sampler_ranks_filter_ties_and_seed(tt):
    config = settings()
    s = speech.Sampler("cpu", config, seed=13)
    logits = torch.full((1, 1, 1, 2048), float("-inf"))
    logits[:, :, :, :50] = 0.0
    assert s.pick(logits, draw=0.99).item() == 49
    logits[0, 0, 0, 50] = 0.0
    assert s.pick(logits, draw=0.9999).item() == 50
    config["subtalker_top_p"] = 0.5
    assert 24 <= s.pick(logits, draw=0.999).item() <= 25
    seeds = []

    def rand(shape, device, dtype, seed):
        seeds.append(seed)
        return torch.full(shape, 0.1, dtype=dtype)

    tt.rand = rand
    s.pick(logits)
    s.pick(logits)
    assert seeds == [14, 15]
    s.greedy = True
    first = torch.full((1, 1, 1, 3072), -10.0)
    first[0, 0, 0, [7, 8, 2150, 2999]] = torch.tensor([1.0, 1.0, 5.0, 10.0])
    assert s.pick(first, step=0).item() == 7
    s.remember(torch.tensor(7))
    s.remember(torch.tensor(7))
    assert s.pick(first, step=1).item() == 8
    assert s.pick(first, step=2).item() == 2150


def test_prompt_streams(tt, monkeypatch):
    def embeddings(ids):
        return torch.tensor(ids).reshape(1, 1, -1, 1)

    def codec(ids):
        return embeddings(ids) * 10000

    gen = object.__new__(speech.Generator)
    gen.ex = SimpleNamespace(config=config())
    gen.tc = gen.ex.config["talker_config"]
    gen.codec_rows, gen.text_rows = codec, embeddings
    for mode in (True, False):
        turn = speech.turns(config(), Tokenizer(), "one two", full=mode)
        x, tail, pad = gen.build_prompt(turn)
        assert x.shape[2] == speech.prompt_length(turn)
        if mode:
            assert tail is None and x[0, 0, -1].item() == 2149 * 10000 + 151671
            assert x[0, 0, -2].item() == 2148 * 10000 + 151673
        else:
            assert x[0, 0, -1].item() == 2149 * 10000 + 100
            assert tail.flatten().tolist() == [101, 151673] and pad.item() == 151671
    codes = embeddings([14, 15])
    gen.frame_rows = lambda frames: frames
    for mode in (True, False):
        turn = speech.turns(
            config("0b6", "base"),
            Tokenizer(),
            "one two",
            full=mode,
            ref_audio="r.wav",
            ref_text="three four",
        )
        x, tail, _ = gen.build_prompt(turn, embeddings([123]), codes)
        assert x.shape[2] == speech.prompt_length(turn, 2, speaker_vector=True)
        assert (tail is None) == mode
        if not mode:
            assert tail.flatten().tolist() == [101, 151673]


@pytest.mark.parametrize(
    "picks,cap,nframes",
    [([2150], 5, 0), ([8, 2150], 5, 1), ([9, 4, 7], 3, 2), ([9], 1, 0), (range(66), 66, 65)],
)
def test_frame_cap_and_stop(tt, picks, cap, nframes):
    gen = object.__new__(speech.Generator)
    row = torch.ones((1, 1, 1, 1))
    gen.build_prompt = lambda *_: (row, None, row)
    gen.talker = SimpleNamespace(
        max_seq=speech.tile(cap), prompt=lambda x: x, step=lambda x, pos: x
    )
    gen.head = lambda h: h
    gen.sampler = SimpleNamespace(
        pick=lambda logits, step: torch.tensor(picks[step]).reshape_as(row), remember=lambda _: None
    )
    gen.tc = {"codec_eos_token_id": 2150}
    completed = []

    def frame(hidden, first):
        completed.append(first.item())
        return first.expand(1, 1, 1, 16), row

    gen.residuals = frame
    frames = gen.generate(None, cap)
    assert len(completed) == nframes
    assert frames is None if not nframes else frames.shape == (1, 1, nframes, 16)
    if nframes:
        assert frames[0, 0, :, 0].tolist() == list(picks[:nframes])


def test_wav_and_chunks(tmp_path):
    out = tmp_path / "voice.wav"
    pcm = struct.pack("<hhh", -32768, 0, 32767)
    audio.write_wav(out, pcm)
    with wave.open(str(out), "rb") as wav:
        assert (wav.getparams()[:4], wav.readframes(3)) == ((1, 2, 24000, 3), pcm)
    assert audio.read_wav(out).tolist() == [-32768, 0, 32767]
    assert list(audio.chunks(300)) == [(0, 300, 0)]
    assert list(audio.chunks(301)) == [(0, 300, 0), (275, 301, 25)]
    assert audio.causal_padding(11, 8, 4, 1) == (4, 1)
    raw = bytearray(out.read_bytes())
    raw[24:28] = struct.pack("<I", 16000)
    out.write_bytes(raw)
    with pytest.raises(NotImplementedError):
        audio.read_wav(out)


def test_predictor_resets_and_adapts_every_input(tt, monkeypatch):
    gen = object.__new__(speech.Generator)
    gen.talker = SimpleNamespace(activation_dtype=torch.float32)
    hidden = torch.full((1, 1, 1, 2), 3.0)
    gen.codec = 10
    gen.tables = list(range(11, 26))
    monkeypatch.setattr(speech, "lookup", lambda table, ids: hidden * 0 + table + ids)
    seen = []
    gen.adapter = lambda x: x[..., :1] * 2

    def prompt(prefix):
        seen.append(("prompt", prefix.flatten().tolist()))
        return prefix

    def step(x, pos):
        seen.append((pos, x.item()))
        return x

    gen.predictor = SimpleNamespace(prompt=prompt, step=step)
    gen.kernel_heads = []
    gen.heads = [lambda y, j=j: torch.full_like(y, j + 1) for j in range(15)]
    gen.sampler = SimpleNamespace(pick=lambda h: h)
    for _ in range(2):
        codes, frame = gen.residuals(hidden, torch.zeros(1, 1, 1, 1))
        assert codes.flatten().tolist() == list(range(16))
        assert (
            frame.flatten().tolist()
            == [10 + sum(i + j for i, j in zip(range(11, 26), range(1, 16)))] * 2
        )
    assert seen[:15] == seen[15:]
    assert seen[0] == ("prompt", [6.0, 20.0])
    assert [p for p, _ in seen[1:15]] == list(range(2, 16))


def test_transpose_impulse_and_causal_taps(tt, monkeypatch):
    from torch.nn import functional as F

    tt.from_torch = lambda x: x
    tt.bfloat16 = torch.bfloat16
    tt.DRAM_MEMORY_CONFIG = None
    tt.to_memory_config = lambda y, mc: y

    tt.Conv2dConfig = lambda **kw: SimpleNamespace(**kw)

    def conv1d(**kw):
        # the sliding-window configuration goes to DRAM: in L1_SMALL it filled up across utterance lengths
        assert kw["conv_config"].config_tensors_in_dram
        x = kw["input_tensor"][0].transpose(1, 2)
        if kw["padding"]:
            x = F.pad(x, kw["padding"])
        result = F.conv1d(x, kw["weight_tensor"], stride=kw["stride"], dilation=kw["dilation"])
        return result.transpose(1, 2)[None]

    def transpose(**kw):
        assert kw["mirror_kernel"] and kw["conv_config"].config_tensors_in_dram
        x = kw["input_tensor"][0].transpose(1, 2)
        y = F.conv_transpose1d(x, kw["weight_tensor"].squeeze(2), stride=kw["stride"][1])
        return y.transpose(1, 2)[None]

    tt.conv1d, tt.conv_transpose2d = conv1d, transpose
    monkeypatch.setattr(audio.ops, "compute_config", lambda *a, **kw: None)
    weight = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
    ex = SimpleNamespace(weight_map={"x.weight": "s"}, get=lambda k: weight)
    conv = audio.AudioWeights(ex, "cpu")
    x = torch.tensor([1.0, 0.0, 0.0, 0.0]).reshape(1, 1, -1, 1)
    assert conv.conv(x, "x", stride=2, transpose=True).flatten().tolist() == [
        1,
        2,
        3,
        4,
        0,
        0,
        0,
        0,
    ]
    assert conv.conv(x, "x").flatten().tolist() == [4, 3, 2, 1]
    samples = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 1, 3, 1)
    assert conv.conv(samples, "x", stride=2, padding="replicate").flatten().tolist() == [14, 26]


def test_vocoder_accepts_native_shape_without_slicing():
    ttnn = pytest.importorskip("ttnn")
    codes = SimpleNamespace(shape=ttnn.Shape([1, 1, 0, 16]))
    decoder = object.__new__(audio.Vocoder)
    assert list(decoder.waveforms(codes)) == []


def test_ref_samples_and_incomplete_frames(tt):
    decoder = object.__new__(audio.Vocoder)
    tt.max = torch.max
    tt.sum = torch.sum
    tt.uint32 = torch.int32
    decoder.chunk = lambda x: x[:, :, :, :1].repeat_interleave(1920, dim=2)
    codes = torch.tensor([1, 2, 3, -1]).reshape(1, 1, 4, 1).expand(1, 1, 4, 16).clone()
    got = decoder.decode(codes, drop=1).flatten()
    assert len(got) == 3840 and got[0] == 2 and got[1920] == 3
    assert torch.equal(got, decoder.decode(codes.squeeze(0), drop=1).flatten())
    codes[0, 0, 3, 0] = -2
    with pytest.raises(ValueError, match="codec ID"):
        decoder.decode(codes, drop=4)
    codes[0, 0, 3, 0] = -1
    codes[0, 0, 2, 14] = 2048
    with pytest.raises(ValueError, match="codec ID"):
        decoder.decode(codes)
    codes[0, 0, 1, 0] = -1
    with pytest.raises(ValueError, match="padding"):
        decoder.decode(codes)


def test_pcm_saturates_and_rounds_ties_to_even(tt):
    tt.clamp, tt.round = torch.clamp, torch.round
    samples = torch.tensor([-2, -1, -2.5 / 32768, -1.5 / 32768, 0.5 / 32768, 1.5 / 32768, 1, 2])
    assert struct.unpack("<8h", audio.pcm_bytes(samples)) == (
        -32768,
        -32768,
        -2,
        -2,
        0,
        2,
        32767,
        32767,
    )


def test_greedy_waveform_checks_the_aligned_pcm_samples():
    reference = torch.tensor([-1.0, 0.12501, 0.0, 0.75, -0.25])
    pcm = (reference * 32768).round().clamp(-32768, 32767) / 32768
    assert compare_waveform(pcm, reference, "aligned", 0.99)
    for bad in (pcm[:-1], pcm.roll(1), pcm + 2, pcm * float("nan")):
        assert not compare_waveform(bad, reference, "misaligned or invalid", 0.99)


def test_pcm_float_and_saturation(tt, tmp_path):
    tt.clamp = torch.clamp
    tt.round = torch.round
    values = torch.tensor([-2.0, -1.0, -0.5 / 32768, 1.5 / 32768, 1.0, 2.0])
    assert struct.unpack("<6h", audio.pcm_bytes(values)) == (-32768, -32768, 0, 2, 32767, 32767)
    body = struct.pack("<2f", -0.25, 0.75)
    meta = struct.pack("<HHIIHH", 3, 1, 24000, 96000, 4, 32)
    payload = (
        b"WAVEfmt " + struct.pack("<I", 16) + meta + b"data" + struct.pack("<I", len(body)) + body
    )
    path = tmp_path / "ref.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(payload)) + payload)
    assert audio.read_wav(path).tolist() == [-0.25, 0.75]
