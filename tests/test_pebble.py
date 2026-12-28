# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pebble's reference runs the checkpoint's source, substituting only Mamba2 on CPU."""

import json
import math
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import generate, pcc
from tensix_runner.bfp import bfp
from tensix_runner.export import Export
from tensix_runner.models import load
from tensix_runner.models.pebble_pcc import upstream

SIZES = ("10M", "25M")
NAMES = ("Pebble-10M", "Pebble-10M-Chat", "Pebble-25M", "Pebble-25M-Chat")
LENGTHS = (1, 31, 32, 33, 511)


def _json(root, filename):
    return json.loads((root / filename).read_text())


@pytest.fixture(scope="module")
def source_dirs():
    path = os.environ.get("PEBBLE_DIR") or os.environ.get("TENSIX_RUNNER_EXPORT")
    if not path:
        pytest.skip("set PEBBLE_DIR or TENSIX_RUNNER_EXPORT to the local Pebble files")
    root = Path(path).expanduser()
    found = {}
    for candidate in (root, *root.glob("bfp*-packed"), *root.glob("Pebble-*/bfp*-packed")):
        if not (candidate / "modeling_pebble.py").is_file():
            continue
        cfg = _json(candidate, "config.json")
        if cfg["model_type"] not in ("pebble_10m", "pebble_25m"):
            continue
        manifest = candidate / "quant4.json"
        metadata = _json(candidate, manifest.name) if manifest.is_file() else {}
        name = metadata.get("model", cfg["model_type"]).rsplit("/", 1)[-1]
        found[name, metadata.get("variant")] = candidate
    if not found:
        if os.environ.get("PEBBLE_DIR"):
            pytest.fail(f"no Pebble modeling_pebble.py and config.json under {root}")
        pytest.skip("TENSIX_RUNNER_EXPORT does not select Pebble")
    return found


def _source_for_size(source_dirs, size):
    for path in source_dirs.values():
        if _json(path, "config.json")["model_type"] == f"pebble_{size.lower()}":
            return path
    pytest.skip(f"no Pebble-{size} source files selected")


@pytest.fixture(scope="module", params=SIZES)
def source_case(source_dirs, request):
    pytest.importorskip("transformers")
    return _source_for_size(source_dirs, request.param)


def _random_state(model):
    """Use upstream's parameters and make all residual, convolution and gate terms visible."""
    rng = torch.Generator().manual_seed(408)
    state, formats = {}, {}
    for name, param in model.state_dict().items():
        if name == "lm_head.weight":
            continue  # the synthetic export omits the alias, as one of the chat exports does
        t = torch.randn(param.shape, generator=rng)
        if name == "wte.weight":
            t *= 0.16
        elif name.endswith(("ln.weight", "ln1.weight", "ln2.weight", "lnf.weight", "norm.weight")):
            t = 1 + 0.15 * t
        elif name.endswith("A_log"):
            t *= 0.4
        elif name.endswith("dt_bias"):
            t = -0.65 + 0.8 * t
        elif name.endswith(".D"):
            t = 1 + 0.4 * t
        elif name.endswith("conv1d.weight"):
            t *= 0.6
        elif name.endswith("conv1d.bias"):
            t *= 0.25
        elif param.ndim == 2:
            t *= (1.35 if name.endswith(("wo.weight", "fc2.weight")) else 0.9) / math.sqrt(
                t.shape[1]
            )
            if not name.endswith("mixer.in_proj.weight"):
                fmt = "bfp4" if name.endswith(("fc1.weight", "mixer.out_proj.weight")) else "bfp8"
                t = bfp(t.T.contiguous(), 3 if fmt == "bfp4" else 7).T.contiguous().bfloat16()
                formats[name] = fmt
        state[name] = t.contiguous()
    return state, formats


@pytest.fixture(scope="module")
def case(tmp_path_factory, source_case):
    from safetensors.torch import save_file

    root = tmp_path_factory.mktemp("pebble")
    for name in ("modeling_pebble.py", "configuration_pebble.py", "tokenizer_config.json"):
        shutil.copyfile(source_case / name, root / name)
    cfg = _json(source_case, "config.json")
    cfg.update(num_hidden_layers=4, vocab_size=128, tie_word_embeddings=True)
    source = upstream(root)
    with torch.device("meta"):
        native = source.PebbleForCausalLM(source.PebbleConfig(**cfg))
    weights, formats = _random_state(native)
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "quant4.json").write_text(json.dumps({"formats": formats}))
    save_file(weights, root / "model.safetensors")
    export = Export(root)
    try:
        yield export
    finally:
        export.close()


@pytest.mark.parametrize(
    "key, value, name",
    [
        ("block_pattern", "aaaa|aaaa", "block_pattern"),
        ("hybrid_ratio", "1:1", "hybrid_ratio"),
        ("rope_scaling", {"factor": 2}, "rope_scaling"),
        ("attention", {"is_causal": False}, "attention.is_causal"),
        ("attention", {"sliding_window": 32}, "attention.sliding_window"),
        ("mamba2", {"ngroups": 2}, "mamba2.ngroups"),
        ("mamba2", {"norm_before_gate": True}, "mamba2.norm_before_gate"),
        ("mamba2", {"d_conv": 5}, "mamba2.d_conv"),
        ("mamba2", {"headdim": 100}, "mamba2.headdim"),
        (
            "auto_map",
            {"AutoModelForCausalLM": "modeling_other.Model"},
            "auto_map.AutoModelForCausalLM",
        ),
    ],
)
def test_rejects_math_changes_before_weights(tmp_path, monkeypatch, key, value, name):
    cfg = {
        "model_type": "pebble_10m",
        "hidden_size": 384,
        "intermediate_size": 1536,
        "num_hidden_layers": 8,
        "num_attention_heads": 6,
        "max_position_embeddings": 512,
        "vocab_size": 2048,
    }
    cfg[key] = value
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    (tmp_path / "model.safetensors").touch()
    monkeypatch.setattr(Export, "_open_shard", lambda *args: pytest.fail("opened a weight shard"))
    with pytest.raises(NotImplementedError, match=name.replace(".", r"\.")):
        Export(tmp_path)


@pytest.mark.export
def test_run_refuses_long_prompt_before_device_load(case, monkeypatch):
    from tensix_runner import cli

    maximum = case.pebble.max_positions
    monkeypatch.setattr(generate, "tokenizer", lambda *args: None)
    monkeypatch.setattr(cli, "_text_prompt", lambda *args: [1] * (maximum + 1))
    monkeypatch.setattr(cli, "_open_model", lambda *args: pytest.fail("loaded model weights"))
    with pytest.raises(NotImplementedError, match=f"max_position_embeddings={maximum}"):
        cli.main(["run", str(case.root), "prompt", "--raw", "--max-new", "1"])


@pytest.mark.export
@pytest.mark.parametrize("name", NAMES)
def test_prompt_and_stops_from_the_export(source_dirs, name):
    root = next((path for (model, _), path in source_dirs.items() if model == name), None)
    if root is None:
        pytest.skip(f"no {name} tokenizer files selected")
    config = _json(root, "config.json")
    export = SimpleNamespace(
        root=root,
        model_type=config["model_type"],
        text_config=config,
        config=config,
        manifest=_json(root, "quant4.json"),
    )
    tok = generate.tokenizer(export)
    assert generate.stop_ids(export, tok) == generate.stop_ids(export) == {0}
    assert tok.id_to_token(0) == "<|eos|>"
    assert generate.template_bos(export, tok) == []
    messages = [{"role": "user", "content": "hello"}]
    if name.endswith("-Chat"):
        want = "hello" if name == "Pebble-10M-Chat" else "User: hello\nAssistant: "
        assert generate.chat_prompt(export, messages) == want
        with pytest.raises(ValueError, match="one user message"):
            generate.chat_prompt(export, messages + [{"role": "assistant", "content": "hi"}])
    else:
        with pytest.raises(ValueError, match="no chat template"):
            generate.chat_prompt(export, messages)


def _hf_mamba(d_model, d_state, d_conv, expand, headdim, use_mem_eff_path):
    from transformers import Mamba2Config
    from transformers.models.mamba2.modeling_mamba2 import Mamba2Mixer

    cfg = Mamba2Config(
        hidden_size=d_model,
        state_size=d_state,
        conv_kernel=d_conv,
        expand=expand,
        head_dim=headdim,
        num_heads=d_model * expand // headdim,
        n_groups=1,
        num_hidden_layers=1,
    )
    mixer = Mamba2Mixer(cfg, layer_idx=0, initialize_mixer_weights=False)
    mixer.reference_config = cfg
    return mixer


@pytest.mark.export
@torch.inference_mode()
def test_float32_reference_matches_upstream_cpu_paths(case):
    """Run Pebble unchanged around both mixers and compare with Transformers' own CPU scan."""
    from transformers import DynamicCache

    ref = pcc._hf_model(case)
    imported = upstream(case.root, _hf_mamba)
    cfg = imported.PebbleConfig(**case.config)
    native = imported.PebbleForCausalLM(cfg).eval()
    native.load_state_dict(ref.state_dict())
    tokens = torch.randint(1, 128, (1, 34), generator=torch.Generator().manual_seed(739))
    for length in LENGTHS[:-1]:
        ids = tokens[:, :length]
        kwargs = {"labels": ids if length > 1 else None, "past_key_values": None}
        want, got = native(ids, **kwargs), ref(ids, **kwargs)
        torch.testing.assert_close(got.logits, want.logits, rtol=5e-4, atol=2e-5)
        if length > 1:
            torch.testing.assert_close(got.loss, want.loss)
    assert ref.prepare_inputs_for_generation(tokens, past_key_values=None)["input_ids"] is tokens

    mixer, stock = ref.blocks[0].mixer, native.blocks[0].mixer
    x = torch.randn(1, 512, cfg.hidden_size, generator=torch.Generator().manual_seed(42))
    for n in LENGTHS:
        cache = DynamicCache(config=stock.reference_config)
        want, _, _ = mixer.sequence(x[:, :n])
        got = stock(x[:, :n], cache=cache)
        torch.testing.assert_close(got, want, rtol=5e-4, atol=2e-5)
        got = stock(x[:, n : n + 1], cache=cache)
        want, state, history = mixer.sequence(x[:, : n + 1])
        torch.testing.assert_close(got, want[:, -1:], rtol=5e-4, atol=2e-5)
        torch.testing.assert_close(cache.get_recurrent_state(0), state, rtol=5e-4, atol=2e-5)
        torch.testing.assert_close(cache.get_conv_state(0)[..., -history.shape[-1] :], history)


@pytest.mark.device
@pytest.mark.export
@torch.inference_mode()
def test_reference_matches_pebbles_mamba_ssm(case):
    """Compare with the dependency Pebble imports, for both of its prefill paths and cached step."""
    if not torch.cuda.is_available():
        pytest.skip("mamba_ssm's kernels need CUDA")
    pytest.importorskip("mamba_ssm")
    from mamba_ssm.utils.generation import InferenceParams

    ref = pcc._hf_model(case)
    imported = upstream(case.root, mamba=None)
    native = imported.PebbleForCausalLM(imported.PebbleConfig(**case.config)).eval()
    native.load_state_dict(ref.state_dict())
    native = native.cuda()
    ids = torch.arange(1, 35)[None]
    expected = ref(ids).logits
    for fused in (True, False):
        for block in native.blocks[:3]:
            block.mixer.use_mem_eff_path = fused
        torch.testing.assert_close(native(ids.cuda()).logits.cpu(), expected, rtol=5e-4, atol=2e-5)

    stock, mixer = native.blocks[0].mixer, ref.blocks[0].mixer
    stock.layer_idx = 0
    x = ref.blocks[0].ln(ref.wte(ids))
    cache = InferenceParams(max_seqlen=34, max_batch_size=1)
    prompt = stock(x[:, :33].cuda(), inference_params=cache)
    cache.seqlen_offset = 33
    decoded = stock(x[:, 33:].cuda(), inference_params=cache)
    torch.testing.assert_close(
        torch.cat((prompt, decoded), dim=1).cpu(), mixer(x), rtol=5e-4, atol=2e-5
    )


@pytest.mark.export
@torch.inference_mode()
def test_the_bar_notices_a_wrong_decoder(case, monkeypatch):
    ref = pcc._hf_model(case)
    x = ref.wte(torch.arange(1, 34)[None])
    mamba, attention = ref.blocks[0], ref.blocks[3]
    want = mamba(x)
    assert pcc.pcc(x, want) < 0.99  # skipped Mamba branch
    mixer = mamba.mixer
    skip = mixer.D.clone()
    mixer.D.zero_()
    assert pcc.pcc(mamba(x), want) < 0.99  # no direct path around the recurrence
    mixer.D.copy_(skip)
    gate, value = mixer.in_proj.weight[: 2 * mixer.inner].chunk(2)
    mixer.in_proj.weight[: 2 * mixer.inner].copy_(torch.cat((value, gate)))
    assert pcc.pcc(mamba(x), want) < 0.99  # swapped Mamba gate and value

    want = attention(x)
    for branch in (attention.wo, attention.fc2):
        with monkeypatch.context() as patch:
            patch.setattr(branch, "forward", lambda value: torch.zeros_like(x))
            assert pcc.pcc(attention(x), want) < 0.99
    sdpa = torch.nn.functional.scaled_dot_product_attention
    monkeypatch.setattr(
        torch.nn.functional,
        "scaled_dot_product_attention",
        lambda q, k, v, **kw: sdpa(q, k, v, scale=1.0, **kw),
    )
    assert pcc.pcc(attention(x), want) < 0.99


@pytest.mark.export
def test_greedy_reference_uses_the_whole_prefix(case):
    ids = [3, 12, 19, 8, 44]
    tokens, logits = pcc.greedy_reference(case, ids, 3)
    ref = pcc._hf_model(case)
    with torch.inference_mode():
        for step, row in enumerate(logits):
            direct = ref(torch.tensor([ids + tokens[:step]])).logits[0, -1]
            torch.testing.assert_close(row, direct.double())


def _assert_layer_pcc(result):
    assert result and all(r >= 0.99 for r, _ in result.values()), result


@pytest.mark.device
@pytest.mark.export
def test_prefill_decode_and_reset(case, device):
    import ttnn

    model = load(case, device, max_seq=512, layers=[0, 3], head=False)
    ids = torch.randint(1, 128, (520,), generator=torch.Generator().manual_seed(473)).tolist()
    for n in (33, 1, 31, 32, 511):
        start = 6 if n == 1 else 0  # a new one-token prompt after prefill and decode
        tokens = ids[start : start + n + min(2, 512 - n)]
        _assert_layer_pcc(pcc.check_layers(model, tokens, n, [0, 3], log=print))

    # Layer PCC uses the upstream input rows. The cached state and raw taps also have their own
    # reference values so a plausible residual cannot hide a broken cache.
    ref = pcc._hf_model(case)
    mixer = model.layers[0].mixer
    with torch.inference_mode():
        upstream_mamba = ref.blocks[0]
        x = ref.wte(torch.tensor([tokens]))
        _, want_state, history = upstream_mamba.mixer.sequence(upstream_mamba.ln(x))
    assert pcc.pcc(ttnn.to_torch(mixer.state).transpose(-1, -2), want_state) >= 0.99
    assert pcc.pcc(ttnn.to_torch(mixer.history)[0, 0].T, history) >= 0.99
    maximum = case.pebble.max_positions
    with pytest.raises(NotImplementedError, match=f"max_position_embeddings={maximum}"):
        model.check_prefill(0, None, [1] * (maximum + 1))


@pytest.mark.device
@pytest.mark.export
@torch.inference_mode()
def test_device_logits_through_a_second_prompt(case, device, monkeypatch):
    import ttnn

    model = load(case, device, max_seq=64)
    ref = pcc._hf_model(case)
    assert model.layers[3].scale == ref.blocks[3].hd ** -0.5
    pick = model._pick
    device_rows = []

    def record(x):
        row = ttnn.to_torch(model.logits(x)).reshape(-1)
        device_rows.append(row)
        return pick(x)

    monkeypatch.setattr(model, "_pick", record)
    for prompt in ([5, 19, 33, 4, 25], [17]):
        expected = ref(torch.tensor([prompt])).logits[0]
        got = ttnn.to_torch(model.logits(model._prefill(prompt)))[0, 0]
        assert pcc.pcc(got, expected) >= 0.99
        first = model.prefill(prompt)
        choices = [first]
        want = [int(expected[-1].argmax())]
        for _ in range(2):
            pos = len(prompt) + len(want) - 1
            choices.append(model.decode(want[-1], pos))
            row = ref(torch.tensor([prompt + want])).logits[0, -1]
            want.append(int(row.argmax()))
            expected = torch.cat((expected, row[None]))
        for measured, golden in zip(device_rows, expected[-3:], strict=True):
            assert pcc.pcc(measured, golden) >= 0.99
        device_rows.clear()
        _, _, wrong = pcc.compare_greedy(choices, want, expected[-3:])
        assert not wrong, wrong


def _check_uploads(export, model):
    import ttnn

    def exact(t, name, transpose=False):
        stored = export.get(name).float()
        read = ttnn.to_torch(t).float()
        if transpose:
            read = read.T
        torch.testing.assert_close(read.reshape(stored.shape), stored, rtol=0, atol=0)

    exact(model.embedding, "wte.weight", transpose=True)
    exact(model.head, export.head_name, transpose=True)
    exact(model.final_norm, "lnf.weight")
    for i, layer in model.layers.items():
        p = f"blocks.{i}."
        if hasattr(layer, "mixer"):
            m, p_mix = layer.mixer, p + "mixer."
            exact(layer.norm, p + "ln.weight")
            for suffix, tensor in (
                ("A_log", m.a_log),
                ("D", m.d),
                ("dt_bias", m.dt_bias),
                ("conv1d.bias", m.bias),
                ("norm.weight", m.norm),
            ):
                exact(tensor, p_mix + suffix)
            taps = torch.stack([ttnn.to_torch(t).flatten() for t in m.taps], dim=-1)
            assert torch.equal(taps, export.get(p_mix + "conv1d.weight")[:, 0])
            uploaded = ttnn.to_torch(m.in_proj).T
            stored = export.get(p_mix + "in_proj.weight")
            assert torch.equal(uploaded[: stored.shape[0]], stored)
            assert uploaded.shape[0] % 32 == 0 and not uploaded[stored.shape[0] :].count_nonzero()
            exact(m.out, p_mix + "out_proj.weight", transpose=True)
        else:
            for stem in ("ln1", "ln2", "wqkv", "wo", "fc1", "fc2"):
                exact(
                    getattr(layer, stem), p + stem + ".weight", transpose=not stem.startswith("ln")
                )


@pytest.mark.device
@pytest.mark.export
def test_uploaded_weights_preserve_the_export(case, device):
    _check_uploads(case, load(case, device, max_seq=32, layers=[0, 3]))


@pytest.mark.device
@pytest.mark.export
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("variant", ("bfp4", "bfp8"))
def test_real_packed_export(source_dirs, device, name, variant):
    root = source_dirs.get((name, variant))
    if root is None or not (root / "model.safetensors").is_file():
        pytest.skip(f"no {name} {variant} model.safetensors selected")
    pytest.importorskip("transformers")
    export = Export(root)
    try:
        model = load(export, device, max_seq=64)
        _check_uploads(export, model)
        if export.tied and "lm_head.weight" in export.weight_map:
            assert torch.equal(export.get("lm_head.weight"), export.get("wte.weight"))
        result = pcc.check_layers(model, [5, 19, 33, 4, 25, 18], 4, list(model.layers), log=print)
        _assert_layer_pcc(result)
    finally:
        export.close()
