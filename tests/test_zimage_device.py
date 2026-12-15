# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""DiT device readback against step-1 oracles and both 256x256 reference cases.

Set ZIMAGE_FIXTURES, ZIMAGE_CHECKPOINT and ZIMAGE_ORACLES to the fixture root, the
original checkpoint, and a scratch directory, respectively. With the CPU reference
environment, run this file as a script to write the oracle tensors to the scratch directory.
"""

import math
import os
from contextlib import closing
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from tensix_runner.image_api import ImageCanceled
from tensix_runner.models.z_image import patch, pipeline, positions, rng, schedule
from tensix_runner.models.z_image.caption import CaptionEncoder
from tensix_runner.models.z_image.dit import (
    BlockModulation,
    DiT,
    DiTBlock,
    FinalProjection,
    InputProjections,
    OriginalDiTWeights,
    TimeEmbedding,
    _half_order,
)
from tools.zimage import oracles

SEEDS = (0, 42, 4294967295)
CASES = (2, 9)
BLOCKS = (
    ("image", "noise_refiner.0"),
    ("caption", "context_refiner.0"),
    ("joint", "layers.0"),
)
PREFIX = "step.00."


def _path(name):
    value = os.environ.get(name)
    if not value:
        pytest.skip(f"{name} is not configured")
    return Path(value)


def _case(steps):
    return safe_open(
        _path("ZIMAGE_FIXTURES") / f"steps-{steps}" / "tensors.safetensors",
        framework="pt",
        device="cpu",
    )


@pytest.fixture
def golden():
    with safe_open(_path("ZIMAGE_ORACLES") / "reference.safetensors", framework="pt") as f:
        yield f.get_tensor


@pytest.fixture
def read():
    return OriginalDiTWeights(_path("ZIMAGE_CHECKPOINT"))


def _put(device, value, *, layout=None):
    import ttnn

    dtype = {torch.float32: ttnn.float32, torch.bfloat16: ttnn.bfloat16}[value.dtype]
    return ttnn.as_tensor(
        value.contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT if layout is None else layout,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _host(tensor):
    import ttnn

    return ttnn.to_torch(tensor)


def _rows(device, value):
    return _put(device, value.reshape(1, 1, *value.shape[-2:]))


def _exact(got, ref):
    torch.testing.assert_close(got.reshape(ref.shape), ref, rtol=0, atol=0)


def _metrics(label, got, ref, *, min_pcc=0.995, max_l2=0.03):
    a, b = got.reshape(-1).double(), ref.reshape(-1).double()
    diff = (a - b).norm() / b.norm()
    pcc = torch.corrcoef(torch.stack((a, b)))[0, 1]
    print(f"{label} PCC={pcc.item():.9f} L2={diff.item():.9f}", flush=True)
    assert pcc >= min_pcc and diff <= max_l2


def test_qk_order():
    value = torch.arange(24).reshape(8, 3)
    indices = [0, 2, 1, 3, 4, 6, 5, 7]
    assert torch.equal(_half_order(value, 2), value[indices])
    assert torch.equal(_half_order(value[:, 0], 2), value[indices, 0])


@pytest.mark.device
def test_philox_and_noise(device, golden):
    for seed in SEEDS:
        words = _host(rng.philox_words(device, seed, 0, 4096)).to(torch.int64)
        _exact(words, golden(f"words.{seed}"))
        noise = _host(rng.latent_noise(device, seed, (1, 16, 32, 32)))
        reference = golden(f"noise.{seed}")
        error = (noise.flatten() - reference).abs().max().item()
        print(f"seed={seed} words=exact normal_max_abs={error:.9g}", flush=True)
        _metrics(f"seed={seed} normal", noise, reference)
        assert error <= 0.001
        if seed == 42:
            for steps in CASES:
                with _case(steps) as f:
                    initial = f.get_tensor("initial_latent")
                _exact(reference, initial)
                torch.testing.assert_close(noise, initial, rtol=0, atol=0.001)

    offset = 4 * (2**32 - 3) + 1
    words = _host(rng.philox_words(device, SEEDS[-1], offset // 4, 3)).to(torch.int64)
    _exact(words, golden("offset.words"))
    torch.testing.assert_close(
        _host(rng.normal_stream(device, SEEDS[-1], 11, offset=offset)),
        golden("offset.noise"),
        rtol=0,
        atol=0.001,
    )


@pytest.mark.device
def test_schedule_and_euler(device, golden):
    import ttnn

    for steps in CASES:
        nodes = schedule.make_schedule(device, steps)
        assert nodes.forwards == steps - 1
        got_sigma = _host(nodes.sigma).flatten()
        got_tau = _host(nodes.tau).flatten()
        got_delta = _host(nodes.delta).flatten()
        print(f"K={steps} forwards={nodes.forwards} sigma={got_sigma.tolist()}")
        print(f"K={steps} tau={got_tau.tolist()} delta={got_delta.tolist()}")
        sigma, tau = golden(f"K{steps}.sigma"), golden(f"K{steps}.tau")
        torch.testing.assert_close(got_sigma, sigma, rtol=0, atol=1.2e-7)
        torch.testing.assert_close(got_tau, tau, rtol=0, atol=2e-7)
        torch.testing.assert_close(got_delta, sigma[1:] - sigma[:-1], rtol=0, atol=2e-7)
        assert got_sigma[0] == 1 and got_sigma[-1] == 0
        assert got_tau[0] == 0 and got_tau[-1] == 1
        with _case(steps) as f:
            _exact(sigma, f.get_tensor("schedule.sigmas")[:-1])
            latent = _put(device, f.get_tensor("initial_latent"))
            for i in range(nodes.forwards):
                prefix = f"step.{i:02d}."
                step_tau, delta = nodes.step(i)
                assert step_tau.dtype == ttnn.float32 and delta.dtype == ttnn.float32
                torch.testing.assert_close(
                    _host(step_tau).flatten(), f.get_tensor(prefix + "tau"), rtol=0, atol=2e-7
                )
                latent = schedule.euler(
                    latent, _put(device, f.get_tensor(prefix + "velocity")), delta
                )
                assert latent.dtype == ttnn.float32
                got, expected = _host(latent), golden(f"K{steps}.euler.{i}")
                _exact(expected, f.get_tensor(prefix + "euler_latent"))
                _metrics(f"K={steps} Euler {i}", got, expected)
                torch.testing.assert_close(got, expected, rtol=0, atol=6e-6)
            _exact(expected, f.get_tensor(f"step.{steps - 1:02d}.euler_latent"))


@pytest.fixture
def rotary_tables(device):
    return positions.RotaryTables.from_file(device, _path("ZIMAGE_ORACLES") / "rotary.safetensors")


@pytest.mark.device
def test_positions_and_rotary(device, golden, rotary_tables):
    import ttnn

    for steps in CASES:
        with _case(steps) as f:
            length = f.get_slice("text.caption").get_shape()[0]
            image, caption = positions.position_ids(device, length, (1, 16, 16))
            for name, ids in (("image", image), ("caption", caption)):
                got = _host(ids)[:, :3].int()
                _exact(got, golden(f"{name}.ids"))
                _exact(got, f.get_tensor(f"layout.{name}_ids"))

            joint = ttnn.concat([image, caption], dim=0)
            for name, ids in (("image", image), ("caption", caption), ("joint", joint)):
                rotary = rotary_tables.gather(ids)
                cos, sin = _host(rotary.cos), _host(rotary.sin)
                _exact(cos[:, :64], cos[:, 64:])
                _exact(sin[:, :64], sin[:, 64:])
                expected = golden(f"{name}.rope")
                _exact(torch.stack((cos[:, :64], sin[:, :64]), dim=-1), expected)
                _exact(expected, f.get_tensor(f"layout.{name}_rope"))
                for bf16, fp32 in zip(rotary.for_attention(), (cos, sin), strict=True):
                    _exact(_host(bf16), fp32.bfloat16())
            print(f"K={steps} image/caption/joint positions and FP32 rotary rows exact")

    image, caption = positions.position_ids(device, 36, (2, 3, 4))
    _exact(_host(image)[:, :3].int(), golden("padded.image.ids"))
    _exact(_host(caption)[:, :3].int(), golden("padded.caption.ids"))


@pytest.mark.device
def test_rotated_qk_against_fp32_adjacent_pairs(device):
    import ttnn

    caption_length, grid = 36, (2, 3, 4)
    ids, _ = positions.position_ids(device, caption_length, grid)
    reference_ids, _ = oracles.positions(caption_length, grid)
    axes = oracles.rotary_tables()
    cos, sin = positions.RotaryTables(device, axes).gather(ids).for_attention()
    phase = torch.view_as_complex(oracles.rotary_rows(reference_ids, axes))

    index = torch.arange(2 * len(reference_ids) * 128, dtype=torch.float32)
    q = torch.sin(index * 0.23) + (index % 7) / 10 + 0.3
    k = 1.7 * torch.cos(index * 0.13) - (index % 11) / 20 - 0.1
    for name, value in (("q", q), ("k", k)):
        adjacent = value.bfloat16().reshape(1, 2, len(reference_ids), 128)
        pairs = torch.view_as_complex(adjacent.float().unflatten(-1, (64, 2)))
        expected = torch.view_as_real(pairs * phase).flatten(-2)
        half_order = torch.cat((adjacent[..., ::2], adjacent[..., 1::2]), dim=-1)
        rotated = ttnn.experimental.rotary_embedding_hf(
            _put(device, half_order), cos, sin, is_decode_mode=False
        )
        actual = torch.stack(_host(rotated).chunk(2, dim=-1), dim=-1).flatten(-2)
        _metrics(f"rotary {name}", actual, expected, min_pcc=0.999, max_l2=0.01)


@pytest.mark.device
def test_patch_layout_and_projections(device, golden, read):
    projections = InputProjections(device, read)
    # The BF16 matrix bytes are preserved by the original-weight loader and tile packing.
    _exact(_host(projections.image_linear.weight), read("all_x_embedder.2-1.weight").T)
    for steps in CASES:
        with _case(steps) as f:
            latent = f.get_tensor(PREFIX + "input")
            latent_device = _put(device, latent)
            rows = _host(patch.patchify(latent_device))
            _exact(rows, golden(f"K{steps}.patch_rows"))
            _exact(rows, f.get_tensor(PREFIX + "patch_rows"))
            restored = _host(
                patch.unpatchify(_rows(device, f.get_tensor(PREFIX + "final_rows")), latent.shape)
            )
            _exact(restored, golden(f"K{steps}.unpatchified"))
            _exact(restored, f.get_tensor(PREFIX + "velocity"))

            image = projections.image(latent_device)
            caption = projections.caption(_rows(device, f.get_tensor("text.caption")))
            _exact(_host(caption)[0, 0, 14:], f.get_tensor("layout.caption_pad").expand(18, -1))
            for name, value in (("image", image), ("caption", caption)):
                _metrics(
                    f"K={steps} {name} projected rows",
                    _host(value),
                    f.get_tensor(PREFIX + name + "_input"),
                )
    latent = golden("padded.latent")
    rows = _host(patch.patchify(_put(device, latent)))
    _exact(rows, golden("padded.patch_rows"))
    image = _host(projections.image(_put(device, latent)))
    _exact(image[0, 0, rows.shape[-2] :], read("x_pad_token").expand(16, -1))


@pytest.mark.device
def test_pipeline_joint_assembly(monkeypatch):
    """Replay K=2 and compare live caption, padding, joint rows and rotary to the oracle."""
    root = _path("ZIMAGE_BUNDLE")
    reference = _path("ZIMAGE_JOINT_REFERENCE")
    prompt = "a red cube on a table"
    encode = CaptionEncoder.encode_caption
    project = InputProjections.caption
    assemble = DiT.joint_input
    euler = pipeline.euler
    progress = []

    with safe_open(reference, framework="pt") as oracle:

        def check_text(encoder, text):
            assert encoder.prompt_ids(text) == oracle.get_tensor("text.ids").flatten().tolist()
            rows = encode(encoder, text)
            _metrics("Live caption encoder", _host(rows), oracle.get_tensor("text.caption"))
            return rows

        def check_pad(projections, caption):
            rows = project(projections, caption)
            length = caption.shape[-2]
            assert rows.shape[-2] > length
            got = _host(rows)[0, 0, length:]
            _exact(got, oracle.get_tensor("layout.caption_pad").expand_as(got))
            return rows

        def check_joint(dit, latent, caption, rotary, tau):
            rows, time = assemble(dit, latent, caption, rotary, tau)
            expect = oracle.get_tensor(PREFIX + "joint_input")
            _metrics("Image-first joint input after both refiner streams", _host(rows), expect)
            phases = oracle.get_tensor("layout.joint_rope")
            for index, tensor in enumerate(rotary.joint):
                half = phases[..., index]
                _exact(_host(tensor), torch.cat((half, half), dim=-1).bfloat16())
            print("Learned caption padding and joint rotary rows exact", flush=True)
            return rows, time

        def check_euler(latent, velocity, delta):
            updated = euler(latent, velocity, delta)
            _metrics("Euler update", _host(updated), oracle.get_tensor(PREFIX + "euler_latent"))
            return updated

        def completed(step):
            progress.append(step)
            print(f"Denoise iteration {step}/1 complete", flush=True)

        monkeypatch.setattr(CaptionEncoder, "encode_caption", check_text)
        monkeypatch.setattr(InputProjections, "caption", check_pad)
        monkeypatch.setattr(DiT, "joint_input", check_joint)
        monkeypatch.setattr(pipeline, "euler", check_euler)
        print("Loading Z-Image-Turbo through ZImagePipeline", flush=True)
        with closing(pipeline.ZImagePipeline.load(root, device_id=0)) as model:
            print(
                f"Loaded {model.device_info}; shapes {sorted(model.supported_shapes)}", flush=True
            )
            with pytest.raises(ImageCanceled):
                model.generate(prompt, 256, 256, 2, 42, completed, lambda: bool(progress))
    assert progress == [1]
    print("Smoke finished at the VAE boundary", flush=True)


@pytest.mark.device
def test_time_modulation_and_final(device, golden, read):
    embed = TimeEmbedding(device, read)
    modulators = {name: BlockModulation(device, read, name) for _, name in (BLOCKS[0], BLOCKS[2])}
    final = FinalProjection(device, read)
    for steps in CASES:
        nodes = schedule.make_schedule(device, steps)
        with _case(steps) as f:
            for i in range(nodes.forwards):
                prefix = f"step.{i:02d}."
                tau, _ = nodes.step(i)
                got_features = _host(embed.features(tau))
                expected_features = golden(f"K{steps}.features.{i}")
                torch.testing.assert_close(
                    got_features.reshape_as(expected_features),
                    expected_features,
                    rtol=0,
                    atol=0.001,
                )
                time = embed(tau)
                expected_time = f.get_tensor(prefix + "time_embedding")
                _metrics(f"K={steps} timestep {i}", _host(time), expected_time)
                if i == 0 or i == nodes.forwards - 1:
                    for name, modulate in modulators.items():
                        mod = modulate(time)
                        for part in ("attn_scale", "attn_gate", "ffn_scale", "ffn_gate"):
                            expected = golden(f"K{steps}.{name}.{part}.{i}")
                            _metrics(
                                f"K={steps} {name} {part} {i}", _host(getattr(mod, part)), expected
                            )
                if i == 0:
                    actual = final(
                        _rows(device, f.get_tensor(prefix + "joint.block.29")),
                        time,
                        f.get_slice(prefix + "input").get_shape(),
                    )
                    _metrics(
                        f"K={steps} final projection",
                        _host(actual),
                        f.get_tensor(prefix + "velocity"),
                    )


@pytest.mark.device
@pytest.mark.parametrize(("modality", "layer"), BLOCKS, ids=[b[0] for b in BLOCKS])
def test_dit_block(device, read, rotary_tables, modality, layer):
    import ttnn

    print(f"{layer} upload", flush=True)
    block = DiTBlock(device, read, layer)
    with _case(2) as a, _case(9) as b:
        length = a.get_slice("text.caption").get_shape()[0]
        assert length == b.get_slice("text.caption").get_shape()[0]
        input_key = PREFIX + modality + "_input"
        time_key = PREFIX + "time_embedding"
        _exact(a.get_tensor(input_key), b.get_tensor(input_key))
        _exact(a.get_tensor(f"layout.{modality}_rope"), b.get_tensor(f"layout.{modality}_rope"))
        _exact(a.get_tensor(time_key), b.get_tensor(time_key))
        image, caption = positions.position_ids(device, length, (1, 16, 16))
        ids = {"image": image, "caption": caption}
        if modality == "joint":
            ids["joint"] = ttnn.concat([image, caption], dim=0)
        rotary = rotary_tables.gather(ids[modality]).for_attention()
        # Isolate the block from earlier projection and timestep rounding.
        time = None if modality == "caption" else _rows(device, a.get_tensor(time_key))
        print(f"{layer} forward", flush=True)
        actual = _host(block(_rows(device, a.get_tensor(input_key)), rotary, time))
        key = PREFIX + modality + ".block.00"
        for steps, f in zip(CASES, (a, b), strict=True):
            _metrics(f"K={steps} {layer}", actual, f.get_tensor(key))


def _write_oracles():
    """Create compare-only tensors with the pinned step-1 CPU environment."""
    torch.set_num_threads(4)
    axes = oracles.rotary_tables()
    reference = {}
    for seed in SEEDS:
        reference[f"words.{seed}"] = torch.from_numpy(oracles.philox_words(seed, 0, 4096)).long()
        reference[f"noise.{seed}"] = oracles.normal_stream(seed, 16384)
    counter = 2**32 - 3
    reference["offset.words"] = torch.from_numpy(oracles.philox_words(SEEDS[-1], counter, 3)).long()
    reference["offset.noise"] = oracles.normal_stream(SEEDS[-1], 11, offset=4 * counter + 1)
    image, caption = oracles.positions(14, (1, 16, 16))
    reference.update({"image.ids": image, "caption.ids": caption})
    for name, ids in (
        ("image", image),
        ("caption", caption),
        ("joint", torch.cat((image, caption))),
    ):
        reference[f"{name}.rope"] = oracles.rotary_rows(ids, axes)
    image, caption = oracles.positions(36, (2, 3, 4))
    reference.update({"padded.image.ids": image, "padded.caption.ids": caption})
    latent = torch.arange(16 * 6 * 32, dtype=torch.float32).reshape(1, 16, 1, 6, 32).bfloat16()
    reference["padded.latent"] = latent
    reference["padded.patch_rows"] = oracles.patchify(latent[0])

    read = OriginalDiTWeights(_path("ZIMAGE_CHECKPOINT"))
    frequencies = torch.exp(-math.log(10000.0) * torch.arange(128, dtype=torch.float32) / 128)
    for steps in CASES:
        label = f"K{steps}"
        sigma, tau = oracles.schedule(steps)
        reference.update({f"{label}.sigma": sigma, f"{label}.tau": tau})
        with _case(steps) as f:
            latent = f.get_tensor(PREFIX + "input")
            reference[f"{label}.patch_rows"] = oracles.patchify(latent[0])
            rows = f.get_tensor(PREFIX + "final_rows")
            reference[f"{label}.unpatchified"] = oracles.unpatchify(rows[0], latent[0].shape)
            state = f.get_tensor("initial_latent")
            for i in range(steps - 1):
                prefix = f"step.{i:02d}."
                state = oracles.euler(
                    state, f.get_tensor(prefix + "velocity"), sigma[i], sigma[i + 1]
                )
                reference[f"{label}.euler.{i}"] = state
                phase = (1000.0 * tau[i]) * frequencies
                reference[f"{label}.features.{i}"] = torch.cat((phase.cos(), phase.sin()))
                if i != 0 and i != steps - 2:
                    continue
                for _, name in (BLOCKS[0], BLOCKS[2]):
                    w = read(name + ".adaLN_modulation.0.weight")
                    b = read(name + ".adaLN_modulation.0.bias")
                    time = f.get_tensor(prefix + "time_embedding")
                    raw = F.linear(time.float(), w.float(), b.float()).bfloat16()
                    for j, part in enumerate(("attn_scale", "attn_gate", "ffn_scale", "ffn_gate")):
                        v = raw.chunk(4, dim=-1)[j]
                        reference[f"{label}.{name}.{part}.{i}"] = (
                            v.tanh() if j % 2 else v + 1
                        ).contiguous()

    target = _path("ZIMAGE_ORACLES")
    target.mkdir(parents=True, exist_ok=True)
    save_file(
        {key: value.contiguous() for key, value in reference.items()},
        target / "reference.safetensors",
    )
    save_file({f"axis{i}": value for i, value in enumerate(axes)}, target / "rotary.safetensors")
    print(f"wrote {len(reference)} CPU references and three FP32 rotary tables to {target}")


if __name__ == "__main__":
    _write_oracles()
