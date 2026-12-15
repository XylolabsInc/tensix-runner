# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""FP32 device oracles checked against the pinned CPU reference."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.zimage.oracles import (
    AXIS_LENGTHS,
    AXIS_WIDTHS,
    ROPE_THETA,
    UINT32_MAX,
    euler,
    normal_stream,
    pad_projected_rows,
    patchify,
    philox_words,
    positions,
    rotary_rows,
    rotary_tables,
    schedule,
    unpatchify,
)
from tools.zimage.reference import DIFFUSERS_VERSION, TRANSFORMERS_VERSION

# Philox4x32-10, counters (0,0,0,0) and (1,0,0,0), with the seed in key lane 0.
WORDS = {
    0: (
        (1713891541, 3781805453, 3159862348, 2600524760),
        (4175744164, 1555169499, 2980410603, 159317863),
    ),
    42: (
        (2632642643, 2012563771, 314527917, 1463989207),
        (4242219303, 1404726525, 2207210094, 1951270651),
    ),
    UINT32_MAX: (
        (4127959009, 4211857312, 3339500845, 2108504476),
        (2278064444, 3686369147, 2760388057, 145764582),
    ),
}


@pytest.fixture(scope="module")
def diffusers():
    upstream = pytest.importorskip("diffusers")
    transformers = pytest.importorskip("transformers")
    if upstream.__version__ != DIFFUSERS_VERSION:
        pytest.skip(f"Z-Image oracle checks use Diffusers {DIFFUSERS_VERSION}")
    if transformers.__version__ != TRANSFORMERS_VERSION:
        pytest.skip(f"Z-Image oracle checks use Transformers {TRANSFORMERS_VERSION}")
    return upstream


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("seed", WORDS)
def test_philox_words_and_independent_box_muller(seed):
    words = np.array(WORDS[seed], dtype=np.uint32)
    actual = philox_words(seed, 0, 2)
    assert actual.dtype == words.dtype
    np.testing.assert_array_equal(actual, words)
    expected = []
    for pair in words.reshape(-1, 2):
        a, b = ((int(word) // 512 + 0.5) / 8388608 for word in pair)
        magnitude = math.sqrt(-2 * math.log(a))
        expected.extend((magnitude * math.cos(math.tau * b), magnitude * math.sin(math.tau * b)))
    torch.testing.assert_close(
        normal_stream(seed, 8), torch.tensor(expected, dtype=torch.float32), atol=0.001, rtol=0
    )


@pytest.mark.parametrize("seed", (0, 42, UINT32_MAX))
def test_philox_stream_is_index_addressed(seed):
    whole = normal_stream(seed, 109)
    partitions = [(0, 3), (3, 67), (67, 68), (68, 109)]
    combined = torch.cat(
        [normal_stream(seed, end - start, offset=start) for start, end in partitions]
    )
    exact(whole, combined)


def test_pipeline_accepts_philox_latent_verbatim(diffusers, monkeypatch):
    from diffusers.pipelines.z_image import pipeline_z_image

    def no_random_draw(*_args, **_kwargs):
        pytest.fail("supplied latents must bypass the pipeline RNG")

    monkeypatch.setattr(pipeline_z_image, "randn_tensor", no_random_draw)
    latent = normal_stream(42, 16 * 32 * 32).reshape(1, 16, 32, 32)
    actual = diffusers.ZImagePipeline.prepare_latents(
        SimpleNamespace(vae_scale_factor=8),
        1,
        16,
        256,
        256,
        torch.float32,
        torch.device("cpu"),
        None,
        latents=latent,
    )
    exact(actual, latent)


def test_two_and_nine_step_schedule_facts():
    sigma2, tau2 = schedule(2)
    exact(sigma2, torch.tensor([1.0, 0.0]))
    exact(tau2, torch.tensor([0.0, 1.0]))
    z = torch.tensor([1.75, -2.5, 4.5])
    v = torch.tensor([-1.0, -2.25, 3.0], dtype=torch.bfloat16)
    exact(euler(z, v, *sigma2), z + v.float())

    sigma9, tau9 = schedule(9)
    exact(sigma9, torch.tensor([1, 21 / 22, 0.9, 5 / 6, 0.75, 9 / 14, 0.5, 0.3, 0]))
    assert torch.count_nonzero(sigma9) == 8
    exact(tau9[-2:], torch.tensor([0.7, 1.0]))


def pinned_scheduler(diffusers, steps):
    from diffusers.pipelines.z_image.pipeline_z_image import retrieve_timesteps

    scheduler = diffusers.FlowMatchEulerDiscreteScheduler(shift=3.0, use_dynamic_shifting=False)
    scheduler.sigma_min = 0.0
    retrieve_timesteps(scheduler, steps, device="cpu", mu=0.5)
    return scheduler


def test_schedule_matches_pinned_pipeline(diffusers):
    for steps in range(2, 101):
        scheduler = pinned_scheduler(diffusers, steps)
        sigma, tau = schedule(steps)
        torch.testing.assert_close(sigma, scheduler.sigmas[:-1], atol=2e-7, rtol=0)
        torch.testing.assert_close(tau, (1000 - scheduler.timesteps) / 1000, atol=2e-7, rtol=0)
        exact(scheduler.sigmas[-2:], torch.zeros(2))
        assert len(scheduler.timesteps) == steps


@pytest.mark.parametrize("steps", (2, 9))
def test_euler_matches_pinned_scheduler_including_terminal_identity(diffusers, steps):
    scheduler = pinned_scheduler(diffusers, steps)
    sigma, tau = schedule(steps)
    exact(sigma, scheduler.sigmas[:-1])
    exact(tau, (1000 - scheduler.timesteps) / 1000)
    sigma_with_terminal = torch.cat((sigma, sigma[-1:]))
    z = normal_stream(42, 32)
    for i, timestep in enumerate(scheduler.timesteps):
        v = normal_stream(0, len(z), offset=i * len(z)).bfloat16()
        pinned = scheduler.step(-v.float(), timestep, z).prev_sample
        actual = euler(z, v, *sigma_with_terminal[i : i + 2])
        exact(actual, pinned)
        if i == steps - 1:
            exact(actual, z)
        z = actual


@pytest.fixture
def tiny_dit(diffusers):
    with torch.random.fork_rng():
        torch.manual_seed(0)
        model = diffusers.ZImageTransformer2DModel(
            in_channels=4,
            dim=32,
            n_layers=1,
            n_refiner_layers=1,
            n_heads=1,
            n_kv_heads=1,
            cap_feat_dim=6,
            axes_dims=[8, 12, 12],
            axes_lens=[128, 16, 16],
        )
    with torch.no_grad():
        model.x_pad_token.fill_(11.25)
        model.cap_pad_token.fill_(-4.5)
    return model.eval()


@pytest.mark.parametrize(
    "shape, caption_length",
    [
        ((4, 2, 6, 10), 5),
        ((4, 1, 32, 32), 32),
        ((4, 1, 128, 128), 511),
    ],
)
def test_patch_order_inverse_positions_and_inner_masks(tiny_dit, shape, caption_length):
    latent = torch.arange(math.prod(shape), dtype=torch.float32).reshape(shape)
    caption = torch.zeros(caption_length, 6)
    rows, _, sizes, img_ids, cap_ids, img_pad, cap_pad = tiny_dit.patchify_and_embed(
        [latent], [caption], 2, 1
    )
    exact(patchify(latent), rows[0][~img_pad[0]])
    exact(unpatchify(rows[0], shape), latent)
    exact(tiny_dit.unpatchify(rows.copy(), sizes, 2, 1)[0], latent)
    _, f, h, w = shape
    image, context = positions(caption_length, (f, h // 2, w // 2))
    exact(image, img_ids[0])
    exact(context, cap_ids[0])
    exact(img_pad[0], (image == 0).all(dim=1))
    exact(cap_pad[0], context[:, 0] > caption_length)


@torch.inference_mode()
def test_learned_rows_participate_and_outer_padding_is_masked(tiny_dit):
    images = [torch.zeros((4, 2, 6, 10)), torch.zeros((4, 1, 12, 12))]
    captions = [torch.zeros((5, 6)), torch.zeros((33, 6))]
    trace = {}

    def observe(name):
        def hook(_module, args):
            trace[name] = args[:2]

        return hook

    tiny_dit.noise_refiner[0].register_forward_pre_hook(observe("image"))
    tiny_dit.context_refiner[0].register_forward_pre_hook(observe("caption"))
    tiny_dit.layers[0].register_forward_pre_hook(observe("joint"))
    img_rows, cap_rows, *_ = tiny_dit.patchify_and_embed(images, captions, 2, 1)
    tiny_dit(images, torch.tensor([0.0, 0.7]), captions)
    for name, padded, real_counts, linear, pad in (
        ("image", img_rows, (30, 36), tiny_dit.all_x_embedder["2-1"], tiny_dit.x_pad_token),
        ("caption", cap_rows, (5, 33), tiny_dit.cap_embedder, tiny_dit.cap_pad_token),
    ):
        rows, mask = trace[name]
        lengths = [len(sample) for sample in padded]
        raw = linear(torch.cat(padded)).split(lengths)
        for i, (length, real) in enumerate(zip(lengths, real_counts, strict=True)):
            exact(rows[i, :length], pad_projected_rows(raw[i][:real], pad))
            exact(mask[i], torch.arange(rows.shape[1]) < length)
    exact(trace["joint"][1], torch.arange(128)[None, :] < torch.tensor([[64], [128]]))


def test_rotary_tables_and_gather_match_pinned_embedder(diffusers):
    from diffusers.models.transformers.transformer_z_image import RopeEmbedder

    pinned = RopeEmbedder(theta=ROPE_THETA, axes_dims=AXIS_WIDTHS, axes_lens=AXIS_LENGTHS)
    ids = torch.tensor([[0, 0, 0], [513, 17, 63], [1535, 511, 511]], dtype=torch.int32)
    tables = rotary_tables()
    exact(rotary_rows(ids, tables), torch.view_as_real(pinned(ids)))
    for ours, expected in zip(tables, pinned.freqs_cis, strict=True):
        exact(ours, torch.view_as_real(expected))
