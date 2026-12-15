# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side checks for the VAE's convolution and admission plans."""

import pytest

from tensix_runner.models.z_image._vae_plan import admission_rows, conv_plan


@pytest.mark.parametrize(
    ("side", "channels", "rows", "expected"),
    [
        (32, 16, 32, (32, 1, 0)),
        (128, 16, 32, (32, 4, 0)),
        (128, 16, 8, (8, 16, 32)),
        (128, 512, 32, (32, 4, 0)),
        (256, 256, 32, (32, 8, 0)),
        (256, 128, 32, (32, 8, 0)),
        (256, 512, 32, (16, 16, 0)),
        (512, 512, 32, (8, 64, 0)),
        (1024, 256, 32, (8, 128, 0)),
        (1024, 128, 4, (4, 256, 0)),
        (256, 128, 16, (16, 16, 32)),
        (35, 128, 16, (16, 3, 32)),
    ],
)
def test_conv_plan(side, channels, rows, expected):
    assert conv_plan(side, channels, rows) == expected


def test_admission_only_tries_the_checked_1024_profile():
    assert admission_rows(1024) == (8,)
    assert admission_rows(256) == (32, 16, 8, 4, 2, 1)


@pytest.mark.parametrize(
    ("side", "channels"),
    [(32, 16), (32, 512), (64, 512), (128, 512), (128, 256), (256, 256), (256, 128)],
)
@pytest.mark.parametrize("max_rows", admission_rows(256))
def test_256_convolutions_keep_the_original_plan(side, channels, max_rows):
    strip_rows = min(max_rows, 32 * 128 * 512 // (side * channels))
    original = (strip_rows, -(-side // strip_rows), 32 if strip_rows < 32 else 0)
    assert conv_plan(side, channels, max_rows) == original


def test_conv_plan_rejects_an_empty_strip():
    with pytest.raises(ValueError, match="at least one row"):
        conv_plan(1024, 256, 0)
