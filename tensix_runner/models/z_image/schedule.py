# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The fixed-shift inclusive-zero schedule and FP32 latent update."""

from dataclasses import dataclass

from ._metal import fp32_indices


@dataclass(frozen=True)
class Schedule:
    sigma: object
    tau: object
    delta: object

    @property
    def forwards(self):
        return self.delta.shape[-1]

    def step(self, index):
        """Return tiled FP32 scalar tau and delta for one forward."""
        if not 0 <= index < self.forwards:
            raise IndexError("step is outside the positive sigma nodes")
        return _nodes(self.tau, index, index + 1), _nodes(self.delta, index, index + 1)


def _nodes(tensor, start, end):
    import ttnn

    return ttnn.slice(tensor, [0, 0, 0, start], [1, 1, 1, end])


def make_schedule(device, steps: int, shift: float = 3.0):
    import ttnn

    if type(steps) is not int or not 2 <= steps <= 100:
        raise ValueError("steps must be an integer from 2 to 100")
    order = fp32_indices(device, steps)
    u = ttnn.divide(ttnn.rsub(order, steps - 1), steps - 1)
    sigma = ttnn.divide(ttnn.multiply(u, shift), ttnn.add(ttnn.multiply(u, shift - 1.0), 1.0))
    tau = ttnn.multiply(ttnn.rsub(ttnn.multiply(sigma, 1000.0), 1000.0), 0.001)
    delta = ttnn.subtract(_nodes(sigma, 1, steps), _nodes(sigma, 0, steps - 1))
    return Schedule(sigma, tau, delta)


def euler(latent, velocity, delta):
    """Advance a tiled FP32 latent with raw DiT velocity and one device delta."""
    import ttnn

    if latent.dtype != ttnn.float32 or latent.shape != velocity.shape:
        raise ValueError("Euler needs an FP32 latent and velocity with matching shapes")
    velocity = ttnn.to_layout(velocity, ttnn.TILE_LAYOUT)
    if velocity.dtype != ttnn.float32:
        velocity = ttnn.typecast(velocity, ttnn.float32)
    return ttnn.add(latent, ttnn.multiply(ttnn.neg(velocity), delta))
