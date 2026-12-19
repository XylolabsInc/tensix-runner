# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compute configuration and RMSNorm, including dispatch against a synthetic worker allocator."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from tensix_runner import device as devices
from tensix_runner import ops


class Device:
    def __init__(self, arch):
        self._arch = arch

    def arch(self):
        return self._arch


@pytest.mark.parametrize(
    "arch, simulated, fp32",
    [
        ("WORMHOLE_B0", True, False),
        ("WORMHOLE_B0", False, True),
        ("BLACKHOLE", True, True),
        ("BLACKHOLE", False, True),
    ],
)
def test_matmul_accumulation(monkeypatch, arch, simulated, fp32):
    ttnn = pytest.importorskip("ttnn")
    if simulated:
        monkeypatch.setenv("TT_METAL_SIMULATOR", "/path/to/libttsim.so")
    else:
        monkeypatch.delenv("TT_METAL_SIMULATOR", raising=False)
    dev = Device(getattr(ttnn.device.Arch, arch))
    assert ops.compute_config("hifi4", matmul=True, device=dev).fp32_dest_acc_en is fp32
    assert ops.compute_config("hifi4", matmul=True).fp32_dest_acc_en is True
    assert ops.compute_config("hifi4", device=dev).fp32_dest_acc_en is True


@pytest.mark.parametrize(
    "width, expected",
    [(4096, 1146880), (5120, 1409024), (7168, 1933312), (128, 131072), (129, 163840)],
)
def test_native_norm_footprint(width, expected):
    assert ops._norm_bytes(width) == expected
    tiles = -(-width // 128) * 4
    assert ops._norm_bytes(width, False) == expected - tiles * 2048 - 8 * 4096


@pytest.fixture
def allocator(monkeypatch):
    """Ordinary and small banks with the pin's string-valued, bank-relative block tables."""
    normal = SimpleNamespace(total_bytes_per_bank=1400000, block_table=[])
    small = SimpleNamespace(total_bytes_per_bank=24576, block_table=[])
    worker = SimpleNamespace(
        l1_bytes=normal.total_bytes_per_bank + small.total_bytes_per_bank,
        grid=(2, 1),
        arch="blackhole",
    )
    dram = SimpleNamespace(buffer_type="DRAM", is_sharded=lambda: False)
    fake = SimpleNamespace(
        BufferType=SimpleNamespace(L1="L1", L1_SMALL="L1_SMALL"),
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        TILE_LAYOUT="TILE",
        ROW_MAJOR_LAYOUT="RM",
        DRAM_MEMORY_CONFIG=dram,
        get_allocator_base_address=lambda dev, kind: 4096,
        get_dram_alignment=lambda: 64,
        get_memory_view=lambda dev, kind: {"L1": normal, "L1_SMALL": small}[kind],
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    monkeypatch.setattr(devices, "info", lambda dev: worker)
    config = object()
    monkeypatch.setattr(ops, "compute_config", lambda fidelity: {"hifi4": config}[fidelity])
    return fake, normal, small, worker, config


def _allocation(offset, live=True):
    return {"allocated": "yes" if live else "no", "address": str(offset)}


def _activation(width):
    return SimpleNamespace(
        shape=(1, 1, 1, width),
        padded_shape=(1, 1, 32, -(-width // 32) * 32),
        layout="TILE",
        dtype=torch.bfloat16,
        is_sharded=lambda: False,
        device=lambda: "chip",
    )


def test_worker_l1_regions(allocator):
    tt, normal, small, worker, _ = allocator
    tt.get_allocator_base_address = lambda dev, kind: 4097
    small.block_table = [_allocation(128)]
    assert devices.program_l1(None).physical == normal.total_bytes_per_bank + 128 - 63
    assert devices.program_l1(None).ordinary == normal.total_bytes_per_bank - 63
    normal.block_table = [_allocation(0, False), _allocation(1350000), _allocation(812345)]
    assert devices.program_l1(None).physical == 812345 - 63
    normal.block_table.clear()
    small.block_table.clear()
    worker.l1_bytes = 1412345
    assert devices.program_l1(None).physical == worker.l1_bytes - 63


@pytest.mark.parametrize("arch, columns", [("blackhole", 4096), ("wormhole_b0", 2048)])
def test_native_dispatch_rechecks_first_live_block(allocator, monkeypatch, arch, columns):
    tt, normal, small, worker, config = allocator
    worker.arch = arch
    x = _activation(5120)
    w = SimpleNamespace(shape=(1, 1, 160, 32))
    required = ops._norm_bytes(5120)
    # Empty ordinary L1 plus a prefix of L1_SMALL. A free hole above the live stick is unusable.
    small.block_table = [_allocation(required - normal.total_bytes_per_bank)]
    tt.rms_norm = lambda arg, **kw: (arg, kw)
    monkeypatch.setattr(ops, "_blocked_rms_norm", lambda *args: ("blocked", args[-1]))
    call = (
        x,
        {
            "epsilon": 1e-6,
            "weight": w,
            "compute_kernel_config": config,
            "memory_config": tt.DRAM_MEMORY_CONFIG,
        },
    )
    assert ops.rms_norm(x, w, 1e-6) == call
    small.block_table[0] = _allocation(required - normal.total_bytes_per_bank - 1)
    assert ops.rms_norm(x, w, 1e-6) == ("blocked", columns)
    normal.block_table = [_allocation(100000), _allocation(125000, False)]
    assert ops.rms_norm(x, w, 1e-6) == ("blocked", 32)
    normal.block_table.clear()
    small.block_table.clear()
    assert ops.rms_norm(x, w, 1e-6) == call


def test_unit_scale_strict_streaming_guard(allocator, monkeypatch):
    tt, normal, _, _, _ = allocator
    x = _activation(5120)
    required = ops._norm_bytes(5120, False)
    span = -(-(100 * required) // 95)
    normal.block_table = [_allocation(span)]
    tt.rms_norm = lambda arg, **kw: ("native", kw["weight"])
    monkeypatch.setattr(ops, "_blocked_rms_norm", lambda *args: "blocked")
    assert devices.program_l1(None).streaming_limit == required
    assert ops.rms_norm(x, None, 1e-5) == "blocked"
    normal.block_table[0] = _allocation(span + 2)
    assert ops.rms_norm(x, None, 1e-5) == ("native", None)


def test_wormhole_short_statistics_reduction(allocator):
    """Three block statistics use a single read per batch. Four use four reads per batch."""
    _, normal, _, worker, _ = allocator
    worker.arch = "wormhole_b0"
    # At one tile the weighted post holds five BF16 and four FP32 tiles.
    normal.block_table = [_allocation(5 * 2048 + 4 * 4096)]
    l1 = devices.program_l1(None)
    assert ops._block_columns(_activation(65), True, l1) == 32
    with pytest.raises(NotImplementedError, match="45056 bytes"):
        ops._block_columns(_activation(97), True, l1)


def test_l1_output_reservation(allocator, monkeypatch):
    tt, normal, _, _, config = allocator
    x = _activation(4096)
    w = SimpleNamespace(shape=(1, 1, 128, 32))
    mc = SimpleNamespace(buffer_type="L1", is_sharded=lambda: False)
    events = []
    required = ops._norm_bytes(4096)
    addr = required
    reservation = object()

    def reserve(arg, memory_config):
        assert arg is x and memory_config is mc
        normal.block_table.append(_allocation(addr))
        events.append("reserve")
        return reservation

    def release(arg):
        assert arg is reservation
        normal.block_table.clear()
        events.append("release")

    def native(arg, **kwargs):
        assert arg is x
        assert kwargs == {
            "weight": w,
            "epsilon": 1e-5,
            "compute_kernel_config": config,
            "memory_config": mc,
        }
        events.append("native")

    tt.empty_like, tt.deallocate, tt.rms_norm = reserve, release, native
    monkeypatch.setattr(ops, "_blocked_rms_norm", lambda *args: events.append("blocked"))
    ops.rms_norm(x, w, 1e-5, mc)
    assert events == ["reserve", "release", "native"]
    addr -= 1
    ops.rms_norm(x, w, 1e-5, mc)
    assert events[-3:] == ["reserve", "release", "blocked"]
    addr = 4095
    with pytest.raises(NotImplementedError, match="output copy needs 4096 bytes, 4095 available"):
        ops.rms_norm(x, w, 1e-5, mc)
    x.is_sharded = lambda: True
    ops.rms_norm(x, w, 1e-5, mc)
    assert events[-3:] == ["reserve", "release", "native"]


def test_norm_errors(allocator):
    _, normal, _, _, _ = allocator
    x = _activation(7168)
    w = SimpleNamespace(shape=(1, 1, 224, 32))
    with pytest.raises(ValueError, match="positive"):
        ops.rms_norm(_activation(0), None, 1e-6)
    with pytest.raises(ValueError, match="nonempty"):
        ops.norm_weight(None, torch.empty(0))
    with pytest.raises(ValueError, match="weight"):
        ops.rms_norm(x, ops._PartialNormWeight(w, 7167), 1e-6)
    with pytest.raises(ValueError, match="weight"):
        ops.rms_norm(x, SimpleNamespace(shape=(7168,)), 1e-6)
    for dtype, layout in ((torch.float32, "TILE"), (torch.bfloat16, "RM")):
        x.dtype, x.layout = dtype, layout
        with pytest.raises(NotImplementedError, match=r"7168.*requires BF16 TILE"):
            ops.rms_norm(x, w, 1e-6)
    x.dtype, x.layout = torch.bfloat16, "TILE"
    normal.block_table = [_allocation(33279)]
    with pytest.raises(NotImplementedError, match="33280 bytes, 33279 available"):
        ops.rms_norm(x, w, 1e-6)


def test_pairwise_carries_odd_last_sum():
    assert ops._pairwise(list("abcdefg"), lambda a, b: (a, b)) == (
        (("a", "b"), ("c", "d")),
        (("e", "f"), "g"),
    )


@pytest.mark.parametrize("shape, padded", [((1,), (32, 32)), ((2, 3, 65, 129), (2, 3, 96, 160))])
def test_norm_tile_extent(shape, padded):
    assert ops._tile_extent(shape) == padded


@pytest.fixture
def torch_ops(allocator, monkeypatch):
    """Run the device schedule on logical torch tensors, exposing padded tiles for the joins."""
    tt, _, _, _, config = allocator

    def padded(x):
        return torch.nn.functional.pad(x, (0, -x.shape[-1] % 32, 0, -x.shape[-2] % 32))

    def reshape(x, shape, physical=None):
        if physical is not None and math.prod(shape) > x.numel():
            x = padded(x)[..., : shape[-2], : shape[-1]]
        return x.reshape(tuple(shape))

    def reduce(x, dim, keepdim, compute_kernel_config, fast_and_approximate_mode, scalar=None):
        assert x.dtype == torch.float32 and compute_kernel_config is config
        assert fast_and_approximate_mode == (scalar is not None)
        return torch.sum(x, dim=dim, keepdim=keepdim) * (1 if scalar is None else scalar)

    def pre(x, dtype, compute_kernel_config):
        assert dtype == torch.float32 and compute_kernel_config is config
        stats = x.float().square().sum(dim=-1, keepdim=True)
        return torch.nn.functional.pad(stats, (0, 31))

    def post(x, stats, epsilon, weight, compute_kernel_config):
        assert compute_kernel_config is config
        variance = stats[..., : x.shape[-2], :1] / x.shape[-1]
        gamma = 1 if weight is None else weight.flatten()[: x.shape[-1]]
        return (x.float() * torch.rsqrt(variance + epsilon) * gamma).bfloat16()

    monkeypatch.setattr(
        torch.Tensor, "padded_shape", property(lambda x: padded(x).shape), raising=False
    )
    tt.as_tensor = lambda t, dtype, layout, device, memory_config: t.to(dtype)
    tt.reshape = reshape
    tt.clone = torch.clone
    tt.pad = lambda x, shape, start, value: torch.nn.functional.pad(
        x, (0, shape[-1] - x.shape[-1], 0, shape[-2] - x.shape[-2]), value=value
    )
    tt.rms_norm_pre_all_gather, tt.rms_norm_post_all_gather = pre, post
    tt.int32 = tt.uint32 = torch.int32
    tt.scatter = lambda x, dim, index, src: x.scatter(dim, index.long(), src)
    tt.scatter_add = lambda x, dim, index, src: (
        x.float().scatter_add(dim, index.long(), src.float()).to(x.dtype)
        if x.dtype == torch.bfloat16
        else x.scatter_add(dim, index.long(), src)
    )
    tt.gather = lambda x, dim, index: x.gather(dim, index.long())
    tt.argmax = lambda x, dim, keepdim: x.argmax(dim, keepdim).int()
    tt.typecast = lambda x, dtype, **kw: x.to(dtype)
    tt.to_layout = tt.to_memory_config = lambda x, layout: x
    tt.fill_implicit_tile_padding = lambda x, value: x
    tt.slice = lambda x, start, end, **kw: x[
        tuple(slice(a, b) for a, b in zip(start, end, strict=True))
    ]
    tt.concat = torch.cat
    tt.sum, tt.square, tt.add = reduce, torch.square, torch.add
    tt.multiply, tt.divide = torch.multiply, torch.divide
    tt.rsqrt = lambda x, fast_and_approximate_mode: torch.rsqrt(x)
    return tt


@pytest.mark.parametrize("offset", [None, 0.0, 1.0])
@pytest.mark.parametrize("width", [128, 129])
@pytest.mark.parametrize("arch", ["blackhole", "wormhole_b0"])
def test_block_schedule_and_effective_weight(torch_ops, allocator, width, offset, arch):
    allocator[3].arch = arch
    g = torch.Generator().manual_seed(42)
    x = torch.randn(2, 3, 65, width, generator=g).bfloat16()
    x[..., -1] *= 100
    w, gamma = None, 1.0
    if offset is not None:
        raw = torch.randn(width, generator=g).bfloat16()
        weight = ops.norm_weight(None, raw, offset)
        w = weight.sticks if isinstance(weight, ops._PartialNormWeight) else weight
        gamma = (raw.float() + offset).bfloat16().double()
        torch.testing.assert_close(w.flatten()[:width].double(), gamma, rtol=0, atol=0)
        assert not w.flatten()[width:].count_nonzero()
    y = ops._blocked_rms_norm(
        x, w, 1e-5, torch_ops.DRAM_MEMORY_CONFIG, devices.program_l1(None), 32
    )
    ref = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-5) * gamma
    assert x.shape == y.shape
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.double(), ref, rtol=0.004, atol=1e-8)


@pytest.mark.parametrize("offset", [None, 0.0, 1.0])
@pytest.mark.parametrize("height", [1, 65, 513])
@pytest.mark.parametrize("width", [256, 257])
def test_blackhole_chunked_fp32_blocked_norm(torch_ops, allocator, height, width, offset):
    allocator[3].arch = "blackhole"
    g = torch.Generator().manual_seed(99)
    x = torch.randn(2, 1, height, width, generator=g).bfloat16()
    x[..., -1] *= 100
    w, gamma = None, 1.0
    if offset is not None:
        raw = torch.randn(width, generator=g).bfloat16()
        weight = ops.norm_weight(None, raw, offset)
        w = weight.sticks if isinstance(weight, ops._PartialNormWeight) else weight
        gamma = (raw.float() + offset).bfloat16().double()
    y = ops._blocked_rms_norm(
        x, w, 1e-5, torch_ops.DRAM_MEMORY_CONFIG, devices.program_l1(None), 128
    )
    ref = x.double() * torch.rsqrt(x.double().square().mean(-1, keepdim=True) + 1e-5) * gamma
    assert x.shape == y.shape
    assert y.dtype == torch.bfloat16
    torch.testing.assert_close(y.double(), ref, rtol=0.004, atol=1e-8)


def _fp32_weights():
    """Exact and adjacent BF16 midpoints, cancellation near one, and extreme FP32 values."""
    high = torch.arange(0, 0x10000, 37, dtype=torch.int32)
    ties = ((high << 16) + 0x8000).view(torch.float32)
    ties = ties[ties.isfinite()]
    values = torch.cat(
        [
            ties,
            torch.nextafter(ties, -torch.full_like(ties, math.inf)),
            torch.nextafter(ties, torch.full_like(ties, math.inf)),
            torch.linspace(-1.002, -1, 111),
        ]
    )
    return values if len(values) % 32 else values[:-1]


def test_wormhole_fp32_weight_rounding(torch_ops, allocator):
    allocator[3].arch = "wormhole_b0"
    raw = _fp32_weights()
    for offset in (1.0, 1.001, torch.finfo(torch.float32).tiny):
        weight = ops.norm_weight(None, raw, offset)
        sticks = weight.sticks.flatten()
        assert torch.equal(
            sticks[: len(raw)].view(torch.int16), (raw + offset).bfloat16().view(torch.int16)
        )
        assert not sticks[len(raw) :].count_nonzero()


def _sample(shape, eps):
    """Seeded BF16 rows with uneven block energies and cases sensitive to the mean and epsilon."""
    x = torch.randn(shape, generator=torch.Generator().manual_seed(312)).bfloat16()
    width = shape[-1]
    rows = x.reshape(-1, width)
    rows[:, : width // 2] *= 0.03125
    rows[0, -1] = 128
    if len(rows) > 3:
        rows[1].zero_()
        rows[2].fill_(math.sqrt(eps))
        rows[3].zero_()
        rows[3, -1] = 1
    return x


def _poisoned_input(tt, device, host):
    """Put nonzero values in every implicit lane and keep them visible through a physical view."""
    physical_shape = (
        *host.shape[:-2],
        -(-host.shape[-2] // 32) * 32,
        -(-host.shape[-1] // 32) * 32,
    )
    physical = torch.full(physical_shape, 211.0, dtype=torch.bfloat16)
    physical[..., : host.shape[-2], : host.shape[-1]] = host
    tile = tt.from_torch(physical, dtype=tt.bfloat16, layout=tt.TILE_LAYOUT, device=device)
    return tt.reshape(tile, tuple(host.shape), physical_shape), physical


def _assert_oracle(tt, got, x, gamma, eps, mc, *, whole_row=False):
    """Compare with float64 RMSNorm and check constant rows at the kernel's rounding points."""
    assert got.dtype == tt.bfloat16 and got.layout == tt.TILE_LAYOUT
    assert got.memory_config() == mc
    assert tuple(got.shape) == tuple(x.shape)
    assert tuple(got.padded_shape) == (
        *x.shape[:-2],
        -(-x.shape[-2] // 32) * 32,
        -(-x.shape[-1] // 32) * 32,
    )
    tt.synchronize_device(got.device())
    output = tt.to_torch(got).reshape(-1, x.shape[-1])
    y = output.double()
    x = x.double().reshape_as(y)
    normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    ref = normalized * gamma
    assert y.isfinite().all()
    nonzero = ref.any(dim=-1)
    assert not y[~nonzero].count_nonzero()
    error = (y[nonzero] - ref[nonzero]).norm(dim=-1) / ref[nonzero].norm(dim=-1)
    assert (error <= 0.01).all(), error
    constant_input = (x.amax(dim=-1) - x.amin(dim=-1)) == 0
    # BF16 rounding alone can lower PCC when a constant input produces a nearly constant output.
    actual = output[constant_input].view(torch.int16)
    constant_ref = ref[constant_input]
    if whole_row:
        # Stock RMSNorm packs normalized tiles to BF16 before multiplying by gamma.
        constant_ref = normalized[constant_input].bfloat16().double() * gamma
    expected = constant_ref.bfloat16().view(torch.int16)
    both_zero = ((actual | expected) & 0x7FFF) == 0
    assert ((actual == expected) | both_zero).all()
    variable = ~constant_input & (ref.amin(dim=-1) != ref.amax(dim=-1))
    a, b = y[variable], ref[variable]
    a, b = a - a.mean(-1, keepdim=True), b - b.mean(-1, keepdim=True)
    pcc = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1))
    if not (pcc >= 0.9999).all():
        worst = pcc.argmin()
        row = variable.nonzero()[worst].item()
        rounded = ref[row].bfloat16().double()
        rounded_pcc = torch.corrcoef(torch.stack([rounded, ref[row]]))[0, 1]
        relative_l2 = (y[row] - ref[row]).norm() / ref[row].norm()
        mismatches = (y[row] != rounded).count_nonzero().item()
        pytest.fail(
            f"row {row} PCC {pcc[worst]:.10f} < 0.9999, relative L2 {relative_l2:.10f}, "
            f"correctly rounded BF16 PCC {rounded_pcc:.10f}, "
            f"{mismatches}/{x.shape[-1]} elements differ from that rounding"
        )
    return pcc.min().item() if pcc.numel() else 1.0, error.max().item() if error.numel() else 0.0


def test_constant_norm_oracle_checks_rounding_and_signed_zero():
    eps = 1e-6
    x = torch.tensor([[0.0, 0.0], [math.sqrt(eps), math.sqrt(eps)]], dtype=torch.bfloat16)
    gamma = torch.tensor([0.7265625, -0.7265625], dtype=torch.float64)
    output = torch.tensor([[-0.0, 0.0], [0.51171875, -0.51171875]], dtype=torch.bfloat16)
    got = SimpleNamespace(
        dtype=torch.bfloat16,
        layout="tile",
        shape=x.shape,
        padded_shape=(32, 32),
        memory_config=lambda: None,
        device=lambda: None,
    )
    tt = SimpleNamespace(
        bfloat16=torch.bfloat16,
        TILE_LAYOUT=got.layout,
        to_torch=lambda _: output,
        synchronize_device=lambda _: None,
    )
    _assert_oracle(tt, got, x, gamma, eps, None)
    with pytest.raises(AssertionError):
        _assert_oracle(tt, got, x, gamma, eps, None, whole_row=True)
    # Rounding before gamma changes the expected result by one BF16 step.
    output[1] = torch.tensor([0.515625, -0.515625], dtype=torch.bfloat16)
    _assert_oracle(tt, got, x, gamma, eps, None, whole_row=True)
    with pytest.raises(AssertionError):
        _assert_oracle(tt, got, x, gamma, eps, None)


def _observed_norm(monkeypatch, tt, x, weight, eps, mc=None):
    """Run public dispatch and record which implementation actually ran."""
    span = ops.program_l1(x.device())
    path = "whole row"
    blocked = ops._blocked_rms_norm

    def record(*args):
        nonlocal path
        path = "column blocks"
        return blocked(*args)

    with monkeypatch.context() as patch:
        patch.setattr(ops, "_blocked_rms_norm", record)
        y = ops.rms_norm(x, weight, eps, mc)
    footprint = ops._norm_bytes(x.padded_shape[-1], weight is not None)
    print(f"{tuple(x.shape)}: {span}, footprint {footprint}, {path}")
    return y, path


@pytest.mark.device
@pytest.mark.parametrize("width", [4096, 5120, 7168])
@pytest.mark.parametrize("rows", [32, 1])
def test_device_wide_norm(device, monkeypatch, width, rows):
    import ttnn as tt

    eps, mc = 1e-6, tt.DRAM_MEMORY_CONFIG
    host = _sample((1, 1, rows, width), eps)
    x, physical = _poisoned_input(tt, device, host)
    raw = torch.randn(width, generator=torch.Generator().manual_seed(81)).bfloat16()
    weight = ops.norm_weight(device, raw)
    l1 = devices.program_l1(device)
    got, path = _observed_norm(monkeypatch, tt, x, weight, eps)
    pcc, error = _assert_oracle(tt, got, host, raw.double(), eps, mc, whole_row=path == "whole row")
    print(f"{tuple(x.shape)} {path}: min PCC {pcc:.8f}, max relative L2 {error:.8f}")
    if ops._norm_bytes(width) <= l1.physical:
        assert path == "whole row"
        old = tt.rms_norm(
            x,
            weight=weight,
            epsilon=eps,
            compute_kernel_config=ops.compute_config("hifi4"),
            memory_config=mc,
        )
        assert torch.equal(tt.to_torch(got).view(torch.int16), tt.to_torch(old).view(torch.int16))
    else:
        assert path == "column blocks"
    columns = min(2048, ops._block_columns(x, True, l1))
    forced = ops._blocked_rms_norm(x, weight, eps, mc, l1, columns)
    print(f"{tuple(x.shape)}: {l1}, footprint {ops._norm_bytes(width)}, forced blocks of {columns}")
    pcc, error = _assert_oracle(tt, forced, host, raw.double(), eps, mc)
    print(f"{tuple(x.shape)} forced: min PCC {pcc:.8f}, max relative L2 {error:.8f}")
    assert torch.equal(tt.to_torch(tt.reshape(x, x.padded_shape, x.padded_shape)), physical)
    assert torch.equal(tt.to_torch(weight).flatten().view(torch.int16), raw.view(torch.int16))


@pytest.mark.device
@pytest.mark.parametrize("width,offset", [(65, 1.0), (7169, 0.0), (7169, 1.0), (7169, None)])
def test_device_partial_norm(device, monkeypatch, width, offset):
    import ttnn as tt

    eps = 1e-5
    host = _sample((1, 2, 65, width), eps)
    x, physical = _poisoned_input(tt, device, host)
    gamma, weight = 1.0, None
    if offset is not None:
        raw = torch.randn(width, generator=torch.Generator().manual_seed(419)).bfloat16()
        weight = ops.norm_weight(device, raw, offset)
        gamma = (raw.float() + offset).bfloat16()
        sticks = tt.to_torch(weight.sticks).flatten()
        assert torch.equal(sticks[:width].view(torch.int16), gamma.view(torch.int16))
        assert not sticks[width:].count_nonzero()
        for start in range(0, width, 2048):
            end = min(width, start + 2048)
            piece = tt.to_torch(ops._gamma_block(weight.sticks, start, end)).flatten()
            assert torch.equal(piece.view(torch.int16), gamma[start:end].view(torch.int16))
        gamma = gamma.double()
    # Exercise the final DRAM-to-L1 conversion on a blocked partial row as well.
    mc = tt.L1_MEMORY_CONFIG if offset == 0.0 else tt.DRAM_MEMORY_CONFIG
    got, path = _observed_norm(monkeypatch, tt, x, weight, eps, mc)
    _assert_oracle(tt, got, host, gamma, eps, mc, whole_row=path == "whole row")
    assert torch.equal(tt.to_torch(tt.reshape(x, x.padded_shape, x.padded_shape)), physical)


@pytest.mark.device
def test_device_partial_fp32_weight(device):
    """Subtract nearly equal FP32 values before rounding, including both sides of BF16 ties."""
    import ttnn as tt

    offset = 1.001
    values = _fp32_weights()
    weight = ops.norm_weight(device, values, offset)
    sticks = tt.to_torch(weight.sticks).flatten()
    assert torch.equal(
        sticks[: len(values)].view(torch.int16), (values + offset).bfloat16().view(torch.int16)
    )
    assert not sticks[len(values) :].count_nonzero()


@pytest.mark.device
def test_device_norm_under_l1_pressure(device, monkeypatch):
    import ttnn as tt

    if device.arch() != tt.device.Arch.BLACKHOLE:
        pytest.skip("the 5120-wide whole row fits on Blackhole")
    width, eps = 5120, 1e-6
    host = _sample((1, 1, 1, width), eps)
    x, _ = _poisoned_input(tt, device, host)
    raw = torch.linspace(-1, 2, width).bfloat16()
    w = ops.norm_weight(device, raw)
    old = tt.rms_norm(
        x,
        weight=w,
        epsilon=eps,
        compute_kernel_config=ops.compute_config("hifi4"),
        memory_config=tt.DRAM_MEMORY_CONFIG,
    )
    l1 = devices.program_l1(device)
    required = ops._norm_bytes(width)
    assert l1.physical >= required
    banks = tt.get_memory_view(device, tt.BufferType.L1).num_banks
    tiles_per_bank = max(1, (l1.ordinary - required) // 2048 + 1)
    pressure = tt.empty(
        [1, 1, banks * 32, tiles_per_bank * 32],
        dtype=tt.bfloat16,
        layout=tt.TILE_LAYOUT,
        device=device,
        memory_config=tt.L1_MEMORY_CONFIG,
    )
    try:
        for _ in range(2):
            got, route = _observed_norm(monkeypatch, tt, x, w, eps)
            assert route == "column blocks"
            _assert_oracle(tt, got, host, raw.double(), eps, tt.DRAM_MEMORY_CONFIG)
    finally:
        tt.deallocate(pressure)
    got, route = _observed_norm(monkeypatch, tt, x, w, eps)
    assert route == "whole row"
    assert torch.equal(tt.to_torch(got).view(torch.int16), tt.to_torch(old).view(torch.int16))


@pytest.mark.device
@pytest.mark.parametrize("tiles", [1, 4, 64])
def test_device_norm_scratch_bound(device, tiles):
    """Check the pinned factories' peak local storage for separate programs including the joins."""
    import ttnn as tt

    width = 2 * tiles * 32 + 1
    x, _ = _poisoned_input(tt, device, _sample((1, 1, 33, width), 1e-6))
    w = ops.norm_weight(device, torch.ones(width))
    l1 = devices.program_l1(device)
    tt.graph.begin_graph_capture(tt.graph.RunMode.NO_DISPATCH)
    try:
        ops._blocked_rms_norm(x, w.sticks, 1e-6, tt.DRAM_MEMORY_CONFIG, l1, tiles * 32)
    finally:
        trace = tt.graph.end_graph_capture()
    peak = tt.graph.extract_resource_usage_per_core(trace).peak_total
    bound = ops._block_scratch(tiles, width, True, l1)
    if l1.arch == "blackhole" and tiles == 1:
        assert bound == 33_280
    assert 0 < peak <= bound


@pytest.mark.device
@pytest.mark.export
def test_device_export_final_norm(device, export_dir, monkeypatch):
    """Layer-only PCC omits the head. Check the actual final scale independently."""
    import ttnn as tt

    from tensix_runner.export import Export

    ex = Export(export_dir)
    try:
        raw = ex.get(f"{ex.prefix}norm.weight")
        offset = float(ex.model_type in ("qwen3_5", "qwen3_5_text"))
        weight = ops.norm_weight(device, raw, offset)
        eps = ex.text_config["rms_norm_eps"]
        host = _sample((1, 1, 32, len(raw)), eps)
        x, _ = _poisoned_input(tt, device, host)
        y, route = _observed_norm(monkeypatch, tt, x, weight, eps)
        gamma = (raw.float() + offset).bfloat16().double()
        _assert_oracle(
            tt, y, host, gamma, eps, tt.DRAM_MEMORY_CONFIG, whole_row=route == "whole row"
        )
        if route == "whole row":
            old = tt.rms_norm(
                x,
                weight=weight,
                epsilon=eps,
                compute_kernel_config=ops.compute_config("hifi4"),
                memory_config=tt.DRAM_MEMORY_CONFIG,
            )
            assert torch.equal(tt.to_torch(y).view(torch.int16), tt.to_torch(old).view(torch.int16))
    finally:
        ex.close()
