# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Which all-gather op runs on which mesh, with TT-NN replaced by a recorder."""

import sys
from types import SimpleNamespace

import pytest

from tensix_runner import ccl


@pytest.fixture
def gathers(monkeypatch):
    """gathers(chips, fabric, closed) runs two gathers and returns the recorded TT-NN calls."""
    monkeypatch.setattr(ccl, "_SEMAPHORES", {})
    calls = []
    made = iter(range(100))
    tt = SimpleNamespace(
        FabricConfig=SimpleNamespace(FABRIC_1D="line", FABRIC_1D_RING="ring"),
        Topology=SimpleNamespace(Ring="Ring", Linear="Linear"),
        CoreCoord=lambda x, y: (x, y),
        CoreRange=lambda a, b: (a, b),
        CoreRangeSet=frozenset,
        create_global_semaphore=lambda device, cores, value: next(made),
        all_gather=lambda t, **kw: calls.append(("all_gather", kw)),
        experimental=SimpleNamespace(all_gather_async=lambda t, **kw: calls.append(("async", kw))),
    )
    monkeypatch.setitem(sys.modules, "ttnn", tt)

    def run(chips, fabric, closed=True, width=2048):
        tt.get_fabric_config = lambda device: fabric
        tt.get_usable_topology = lambda t, wanted, axis: (
            wanted if closed and axis == 1 else "Linear"
        )
        device = SimpleNamespace(
            id=lambda: 0,
            get_num_devices=lambda: chips,
            shape=(1, chips),
            compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10),
        )
        tensor = SimpleNamespace(device=lambda: device, padded_shape=(1, 1, 32, width))
        for _ in range(2):
            ccl.all_gather(tensor, dim=3, memory_config="l1", num_links=2)
        return calls

    return run


def test_ring_of_four_signals_behind_the_data(gathers):
    calls = gathers(4, "ring")
    assert [name for name, _ in calls] == ["async", "async"]
    used = [[*kw["multi_device_global_semaphore"], kw["barrier_semaphore"]] for _, kw in calls]
    assert len({s for row in used for s in row}) == 6  # consecutive gathers share no semaphore


@pytest.mark.parametrize("chips,fabric", [(1, "ring"), (2, "ring"), (3, "ring"), (4, "line")])
def test_other_meshes_keep_all_gather(gathers, chips, fabric):
    assert [name for name, _ in gathers(chips, fabric)] == ["all_gather", "all_gather"]


@pytest.mark.parametrize("width,workers", [(2048, 1), (2080, None)])
def test_one_worker_a_link_up_to_64_tiles(gathers, width, workers):
    calls = gathers(4, "ring", width=width)
    assert [kw.get("num_workers_per_link") for _, kw in calls] == [workers, workers]


def test_ring_fabric_without_a_closing_link_keeps_all_gather(gathers):
    assert [name for name, _ in gathers(4, "ring", closed=False)] == ["all_gather", "all_gather"]


def test_switch_goes_back_to_all_gather(gathers, monkeypatch):
    monkeypatch.setenv("TENSIX_CCL_ASYNC_GATHER", "0")
    assert [name for name, _ in gathers(4, "ring")] == ["all_gather", "all_gather"]
