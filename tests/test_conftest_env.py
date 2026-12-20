# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Environment selection before TT-NN initializes the device runtime."""

from conftest import apply_device_env, apply_simulator_env

NAME = "TT_METAL_DISABLE_SFPLOADMACRO"


def test_simulator_sets_the_variable():
    env = {"TT_METAL_SIMULATOR": "/x/libttsim.so"}
    apply_simulator_env(env)
    assert env[NAME] == "1"


def test_no_simulator_leaves_it_unset():
    for env in ({}, {"TT_METAL_SIMULATOR": ""}):
        apply_simulator_env(env)
        assert NAME not in env


def test_an_existing_value_is_kept():
    env = {"TT_METAL_SIMULATOR": "/x/libttsim.so", NAME: "0"}
    apply_simulator_env(env)
    assert env[NAME] == "0"


def test_native_packing_uses_one_physical_device_by_default():
    for env, expected in (({}, "0"), ({"TENSIX_DEVICE_ID": "2"}, "2")):
        apply_device_env(env)
        assert env["TT_VISIBLE_DEVICES"] == expected


def test_explicit_visibility_and_simulator_are_preserved():
    for env in (
        {"TT_VISIBLE_DEVICES": "3", "TENSIX_DEVICE_ID": "0"},
        {"TT_VISIBLE_DEVICES": "2,3"},
        {"TT_METAL_SIMULATOR": "/x/libttsim.so"},
    ):
        original = env.copy()
        apply_device_env(env)
        assert env == original
