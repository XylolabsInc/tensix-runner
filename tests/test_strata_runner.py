# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Host-side unit tests for `tensix_runner.strata` 4-chip Blackhole TP4+EP4 runners and packers."""

from pathlib import Path

from tensix_runner.strata import (
    bh_kda_mla,
    bh_tp4_ops,
    glm53_runner,
    ling32_runner,
    pack_glm53_mckp,
    pack_qwen38_full,
    paths,
    prepack_bfp4_bh_ep4,
    prepack_glm53_bh_ep4,
    qwen38_runner,
    transcode_ling32_strata,
)


def test_paths_respect_env_and_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("TENSIX_KERNELS", str(tmp_path / "tk"))
    monkeypatch.setenv("TENSIX_MGD_DIR", str(tmp_path / "mgds"))
    monkeypatch.setenv("TENSIX_1X4_MGD", str(tmp_path / "custom_1x4.textproto"))
    monkeypatch.setenv("TENSIX_STRATA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TENSIX_STRATA_STORE", str(tmp_path / "stores"))
    monkeypatch.setenv("TENSIX_STRATA_RESULTS", str(tmp_path / "results"))

    assert paths.kernels_root() == str(tmp_path / "tk")
    assert paths.mesh_graph_descriptor_dir() == str(tmp_path / "mgds")
    assert paths.default_1x4_mgd() == str(tmp_path / "custom_1x4.textproto")
    assert paths.default_1x4_mgd("/override/a.textproto") == "/override/a.textproto"
    assert paths.default_cache_dir("s0") == str(tmp_path / "cache" / "s0")
    assert paths.default_cache_dir("s0", tmp_path / "alt") == str(tmp_path / "alt" / "s0")
    assert paths.default_store_dir("m") == str(tmp_path / "stores" / "m")
    assert paths.default_results_path("out.json") == str(tmp_path / "results" / "out.json")


def test_stage_specs_across_modes(tmp_path):
    for mod, n_layers in ((qwen38_runner, 48), (ling32_runner, 42), (glm53_runner, 45)):
        tp4 = mod.build_stage_specs(
            "tp4ep4", cache_dir=str(tmp_path), mgd_override="m1x4.textproto"
        )
        assert len(tp4) == 1
        assert tp4[0]["visible"] == "0,1,2,3"
        assert tp4[0]["layers"] == list(range(n_layers))
        assert tp4[0]["mgd"] == "m1x4.textproto"
        assert Path(tp4[0]["cache"]).parent == tmp_path

        tp2 = mod.build_stage_specs(
            "tp2pp2", cache_dir=str(tmp_path), mgd_override="m1x2.textproto"
        )
        assert len(tp2) == 2
        assert tp2[0]["layers"] + tp2[1]["layers"] == list(range(n_layers))
        assert tp2[0]["has_embed"] and tp2[1]["has_head"]

        pp4 = mod.build_stage_specs("pp4", cache_dir=str(tmp_path), mgd_override="m1x1.textproto")
        assert len(pp4) == 4
        assert [layer for s in pp4 for layer in s["layers"]] == list(range(n_layers))
        assert pp4[0]["has_embed"] and pp4[-1]["has_head"]


def test_strata_modules_have_no_hardcoded_tmp_paths():
    mods = (
        paths,
        bh_tp4_ops,
        bh_kda_mla,
        qwen38_runner,
        ling32_runner,
        glm53_runner,
        pack_glm53_mckp,
        pack_qwen38_full,
        prepack_bfp4_bh_ep4,
        prepack_glm53_bh_ep4,
        transcode_ling32_strata,
    )
    for mod in mods:
        txt = Path(mod.__file__).read_text(encoding="utf-8")
        assert '"/tmp/' not in txt and "'/tmp/" not in txt, mod.__name__
        for placeholder in (
            "STRATA_ROOT",
            "STRATA_VENDOR_DIR",
            "STRATA_KERNELS_DIR",
            "TENSIX_ROOT",
        ):
            assert placeholder not in txt, (mod.__name__, placeholder)


def test_strata_round6_exports_and_prepack_signature():
    import inspect

    for sym in (
        "reduce_add_mesh",
        "all_gather_mesh",
        "reduce_add_rmsnorm_mesh",
        "decode_local_max16_host",
    ):
        assert callable(getattr(bh_tp4_ops, sym)), sym
    assert hasattr(bh_kda_mla.BlackholeSinkhornMHC, "inject_reduce4")
    sig = inspect.signature(prepack_bfp4_bh_ep4.prepack_one)
    assert "gu_ps" in sig.parameters
    assert sig.parameters["gu_ps"].default == 1
