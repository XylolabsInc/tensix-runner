# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Download layout and command line checks with Hugging Face calls stubbed."""

from argparse import Namespace
from unittest.mock import Mock

import huggingface_hub
import pytest
from huggingface_hub.utils import filter_repo_objects

from tensix_runner import cli, export


@pytest.mark.parametrize(
    ("files", "variant", "selected", "folder"),
    [
        (["README.md", "quant4.json"], None, ["README.md", "quant4.json"], None),
        (["quant4.json", "bfp4/quant4.json"], None, ["bfp4/quant4.json", "quant4.json"], None),
        (["bfp4/quant4.json", "bfp8/quant4.json"], "bfp4", ["bfp4/quant4.json"], "bfp4"),
        (["bfp4/quant4.json", "bfp8/quant4.json"], "bfp4/", ["bfp4/quant4.json"], "bfp4"),
        (["bfp8/quant4.json", "archive/old/quant4.json"], None, ["bfp8/quant4.json"], "bfp8"),
    ],
)
def test_download_layout(files, variant, selected, folder):
    assert cli._download_layout(files, variant) == (selected, folder)


@pytest.mark.parametrize(
    ("files", "variant", "message"),
    [
        (
            ["bfp8/quant4.json", "bfp4/quant4.json"],
            None,
            "Choose an export folder with --variant (bfp4, bfp8).",
        ),
        (
            ["bfp8/quant4.json", "bfp4/quant4.json"],
            "bf16",
            "Unknown variant 'bf16'. Available export folders are bfp4, bfp8.",
        ),
        (["quant4.json"], "bfp4", "Unknown variant 'bfp4'. This repo has one export at its root."),
        (
            ["README.md", "bfp4/config.json"],
            None,
            "No export found. Expected quant4.json at the root or in a top-level folder.",
        ),
        (
            ["archive/bfp4/quant4.json"],
            None,
            "No export found. Expected quant4.json at the root or in a top-level folder.",
        ),
    ],
)
def test_download_layout_errors(files, variant, message):
    with pytest.raises(SystemExit) as error:
        cli._download_layout(files, variant)
    assert str(error.value) == message


@pytest.fixture
def hub(monkeypatch):
    api = Mock()

    def snapshot(_repo, *, local_dir, allow_patterns=None):
        for name in filter_repo_objects(
            api.list_repo_files.return_value, allow_patterns=allow_patterns
        ):
            target = local_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        return str(local_dir)

    snapshot_download = Mock(side_effect=snapshot)
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return api.list_repo_files, snapshot_download


def test_download_root_snapshot(hub, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    list_repo_files, snapshot_download = hub
    list_repo_files.return_value = ["quant4.json"]

    assert cli.cmd_download(Namespace(name="model", repo=None, dir=None, variant=None)) == 0

    list_repo_files.assert_called_once_with("Xylolabs/model")
    root = tmp_path / "exports/model"
    snapshot_download.assert_called_once_with(
        "Xylolabs/model", local_dir=root, allow_patterns=["quant4.json"]
    )
    assert capsys.readouterr().out == f"Xylolabs/model -> {root}\n"


def test_download_folder_snapshot(hub, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    list_repo_files, snapshot_download = hub
    list_repo_files.return_value = ["bfp4/quant4.json", "bfp8/quant4.json"]
    args = Namespace(name="model", repo="org/other", dir="custom", variant="bfp4/")

    assert cli.cmd_download(args) == 0

    list_repo_files.assert_called_once_with("org/other")
    root = tmp_path / "custom"
    snapshot_download.assert_called_once_with(
        "org/other", local_dir=root, allow_patterns=["bfp4/quant4.json"]
    )
    assert capsys.readouterr().out == f"org/other -> {root / 'bfp4'}\n"


def test_download_layout_error_skips_snapshot(hub):
    list_repo_files, snapshot_download = hub
    list_repo_files.return_value = ["bfp4/quant4.json", "bfp8/quant4.json"]

    with pytest.raises(SystemExit):
        cli.cmd_download(Namespace(name="model", repo=None, dir=None, variant=None))

    list_repo_files.assert_called_once_with("Xylolabs/model")
    snapshot_download.assert_not_called()


def test_download_cli_accepts_variant(monkeypatch):
    cmd_download = Mock(return_value=0)
    monkeypatch.setattr(cli, "cmd_download", cmd_download)

    assert cli.main(["download", "model", "--variant", "bfp4"]) == 0
    cmd_download.assert_called_once()
    assert cmd_download.call_args.args[0].variant == "bfp4"


@pytest.mark.parametrize(
    "name",
    ["/model", "nested/../model", "nested/./model", "nested//model", "C:/model", r"a\model"],
)
def test_invalid_repository_paths_stop_before_download(hub, tmp_path, name):
    list_repo_files, download = hub
    list_repo_files.return_value = ["quant4.json", name]
    download.side_effect = AssertionError("snapshot received an invalid repository path")
    args = Namespace(name="model", repo=None, dir=tmp_path, variant=None)
    with pytest.raises(SystemExit, match="repository-relative"):
        cli.cmd_download(args)
    download.assert_not_called()


@pytest.mark.parametrize("variant", ["/bfp4", "nested/../bfp4", "bfp4//"])
def test_invalid_variants_stop_before_download(hub, tmp_path, variant):
    list_repo_files, download = hub
    list_repo_files.return_value = ["bfp4/quant4.json"]
    with pytest.raises(SystemExit, match="repository-relative"):
        cli.cmd_download(Namespace(name="model", repo=None, dir=tmp_path, variant=variant))
    download.assert_not_called()


def test_download_selects_variant_metacharacters_literally(hub, tmp_path):
    list_repo_files, download = hub
    selected = "export[m]*/quant4.json"
    files = [selected, "exportmixed/quant4.json", "export[m]*-extra/quant4.json"]
    list_repo_files.return_value = files

    def snapshot(_repo, *, local_dir, allow_patterns):
        assert list(filter_repo_objects(files, allow_patterns=allow_patterns)) == [selected]
        target = local_dir / selected
        target.parent.mkdir()
        target.touch()
        return str(local_dir)

    download.side_effect = snapshot
    assert (
        cli.cmd_download(Namespace(name="model", repo=None, dir=tmp_path, variant="export[m]*"))
        == 0
    )


@pytest.mark.parametrize("when", ["before download", "before load"])
@pytest.mark.parametrize("link", ["root", "ancestor", "file"])
def test_download_rejects_symlinks(hub, tmp_path, monkeypatch, when, link):
    list_repo_files, download = hub
    files = ["releases/mixed/config.json", "releases/mixed/text_encoder/tensix_pack.json"]
    list_repo_files.return_value = files
    root = tmp_path / "download"
    other = tmp_path / "outside"
    other.mkdir()
    (other / "config.json").touch()
    load = Mock()
    monkeypatch.setattr(export, "Export", load)

    def install_symlink():
        if link == "root":
            root.symlink_to(other, target_is_directory=True)
        elif link == "ancestor":
            root.mkdir()
            (root / "releases").symlink_to(other, target_is_directory=True)
        else:
            target = root / files[0]
            target.parent.mkdir(parents=True)
            target.symlink_to(other / "config.json")

    def snapshot(_repo, *, local_dir, **_kw):
        install_symlink()
        return str(local_dir)

    if when == "before download":
        install_symlink()
        download.side_effect = AssertionError("snapshot received a symlinked download path")
    else:
        download.side_effect = snapshot
    args = Namespace(name="model", repo=None, dir=root, variant="releases/mixed")
    with pytest.raises(SystemExit, match="download path"):
        cli.cmd_download(args)
    assert download.call_count == (when == "before load")
    load.assert_not_called()


def test_download_rejects_symlink_in_hub_metadata(hub, tmp_path):
    list_repo_files, download = hub
    list_repo_files.return_value = ["quant4.json"]
    cache = tmp_path / ".cache" / "huggingface" / "download"
    cache.mkdir(parents=True)
    (cache / "quant4.json.lock").symlink_to(tmp_path / "outside")
    args = Namespace(name="model", repo=None, dir=tmp_path, variant=None)
    with pytest.raises(SystemExit, match="download path"):
        cli.cmd_download(args)
    download.assert_not_called()


def test_index_at_root_still_wins_over_nested_image(hub, tmp_path, monkeypatch):
    list_repo_files, _ = hub
    files = [
        "config.json",
        "model.safetensors.index.json",
        "releases/mixed/config.json",
        "releases/mixed/text_encoder/tensix_pack.json",
    ]
    list_repo_files.return_value = files
    for name in files:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    load = Mock()
    monkeypatch.setattr(export, "Export", load)
    args = Namespace(name="model", repo=None, dir=tmp_path, variant=None)
    assert cli.cmd_download(args) == 0
    load.assert_called_once_with(tmp_path)

    args.variant = "releases/mixed"
    load.reset_mock()
    assert cli.cmd_download(args) == 0
    load.assert_called_once_with(tmp_path / args.variant)
