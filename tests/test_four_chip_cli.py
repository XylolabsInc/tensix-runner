# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Exercise the four-chip CLI through mesh creation without importing TT-NN."""

import io
import os
import sys
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tensix_runner import cli, device


class FourChipTests(unittest.TestCase):
    @patch.dict(os.environ, TENSIX_KERNELS="")
    def test_commands_forward_four_chips(self):
        for cmd in ("pcc", "run", "chat", "bench"):
            args = [cmd, "unused", "--chips", "4"]
            if cmd == "run":
                args.insert(2, "hello")
            with self.subTest(cmd=cmd), patch.object(cli, f"cmd_{cmd}", cli._mesh):
                self.assertEqual(cli.main(args), {"chips": 4})

    def test_open_line(self):
        t = MagicMock()
        with patch.dict(sys.modules, ttnn=t):
            mesh = device.open_device(chips=4, trace_region_size=4096)
        t.set_fabric_config.assert_called_once_with(t.FabricConfig.FABRIC_1D)
        t.MeshShape.assert_called_once_with(1, 4)
        t.open_mesh_device.assert_called_once_with(
            t.MeshShape.return_value, l1_small_size=24576, trace_region_size=4096
        )
        self.assertIs(mesh, t.open_mesh_device.return_value)

    def test_reject_bad_combinations(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            cli.main(["bench", "unused", "--chips", "3"])
        with self.assertRaisesRegex(SystemExit, "--kernels"):
            cli._mesh(SimpleNamespace(chips=4, kernels="/unused"))
        with (
            patch.dict(sys.modules, ttnn=MagicMock()),
            self.assertRaisesRegex(ValueError, "--device-id"),
        ):
            device.open_device(device_id=1, chips=4)

    def test_existing_choices(self):
        with patch.object(cli, "cmd_bench", cli._mesh), patch.dict(os.environ, TENSIX_KERNELS=""):
            self.assertEqual(cli.main(["bench", "unused"]), {})
            self.assertEqual(cli.main(["bench", "unused", "--chips", "2"]), {"chips": 2})
