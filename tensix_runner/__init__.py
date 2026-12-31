# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""tensix-runner: Xylolabs' BFP4/BFP8 Hugging Face exports on Tenstorrent Tensix devices through ttnn."""

import os
import sys

__version__ = "0.6.0"

# the Hugging Face namespace of the exports (scripts and the CLI take --repo to override it)
HF_NAMESPACE = "Xylolabs"

# The kernels expect Blackhole's L1 data cache off, TT-NN's default. TT-Metal turns it on for TT_METAL_ENABLE_L1_DATA_CACHE_*,
# so these are removed here, before TT-NN is loaded.
_removed = sorted(k for k in os.environ if k.startswith("TT_METAL_ENABLE_L1_DATA_CACHE"))
if _removed and "ttnn" in sys.modules:  # TT-Metal may have read them already
    raise RuntimeError(f"tensix-runner: unset {', '.join(_removed)}: TT-NN was imported before tensix_runner, and the kernels need the L1 data cache off")
for _name in _removed:
    del os.environ[_name]
if _removed:
    print(f"tensix-runner: removed {', '.join(_removed)} from the environment, its kernels need the L1 data cache off", file=sys.stderr)
