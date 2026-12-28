# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Pebble's local upstream model with a PyTorch substitute for mamba_ssm.Mamba2.

The CPU reference runs modeling_pebble.py's own norms, blocks, head and forward.
Only the imported Mamba2 class is replaced. Its fused scan and incremental kernels
are checked by the optional upstream dependency test.
"""

import builtins
import importlib.util
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


class TorchMamba2(nn.Module):
    """Float32 selective recurrence for the Mamba2 constructor used by Pebble."""

    def __init__(self, d_model, d_state, d_conv, expand, headdim, use_mem_eff_path):
        super().__init__()
        self.inner, self.head_dim, self.state_dim = d_model * expand, headdim, d_state
        self.heads = self.inner // self.head_dim
        channels = self.inner + 2 * self.state_dim
        self.in_proj = nn.Linear(d_model, self.inner + channels + self.heads, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, d_conv, groups=channels, padding=d_conv - 1)
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.norm = nn.RMSNorm(self.inner, eps=1e-5)
        self.out_proj = nn.Linear(self.inner, d_model, bias=False)

    def sequence(self, hidden):
        """Evaluate a full prefix and return the last recurrence state and raw convolution window."""
        batch, length, _ = hidden.shape
        gate, conv, dt = self.in_proj(hidden).split(
            (self.inner, self.conv1d.in_channels, self.heads), dim=-1
        )
        conv = conv.transpose(1, 2)
        history = self.conv1d.kernel_size[0] - 1
        window = F.pad(conv, (history, 0))[..., -history:]
        conv = F.silu(self.conv1d(conv)[..., :length]).transpose(1, 2)
        x, b, c = conv.split((self.inner, self.state_dim, self.state_dim), dim=-1)
        x = x.unflatten(-1, (self.heads, self.head_dim))
        steps = F.softplus(dt + self.dt_bias)
        decay = torch.exp(-steps * self.A_log.exp())
        state = hidden.new_zeros(batch, self.heads, self.head_dim, self.state_dim)
        outputs = []
        for t in range(length):
            write = torch.einsum("bhp,bn,bh->bhpn", x[:, t], b[:, t], steps[:, t])
            state = decay[:, t, :, None, None] * state + write
            read = torch.einsum("bhpn,bn->bhp", state, c[:, t])
            outputs.append(read + self.D[None, :, None] * x[:, t])
        y = torch.stack(outputs, dim=1).flatten(-2)
        return self.out_proj(self.norm(y * F.silu(gate))), state, window

    def forward(self, hidden):
        return self.sequence(hidden)[0]


def upstream(root, mamba=TorchMamba2):
    """Import the two source files in place, without a download, cache copy or global stub."""

    def load(name, importer):
        path = root / f"{name}.py"
        if not path.is_file():
            raise FileNotFoundError(f"Pebble PCC requires {path}")
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        module.__dict__["__builtins__"] = {**vars(builtins), "__import__": importer}
        # Execute the original Python, including its relative config import.
        exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
        return module

    config = load("configuration_pebble", builtins.__import__)

    def import_local(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 1 and name == "configuration_pebble":
            return config
        if level == 0 and name == "mamba_ssm" and mamba is not None:
            return SimpleNamespace(Mamba2=mamba)
        return builtins.__import__(name, globals, locals, fromlist, level)

    return load("modeling_pebble", import_local)


def load_reference(export, layers=None):
    """Read each parameter by the original model's name, with upstream's tied head."""
    source = upstream(export.root)
    config = dict(export.config)
    if layers:
        config["num_hidden_layers"] = max(layers) + 1
    cfg = source.PebbleConfig(**config)
    with torch.device("meta"):
        model = source.PebbleForCausalLM(cfg)
    values = {}
    for name in model.state_dict():
        if name == "lm_head.weight" and cfg.tie_word_embeddings:
            values[name] = values["wte.weight"]
        else:
            values[name] = export.get(name).float()
    model.load_state_dict(values, assign=True, strict=True)
    model.tie_weights()
    return model.eval()
