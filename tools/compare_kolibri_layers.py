# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Compares two layers of Kolibri-1.1 (Bienenelfe-1.1) on the chips with the PyTorch reference.

Compares Tensix device layer outputs from `tensix_runner.models.kolibri.Kolibri` against the
plain PyTorch FP32 reference (`tensix_runner.models.kolibri_ref.KolibriRefModel`) on two layers
of the real exported weights (for example `--layers 0,4` for a sliding dense layer + indexed MoE
layer, or `--layers 4,9` for a KV-donor indexed MoE layer + KV-sharing indexed MoE layer).

Only the selected layers are loaded onto CPU (FP32 reference) and onto the Blackhole mesh
(BFP8 weights, shard by shard through `Export` / `host_memory.safe_open`), which keeps host
memory and load time small.

Example:
    python tools/compare_kolibri_layers.py /path/to/bienenelfe-1.1-bfp8 \\
        --layers 4,9 --chips 4 --max-seq 256 --prefill 32 --decode 4 \\
        --kernels /path/to/tensix-kernels
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from tensix_runner import kernels, pcc
from tensix_runner.device import open_device
from tensix_runner.export import Export
from tensix_runner.models.kolibri import Config, Kolibri
from tensix_runner.models.kolibri_ref import KolibriRefModel


def _parse_layers(spec: str) -> list[int]:
    layers = sorted({int(tok.strip()) for tok in spec.split(",") if tok.strip()})
    if not layers:
        raise ValueError("--layers must list at least one layer index")
    return layers


def _to_device_rows(x_2d: torch.Tensor, device):
    import ttnn

    t = x_2d.to(torch.bfloat16).reshape(1, 1, x_2d.shape[0], x_2d.shape[1]).contiguous()
    return ttnn.from_torch(
        t,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _from_device_rows(t, rows: int, dim: int) -> torch.Tensor:
    import ttnn

    out = ttnn.to_torch(t).float().reshape(-1, dim)
    return out[:rows].contiguous()


def compare_layers(
    export_path: str,
    layers: list[int],
    *,
    chips: int = 4,
    max_seq: int = 256,
    prefill: int = 32,
    decode: int = 4,
    kernels_path: str | None = None,
    prompt_ids: str | None = None,
    min_pcc: float = 0.99,
) -> dict[str, dict[str, float]]:
    import ttnn

    total_tokens = prefill + decode
    if total_tokens > max_seq:
        raise ValueError(f"prefill + decode ({total_tokens}) exceeds max_seq ({max_seq})")

    ex = Export(export_path)
    try:
        cfg = Config(ex.text_config)
        cfg.check_max_seq(max_seq)
        for i in layers:
            src = cfg.kv_source(i)
            if src != i and src not in layers:
                raise ValueError(
                    f"layer {i} borrows KV from layer {src}; include {src} in --layers "
                    f"(e.g. --layers {src},{i})"
                )

        tokens = pcc.prompt_tokens(ex, total_tokens, prompt_ids)
        token_tensor = torch.tensor(tokens, dtype=torch.long)

        t0 = time.monotonic()
        print(f"Loading FP32 reference for layers {layers} from {export_path}...", flush=True)
        ref = KolibriRefModel.from_export(ex, layer_ids=layers, include_head=False)
        with torch.no_grad():
            ref_emb = ref.embed_tokens(token_tensor).float()
            ref_res = ref(
                token_tensor,
                return_layer_outputs=True,
                return_routing=True,
            )
        ref_outputs = ref_res["layer_outputs"]
        ref_routing = ref_res["routing"]
        print(f"FP32 reference done in {time.monotonic() - t0:.1f} s.", flush=True)

        if kernels_path:
            kernels.enable(kernels_path)
        else:
            kernels.enable()  # honors TENSIX_KERNELS if set
        use_kernels = kernels.enabled()
        device = open_device(chips=chips)
        try:
            t1 = time.monotonic()
            print(
                f"Loading Kolibri layers {layers} onto {chips} chip(s) "
                f"(kernels={use_kernels}, max_seq={max_seq})...",
                flush=True,
            )
            model = Kolibri(ex, device, max_seq=max_seq, layers=layers, head=False)
            print(f"Device load done in {time.monotonic() - t1:.1f} s.", flush=True)

            # Prefill through the selected layers in chain, recording each layer's output.
            # HfRope.prefill(start, n) requires a tile-aligned row count (multiple of 32).
            prefill_pad = -(-prefill // 32) * 32
            emb_pre = ref_emb[:prefill]
            if prefill_pad > prefill:
                emb_pre = torch.nn.functional.pad(emb_pre, (0, 0, 0, prefill_pad - prefill))
            x_dev = _to_device_rows(emb_pre, device)
            cos, sin = model.rope.prefill(0, prefill_pad)
            model.prefill_kv.clear()
            dev_prefill: dict[int, torch.Tensor] = {}
            try:
                for i in layers:
                    x_dev = model.layers[i].prefill(x_dev, cos, sin)
                    dev_prefill[i] = _from_device_rows(x_dev, prefill, cfg.dim)
            finally:
                ttnn.deallocate(cos)
                ttnn.deallocate(sin)
                for ts in model.prefill_kv.values():
                    for t in ts:
                        ttnn.deallocate(t)
                model.prefill_kv.clear()
                ttnn.deallocate(x_dev)

            # Decode steps through the selected layers on the KV caches populated by prefill.
            dev_decode: dict[int, list[torch.Tensor]] = {i: [] for i in layers}
            for step in range(decode):
                pos = prefill + step
                x_step = _to_device_rows(ref_emb[pos : pos + 1], device)
                cur, idx = model.position(pos)
                mcs = model.decode_configs(1)
                d_cos, d_sin = model.rope.decode(idx, mcs["rope"])
                try:
                    for i in layers:
                        x_step = model.layers[i].decode(x_step, d_cos, d_sin, cur, mcs)
                        dev_decode[i].append(_from_device_rows(x_step, 1, cfg.dim))
                finally:
                    ttnn.deallocate(d_cos)
                    ttnn.deallocate(d_sin)
                    ttnn.deallocate(cur)
                    ttnn.deallocate(idx)
                    ttnn.deallocate(x_step)

            # Report per-layer prefill and decode PCC / max abs diff.
            summary: dict[str, dict[str, float]] = {}
            failed = False
            for i in layers:
                ref_pre = ref_outputs[i][:prefill]
                pre_pcc = pcc.pcc(dev_prefill[i], ref_pre)
                pre_max = float((dev_prefill[i] - ref_pre).abs().max().item())

                dec_cat = torch.cat(dev_decode[i], dim=0) if decode > 0 else torch.empty(0, cfg.dim)
                ref_dec = ref_outputs[i][prefill:total_tokens]
                dec_pcc = pcc.pcc(dec_cat, ref_dec) if decode > 0 else 1.0
                dec_max = float((dec_cat - ref_dec).abs().max().item()) if decode > 0 else 0.0

                kind = "indexed" if cfg.is_sparse_attn(i) else "sliding"
                kv_tag = "own-KV" if cfg.kv_source(i) == i else f"KV<-{cfg.kv_source(i)}"
                mlp_tag = "dense" if cfg.is_dense_mlp(i) else "MoE"
                print(
                    f"layer {i:2d} ({kind}, {kv_tag}, {mlp_tag}): "
                    f"prefill PCC={pre_pcc:.6f} max_diff={pre_max:.4f} | "
                    f"decode PCC={dec_pcc:.6f} max_diff={dec_max:.4f}",
                    flush=True,
                )
                if i in ref_routing:
                    print(
                        f"  layer {i:2d} ref router top-{cfg.k} (token 0): "
                        f"{ref_routing[i][0][0].tolist()}",
                        flush=True,
                    )
                summary[str(i)] = {
                    "prefill_pcc": pre_pcc,
                    "prefill_max_diff": pre_max,
                    "decode_pcc": dec_pcc,
                    "decode_max_diff": dec_max,
                }
                if pre_pcc < min_pcc or (decode > 0 and dec_pcc < min_pcc):
                    failed = True
            if failed:
                raise SystemExit(f"One or more layers fell below --min-pcc {min_pcc}")
            return summary
        finally:
            if chips > 1 and hasattr(ttnn, "close_mesh_device"):
                ttnn.close_mesh_device(device)
            else:
                ttnn.close_device(device)
    finally:
        ex.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare Kolibri-1.1 Tensix device layer outputs against FP32 reference."
    )
    parser.add_argument("export", help="Path to exported BFP8 Kolibri-1.1 checkpoint directory")
    parser.add_argument(
        "--layers",
        default="4,9",
        help="Comma-separated layer indices to compare (default: 4,9 = KV donor + KV borrower)",
    )
    parser.add_argument("--chips", type=int, default=4, help="Mesh chip count (default: 4)")
    parser.add_argument(
        "--max-seq", type=int, default=256, help="Allocated KV cache length (<= 2176, default: 256)"
    )
    parser.add_argument("--prefill", type=int, default=32, help="Prefill token count (default: 32)")
    parser.add_argument("--decode", type=int, default=4, help="Decode token count (default: 4)")
    parser.add_argument(
        "--kernels",
        default=None,
        help="Path to tensix-kernels checkout (otherwise uses TENSIX_KERNELS if set)",
    )
    parser.add_argument(
        "--prompt-ids",
        default=None,
        help="Optional comma-separated token IDs or @path.json (overrides default prompt)",
    )
    parser.add_argument(
        "--min-pcc",
        type=float,
        default=0.99,
        help="Minimum acceptable PCC threshold (default: 0.99)",
    )
    args = parser.parse_args(argv)
    compare_layers(
        args.export,
        _parse_layers(args.layers),
        chips=args.chips,
        max_seq=args.max_seq,
        prefill=args.prefill,
        decode=args.decode,
        kernels_path=args.kernels,
        prompt_ids=args.prompt_ids,
        min_pcc=args.min_pcc,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
