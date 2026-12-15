# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Per-layer and end-to-end checks of Ming-Image on a device against a reference capture.

Each check feeds the reference input of a layer to the device layer and compares the output by
PCC (and, for MoE layers, the chosen expert ids row by row). `e2e` runs the whole pipeline from
the prompt and compares the conditioning, final latent and RGBA bytes (PCC and PSNR).

    python -m tools.ming_image.device_check --bundle DIR --reference CASE mllm --layers 0,1,5
    ... connector | dit --blocks context_refiner.0,layers.0 | vae | e2e
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from tensix_runner import ops
from tensix_runner.models.ming_image.bundle import MingBundle


def pcc(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def psnr(a, b, peak=255.0):
    mse = float(((a.double() - b.double()) ** 2).mean())
    return math.inf if mse == 0 else 10 * math.log10(peak * peak / mse)


def rows_of(tensor, rows):
    import ttnn

    return ttnn.to_torch(tensor).float().reshape(-1, tensor.shape[-1])[:rows]


def upload(device, value, rows=None):
    """[n, w] host rows to a tiled BF16 [1, 1, padded(n), w] device tensor (zero tail)."""
    import ttnn

    from tensix_runner.models.ming_image.mllm import padded

    value = value.reshape(-1, value.shape[-1])
    n = padded(value.shape[0]) if rows is None else rows
    full = torch.zeros(n, value.shape[-1], dtype=torch.bfloat16)
    full[: value.shape[0]] = value.to(torch.bfloat16)
    return ttnn.as_tensor(
        full.reshape(1, 1, n, -1),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


class Report:
    def __init__(self, out):
        self.out, self.rows = out, []

    def add(self, name, **values):
        values = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in values.items()}
        self.rows.append({"check": name, **values})
        print(json.dumps(self.rows[-1]), flush=True)

    def save(self, extra):
        if self.out:
            Path(self.out).write_text(json.dumps({**extra, "checks": self.rows}, indent=2) + "\n")


def check_mllm(device, bundle, ref, layers, report, moe_input=False):
    from tensix_runner.models.ming_image.condition import Conditioning, layout

    cond = Conditioning(bundle, device, mllm_layers=layers, connector=False)
    ids = ref["text.ids"].tolist()
    c = bundle.mllm.config
    text_rows = ids.index(c["image_start_token"])
    request = layout(
        ids[:text_rows], c["image_patch_token"], c["image_start_token"], c["image_end_token"]
    )
    assert request.ids == ids, "prompt layout differs from the reference ids"
    positions = torch.tensor([request.t_positions, request.t_positions, request.w_positions])
    report.add("mllm.positions", exact=bool(torch.equal(positions, ref["mllm.positions"].long())))
    n = len(ids)
    embedded = cond.embed(request)
    report.add("mllm.embedding", pcc=pcc(rows_of(embedded, n), ref["mllm.embedding"].float()))
    rope = cond.mllm.rope.rows(request.t_positions, request.w_positions)
    for i in layers:
        start = time.monotonic()
        x = ref["mllm.embedding"] if i == 0 else ref[f"mllm.block.{i - 1:02d}"]
        out = cond.mllm.layers[i](upload(device, x), rope, n, request.image_rows)
        got = rows_of(out, n)
        want = ref[f"mllm.block.{i:02d}"].float()
        values = {"pcc": pcc(got, want), "seconds": time.monotonic() - start}
        moe = cond.mllm.layers[i].moe
        if moe is not None:
            want_ids = ref[f"mllm.router_ids.{i:02d}"].long()
            same = (moe.last_ids == want_ids).all(dim=-1)
            values["router_rows_exact"] = int(same.sum())
            values["router_rows"] = n
        if moe is not None and moe_input:
            # The MoE block alone from the reference input of the MoE.
            h = upload(device, ref[f"mllm.moe_input.{i:02d}"])
            values["moe_pcc"] = pcc(
                rows_of(moe(h, n, request.image_rows), n), ref[f"mllm.moe_output.{i:02d}"].float()
            )
            same = (moe.last_ids == want_ids).all(dim=-1)
            values["moe_router_rows_exact"] = int(same.sum())
            values["moe_router_mismatches"] = [
                {"row": r, "device": moe.last_ids[r].tolist(), "reference": want_ids[r].tolist()}
                for r in (~same).nonzero().flatten().tolist()
            ]
        report.add(f"mllm.layer.{i:02d}", **values)
    if layers and layers[-1] == bundle.mllm.config["num_hidden_layers"] - 1:
        final = ops.rms_norm(
            upload(device, ref[f"mllm.block.{layers[-1]:02d}"]), cond.mllm.norm, cond.mllm.cfg.eps
        )
        report.add("mllm.final_norm", pcc=pcc(rows_of(final, n), ref["mllm.final"].float()))


def check_connector(device, bundle, ref, layers, report):
    from tensix_runner.models.ming_image.condition import Connector, Projections

    proj = Projections(device, bundle.condition)
    ids = ref["text.ids"].tolist()
    a = ids.index(bundle.mllm.config["image_start_token"]) + 1
    final = ref["mllm.final"]
    got = rows_of(proj.proj_in(upload(device, final[a : a + 256])), 256)
    report.add("condition.proj_in", pcc=pcc(got, ref["connector.input"].float()))
    connector = Connector(device, bundle.connector)
    depth = len(connector.layers)
    for i in layers:
        start = time.monotonic()
        x_ref = ref["connector.input"] if i == 0 else ref[f"connector.block.{i - 1:02d}"]
        out = connector.layer(i, upload(device, x_ref))
        report.add(
            f"connector.layer.{i:02d}",
            pcc=pcc(rows_of(out, 256), ref[f"connector.block.{i:02d}"].float()),
            seconds=time.monotonic() - start,
        )
    if depth - 1 in layers:
        final = ops.rms_norm(
            upload(device, ref[f"connector.block.{depth - 1:02d}"]), connector.norm, connector.eps
        )
        report.add(
            "connector.final_norm", pcc=pcc(rows_of(final, 256), ref["connector.final"].float())
        )
    caption = proj.proj_out(upload(device, ref["connector.final"]))
    report.add(
        "condition.proj_out", pcc=pcc(rows_of(caption, 256), ref["condition.caption"].float())
    )
    text_rows = a - 1
    layers = bundle.condition.config["selected_hidden_states_layers"]
    depth = bundle.mllm.config["num_hidden_layers"]
    states = [
        upload(device, ref["mllm.final"] if i == depth else ref[f"mllm.block.{i - 1:02d}"])
        for i in layers
    ]
    direct = proj.directvlm(states, text_rows)
    report.add(
        "condition.directvlm",
        pcc=pcc(rows_of(direct, text_rows), ref["condition.direct"].float()),
    )


def _dit_inputs(device, bundle, ref, dit, size):
    import ttnn

    caption_valid = 256 + ref["condition.direct"].shape[0]
    shape = (1, 16, size // 8, size // 8)
    rotary = dit.position_rows(caption_valid, shape)
    tau = ttnn.as_tensor(
        ref["step.00.tau"].float().reshape(1, 1, 1, 1),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return caption_valid, rotary, dit.time(tau)


def check_dit(device, bundle, ref, blocks, size, report):
    from tensix_runner.models.ming_image.dit import MingDiT, windows

    dit = MingDiT(device, bundle.transformer)
    valid, rotary, time_row = _dit_inputs(device, bundle, ref, dit, size)
    image_rows = (size // 16) ** 2
    caption = dit.caption_rows(
        upload(device, ref["condition.caption"]),
        upload(device, ref["condition.direct"]),
    )
    want = ref["dit.context_refiner.0.input"].float()
    report.add("dit.caption_input", pcc=pcc(rows_of(caption, valid), want[:valid]))
    for name in blocks:
        start = time.monotonic()
        x = ref[f"dit.{name}.input"]
        rows = x.shape[0]
        group = name.split(".")[0]
        if group == "noise_refiner":
            out = dit.block(name)(upload(device, x), rotary.image, time_row)
            real = rows
        elif group == "context_refiner":
            window = windows(device, valid, rows)
            out = dit.block(name)(upload(device, x), rotary.caption, windows=window)
            real = valid
        else:
            window = windows(device, image_rows + valid, rows)
            out = dit.block(name)(upload(device, x), rotary.joint, time_row, windows=window)
            real = image_rows + valid
        got = rows_of(out, rows)[:real]
        report.add(
            f"dit.{name}",
            pcc=pcc(got, ref[f"dit.{name}.output"].float()[:real]),
            seconds=time.monotonic() - start,
        )
        dit._blocks.pop(name, None)


def check_vae(device, bundle, ref, size, report):
    import ttnn

    from tensix_runner.models.ming_image.vae import VAEDecoder

    steps = sorted(k for k in ref if k.endswith(".euler_latent"))
    latent = ref[steps[-1]].float()
    decoder = VAEDecoder(device, bundle.vae, size)
    x = ttnn.as_tensor(
        latent,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    names = {"stem": "vae.stem", "middle": "vae.middle", "output": "vae.output"}
    names.update({f"up{i}": f"vae.up{i}" for i in range(4)})
    start = time.monotonic()
    for stage, rows in decoder.layers.stages(x):
        want = ref[names[stage]].float()[0, :, 0]  # [C, H, W]
        got = rows_of(rows, want.shape[1] * want.shape[2])[:, : want.shape[0]]
        report.add(f"vae.{stage}", pcc=pcc(got, want.permute(1, 2, 0).reshape(-1, want.shape[0])))
        last = rows
    from tensix_runner.models.z_image.pixels import pack_rgb

    rgba = torch.frombuffer(bytearray(pack_rgb(last, size, size, 4).to_bytes()), dtype=torch.uint8)
    want = ref["rgba"].reshape(-1)
    report.add(
        "vae.rgba",
        pcc=pcc(rgba.float(), want.float()),
        psnr=psnr(rgba, want),
        bytes_equal=int((rgba == want).sum()),
        bytes=want.numel(),
        seconds=time.monotonic() - start,
    )


def _state(path, **tensors):
    from safetensors.torch import save_file

    save_file({k: v.contiguous() for k, v in tensors.items()}, str(path))


def check_e2e(device, bundle, ref, size, steps, stage, state, report):
    """The pipeline from the prompt, whole or in stages that hand device outputs over exactly.

    Stages: condition (conditioning model, connector, projections), caption (DiT caption rows
    and refiners), step (Philox latent, every Euler update), decode (VAE and RGBA bytes). Each
    staged run reads the previous stage's device output from `state` and writes its own.
    """
    import ttnn

    from tensix_runner.models.ming_image.condition import Conditioning
    from tensix_runner.models.ming_image.dit import MingDiT
    from tensix_runner.models.ming_image.vae import VAEDecoder
    from tensix_runner.models.z_image.rng import latent_noise
    from tensix_runner.models.z_image.schedule import euler, make_schedule

    state = Path(state) if state else None
    start = time.monotonic()
    shape = (1, 16, size // 8, size // 8)
    keys = sorted(k for k in ref if k.endswith(".euler_latent"))
    if stage in ("all", "condition"):
        cond = Conditioning(bundle, device)
        request = cond.prompt(ref["__prompt__"])
        n = len(request.ids)
        a, b = request.image_rows
        selected = cond.projections.layers
        depth = cond.mllm.cfg.layers
        final, kept = cond.mllm.forward(
            cond.embed(request),
            (request.t_positions, request.w_positions),
            n,
            request.image_rows,
            {i for i in selected if i < depth},
        )
        got = rows_of(final, n)
        want = ref["mllm.final"].float()
        report.add(
            "e2e.mllm_final",
            pcc=pcc(got, want),
            query_rows_pcc=pcc(got[a:b], want[a:b]),
            text_rows_pcc=pcc(got[:a], want[:a]),
        )
        states = [final if i == depth else kept[i] for i in selected]
        direct = cond.projections.directvlm(states, request.text_rows)
        text_rows = request.text_rows
        queries = ttnn.slice(final, [0, 0, a, 0], [1, 1, b, final.shape[-1]])
        x = cond.projections.proj_in(queries)
        report.add("e2e.connector_input", pcc=pcc(rows_of(x, 256), ref["connector.input"].float()))
        x = cond.connector(x)
        report.add("e2e.connector_final", pcc=pcc(rows_of(x, 256), ref["connector.final"].float()))
        caption = cond.projections.proj_out(x)
        report.add("e2e.caption", pcc=pcc(rows_of(caption, 256), ref["condition.caption"].float()))
        report.add(
            "e2e.directvlm",
            pcc=pcc(rows_of(direct, text_rows), ref["condition.direct"].float()),
        )
        moe = [i for i, layer in cond.mllm.layers.items() if layer.moe is not None]
        exact = [
            torch.equal(cond.mllm.layers[i].moe.last_ids, ref[f"mllm.router_ids.{i:02d}"].long())
            for i in moe
        ]
        report.add("e2e.router_ids", layers_exact=sum(exact), moe_layers=len(moe))
        caption_host = rows_of(caption, 256).bfloat16()
        direct_host = ttnn.to_torch(direct).reshape(-1, direct.shape[-1]).bfloat16()
        if stage == "condition":
            _state(state / "condition.safetensors", caption=caption_host, direct=direct_host)
            report.add("e2e.stage", stage=stage, seconds=time.monotonic() - start)
            return
    else:
        from safetensors.torch import load_file

        if stage == "caption":
            saved = load_file(state / "condition.safetensors")
            caption_host, direct_host = saved["caption"], saved["direct"]
            text_rows = ref["condition.direct"].shape[0]
    dit = MingDiT(device, bundle.transformer)
    valid = 256 + ref["condition.direct"].shape[0]
    rotary = dit.position_rows(valid, shape)
    if stage in ("all", "caption"):
        rows = dit.caption_rows(upload(device, caption_host), upload(device, direct_host))
        rows = dit.refine_caption(rows, rotary.caption, valid)
        refined = rows_of(rows, rows.shape[-2]).bfloat16()
        want = ref["dit.layers.0.input"].float()[(size // 16) ** 2 :]
        report.add("e2e.refined_caption", pcc=pcc(refined[:valid], want[:valid]))
        if stage == "caption":
            _state(state / "caption.safetensors", refined=refined)
            report.add("e2e.stage", stage=stage, seconds=time.monotonic() - start)
            return
    if stage in ("all", "step"):
        if stage == "step":
            refined = load_file(state / "caption.safetensors")["refined"]
        rows = upload(device, refined)
        nodes = make_schedule(device, steps, float(bundle.scheduler["shift"]))
        latent = latent_noise(device, 42, shape)
        report.add(
            "e2e.initial_latent",
            exact=bool(
                torch.equal(
                    ttnn.to_torch(latent).float().reshape(shape), ref["initial_latent"].float()
                )
            ),
            max_abs=float((ttnn.to_torch(latent).float() - ref["initial_latent"]).abs().max()),
        )
        for i in range(nodes.forwards):
            tau, delta = nodes.step(i)
            velocity = dit.forward(latent, rows, rotary, tau, valid)
            report.add(
                f"e2e.velocity.{i:02d}",
                pcc=pcc(ttnn.to_torch(velocity).float(), ref[f"step.{i:02d}.velocity"].float()),
            )
            latent = euler(latent, velocity, delta)
        final = ttnn.to_torch(latent).float()
        report.add("e2e.latent", pcc=pcc(final, ref[keys[-1]].float()))
        if stage == "step":
            _state(state / "latent.safetensors", latent=final)
            report.add("e2e.stage", stage=stage, seconds=time.monotonic() - start)
            return
    if stage == "decode":
        final = load_file(state / "latent.safetensors")["latent"]
        report.add("e2e.latent", pcc=pcc(final, ref[keys[-1]].float()))
    latent = ttnn.as_tensor(
        final.reshape(shape),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    packed = VAEDecoder(device, bundle.vae, size)(latent)
    rgba = torch.frombuffer(bytearray(packed.to_bytes()), dtype=torch.uint8)
    want = ref["rgba"].reshape(-1)
    report.add(
        "e2e.rgba",
        pcc=pcc(rgba.float(), want.float()),
        psnr=psnr(rgba, want),
        seconds=time.monotonic() - start,
    )
    if state:
        from PIL import Image

        Image.frombytes("RGBA", (size, size), bytes(rgba.numpy())).save(state / "image.png")


def _captured_peak(run):
    """Peak DRAM bytes of the buffers `run` allocates, from a no-dispatch graph capture."""
    import ttnn

    from tensix_runner.models.z_image.vae import _memory_usage

    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
    ttnn.graph.disable_python_io_recording()
    try:
        run()
    finally:
        trace = ttnn.graph.end_graph_capture()
    return _memory_usage(trace)


def check_memory(device, bundle, sizes, caption_rows, report):
    """Measured activation peaks of one joint DiT block and the VAE decode at each size."""
    import ttnn

    from tensix_runner.models.ming_image.dit import MingDiT, windows
    from tensix_runner.models.ming_image.vae import DecoderLayers, VAEDecoder
    from tensix_runner.models.z_image.pixels import pack_rgb

    dit = MingDiT(device, bundle.transformer, layers=None)
    block = dit.block("layers.0")
    banks = device.dram_grid_size().x
    for size in sizes:
        rows = (size // 16) ** 2 + caption_rows

        def empty(shape, dtype=ttnn.bfloat16):
            return ttnn.empty(
                shape,
                dtype=dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
            )

        def joint(rows=rows):
            x = empty((1, 1, rows, 3840))
            rope = (empty((1, 1, rows, 128)), empty((1, 1, rows, 128)))
            block(x, rope, empty((1, 1, 1, 256)), windows=windows(device, rows - 16, rows))

        usage = _captured_peak(joint)
        report.add(
            f"memory.dit_joint_block.{size}",
            rows=rows,
            peak_bytes=usage.dram,
            peak_per_bank=usage.dram_per_bank,
            banks=banks,
        )
        decoder = VAEDecoder(device, bundle.vae, size)

        def vae(size=size, decoder=decoder):
            layers = DecoderLayers(
                device, bundle.vae.get, bundle.vae.config, size, decoder.max_rows
            )
            latent = empty((1, 16, size // 8, size // 8), ttnn.float32)
            pack_rgb(layers(latent), size, size, 4)

        usage = _captured_peak(vae)
        report.add(
            f"memory.vae.{size}",
            peak_bytes=usage.dram,
            peak_per_bank=usage.dram_per_bank,
            l1_total=usage.l1_total,
            banks=banks,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--reference", required=True, help="a reference case directory")
    ap.add_argument("--out", help="write the results as JSON")
    sub = ap.add_subparsers(dest="kind", required=True)
    p = sub.add_parser("mllm")
    p.add_argument("--layers", required=True)
    p.add_argument(
        "--moe-input", action="store_true", help="also run each MoE on its reference input"
    )
    p = sub.add_parser("connector")
    p.add_argument("--layers", default="0,13,27")
    p = sub.add_parser("dit")
    p.add_argument("--blocks", required=True)
    sub.add_parser("vae")
    p = sub.add_parser("memory")
    p.add_argument("--sizes", default="1024,2048")
    p.add_argument("--caption-rows", type=int, default=800, help="256 + 512 prompt rows, padded")
    p = sub.add_parser("e2e")
    p.add_argument("--steps", type=int, default=2)
    p.add_argument(
        "--stage", choices=("all", "condition", "caption", "step", "decode"), default="all"
    )
    p.add_argument("--state", help="directory for the staged device outputs")
    a = ap.parse_args()

    import ttnn

    from tensix_runner import device as devices

    case = Path(a.reference)
    meta = json.loads((case / "metadata.json").read_text())
    ref = load_file(case / "tensors.safetensors")
    ref["__prompt__"] = meta["prompt"]
    bundle = MingBundle(a.bundle, verify_digests=False)
    handle = devices.open_device()
    info = devices.info(handle)
    report = Report(a.out)
    start = time.monotonic()
    try:
        if a.kind == "mllm":
            layers = [int(x) for x in a.layers.split(",")]
            check_mllm(handle, bundle, ref, layers, report, a.moe_input)
        elif a.kind == "connector":
            check_connector(handle, bundle, ref, [int(x) for x in a.layers.split(",")], report)
        elif a.kind == "dit":
            check_dit(handle, bundle, ref, a.blocks.split(","), meta["size"], report)
        elif a.kind == "memory":
            sizes = [int(x) for x in a.sizes.split(",")]
            check_memory(handle, bundle, sizes, a.caption_rows, report)
        elif a.kind == "vae":
            check_vae(handle, bundle, ref, meta["size"], report)
        else:
            check_e2e(handle, bundle, ref, meta["size"], a.steps, a.stage, a.state, report)
    finally:
        dram = ttnn.get_memory_view(handle, ttnn.BufferType.DRAM)
        report.save(
            {
                "kind": a.kind,
                "arch": info.arch,
                "simulator": info.simulator,
                "seconds": time.monotonic() - start,
                "dram_bytes_allocated_per_bank": dram.total_bytes_allocated_per_bank,
                "dram_banks": info.dram_banks,
                "argv": sys.argv[1:],
            }
        )
        ttnn.close_device(handle)


if __name__ == "__main__":
    main()
