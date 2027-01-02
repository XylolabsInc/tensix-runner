# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""ASGI transcription endpoint. Run one process per Blackhole chip."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from tensix_runner.device import open_device
from tensix_runner.export import Export
from tensix_runner.models import load
from tensix_runner.models.tinyasr import audio, transcribe
from tensix_runner.whisper_audio import decode_wav

# The manager preloads TTNN for Python TLS allocation. It is already mapped in
# this process; SFPI compiler/linker children must not preload the Python runtime.
os.environ.pop("LD_PRELOAD", None)


@contextmanager
def progress(label, interval=10):
    """Report liveness from a separate process even while TTNN holds the GIL."""
    started = time.monotonic()
    print(f"TinyASR: {label}", file=sys.stderr, flush=True)
    ticker = """import select, sys, time
label, interval = sys.argv[1], float(sys.argv[2])
started = time.monotonic()
while not select.select([sys.stdin], [], [], interval)[0]:
    print(f"TinyASR: {label} - still working ({time.monotonic()-started:.0f}s elapsed)",
          file=sys.stderr, flush=True)
"""
    # The isolated child does only status I/O, never model or device work.
    reporter = subprocess.Popen(
        [sys.executable, "-I", "-u", "-c", ticker, label, str(interval)],
        stdin=subprocess.PIPE,
    )
    complete = False
    try:
        yield
        complete = True
    finally:
        reporter.stdin.close()
        reporter.wait(timeout=5)
        status = "complete" if complete else "failed"
        print(
            f"TinyASR: {label} {status} ({time.monotonic()-started:.1f}s)",
            file=sys.stderr,
            flush=True,
        )


class App:
    model = device = export = None
    warmed = False

    def start(self):
        local = os.environ.get("TT_MODEL_WEIGHTS_DIR") or os.environ.get("MODEL_WEIGHTS_DIR")
        root = Path(local) if local else Path(__file__).parent / "weights"
        if not root.is_dir():
            from huggingface_hub import snapshot_download

            spec = os.environ.get("HF_MODEL", "TelegramMessenger/TinyASR")
            root = Path(spec)
            if not root.is_dir():
                root = Path(
                    snapshot_download(
                        spec,
                        revision="@REV@",
                        allow_patterns=["checkpoints/float32/@PACK@/*", "LICENSE"],
                        local_files_only=os.environ.get("HF_HUB_OFFLINE") == "1",
                    )
                )
        pack = root / "checkpoints/float32/@PACK@"
        self.export = Export(pack if pack.is_dir() else root)
        if self.export.tinyasr_config.language != "@LANG@":
            raise ValueError("wrong TinyASR pack")
        self.device = open_device(int(os.environ.get("TINYASR_DEVICE", "0")))
        self.model = load(self.export, self.device)

    def close(self):
        self.model = None
        if self.device is not None:
            import ttnn

            ttnn.close_device(self.device)
            self.device = None
        if self.export is not None:
            self.export.close()
            self.export = None

    async def lifespan(self, receive, send):
        await receive()
        try:
            label = "Model/device setup; first start may compile kernels for several minutes"
            with progress(label):
                self.start()
        except Exception as exc:  # noqa: BLE001 -- report any ASGI startup failure
            self.close()
            await send({"type": "lifespan.startup.failed", "message": str(exc)})
            return
        await send({"type": "lifespan.startup.complete"})
        await receive()
        self.close()
        await send({"type": "lifespan.shutdown.complete"})

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.lifespan(receive, send)

        async def reply(status_code, /, **payload):
            await send(
                {
                    "type": "http.response.start",
                    "status": status_code,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send(
                {
                    "type": "http.response.body",
                    "body": json.dumps(payload, ensure_ascii=False).encode(),
                }
            )

        if self.model is None:
            return await reply(503, error="model offline")
        route = scope["method"], scope["path"]
        if route == ("GET", "/health"):
            return await reply(200, status="ok")
        if route != ("POST", "/v1/audio/transcriptions"):
            return await reply(404, error="expected POST /v1/audio/transcriptions")
        data = bytearray()
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            data.extend(msg.get("body", b""))
            if len(data) > 32 * 1024 * 1024:
                return await reply(413, error="WAV exceeds 32 MiB")
            if not msg.get("more_body"):
                break
        try:
            samples = audio(data, reader=decode_wav)
        except (ValueError, NotImplementedError) as exc:
            return await reply(400, error=str(exc))
        # Inference runs serially on the thread that opened the device.
        label = "Transcription"
        if not self.warmed:
            label = (
                "First transcription; compiling device kernels as needed (may take several minutes)"
            )
        with progress(label):
            text = transcribe(self.model, samples)
        self.warmed = True
        return await reply(200, text=text)


app = App()
