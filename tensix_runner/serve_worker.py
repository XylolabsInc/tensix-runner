# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Xylolabs
"""Serve protocol 1 frames over stdin and stdout for a parent process."""

import errno
import json
import logging
import math
import os
import resource
import signal
import threading
import time
from importlib.metadata import version
from itertools import chain
from queue import SimpleQueue

from . import __version__
from .export import is_chronos3
from .models import check_modes

_LOG = logging.getLogger(__name__)
_MAX_PAYLOAD = 16 * 2**20
_FORECAST_MAX_SERIES = 1024
_FORECAST_MAX_LENGTH = 8192
_FP32_MAX = float.fromhex("0x1.fffffep127")


class _FrameError(Exception):
    """A framing error that ends the session."""


class _ReplyClosed(Exception):
    """The parent process closed the reply stream."""


class _ReplyTooLarge(Exception):
    """A reply cannot fit in one frame."""


class _Canceled(Exception):
    """Stop the greedy loop at a token boundary."""


def _read_exact(size, *, between_frames=False):
    data = bytearray()
    while len(data) < size:
        chunk = os.read(0, size - len(data))
        if not chunk:
            if between_frames and not data:
                return None
            raise _FrameError("EOF inside a frame")
        data.extend(chunk)
    return data


def _read_frame():
    header = _read_exact(4, between_frames=True)
    if header is None:
        return None
    size = int.from_bytes(header, "little")
    if size > _MAX_PAYLOAD:
        raise _FrameError("request exceeds 16 MiB")
    return _read_exact(size)


def _write_frame(fd, reply):
    text = json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    payload = text.encode("utf-8", errors="backslashreplace")
    if len(payload) > _MAX_PAYLOAD:
        raise _ReplyTooLarge(f"reply is {len(payload)} bytes; limit is {_MAX_PAYLOAD} bytes")
    remaining = memoryview(len(payload).to_bytes(4, "little") + payload)
    try:
        while remaining:
            written = os.write(fd, remaining)
            if not written:
                raise _ReplyClosed
            remaining = remaining[written:]
    except OSError as exc:
        raise _ReplyClosed from exc


def _error(kind, message, request_id=None):
    reply = {"type": "error", "kind": kind, "msg": message.strip().partition("\n")[0][:240]}
    if request_id is not None:
        reply["id"] = request_id
    return reply


def _exception_reply(kind, exc, request_id=None):
    message = str(exc) or type(exc).__name__
    if (
        isinstance(exc, MemoryError)
        or (isinstance(exc, OSError) and exc.errno == errno.ENOMEM)
        or (isinstance(exc, RuntimeError) and "out of memory" in message.casefold())
    ):
        kind = "oom"
    return _error(kind, message, request_id)


def _string(value):
    return isinstance(value, str)


def _nonnegative(value):
    return type(value) is int and value >= 0


def _token_ids(value):
    return isinstance(value, list) and all(_nonnegative(token) for token in value)


def _messages(value):
    return isinstance(value, list) and all(
        isinstance(message, dict)
        and _string(message.get("role"))
        and _string(message.get("content"))
        for message in value
    )


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        number = float(value)
    except OverflowError:
        return False
    return math.isfinite(number) and abs(number) <= _FP32_MAX


def _series_row(row):
    if not isinstance(row, list) or len(row) < 1 or len(row) > _FORECAST_MAX_LENGTH:
        return False
    has_value = False
    for item in row:
        if item is None:
            continue
        if not _finite_number(item):
            return False
        has_value = True
    return has_value


def _series(value):
    return (
        isinstance(value, list)
        and 1 <= len(value) <= _FORECAST_MAX_SERIES
        and all(_series_row(row) for row in value)
    )


def _forecast_histories(series):
    return [[math.nan if item is None else float(item) for item in row] for row in series]


def _horizon(value):
    if type(value) is not int:
        return False
    from .models.chronos3 import check_horizon

    try:
        check_horizon(value)
    except (ValueError, NotImplementedError):
        return False
    return True


_FIELDS = {
    "hello": {"proto": lambda value: type(value) is int and value == 1},
    "load": {
        "dir": lambda value: _string(value) and bool(value),
        "max_seq": lambda value: _nonnegative(value) and value > 0 and value % 32 == 0,
        "trace": lambda value: isinstance(value, bool),
        "trace_mb": _nonnegative,
        "device_id": _nonnegative,
        "kernels": lambda value: isinstance(value, bool),
    },
    "generate": {
        "id": _string,
        "tokens": _token_ids,
        "max_new": _nonnegative,
        "stop_ids": _token_ids,
    },
    "forecast": {
        "id": _string,
        "series": _series,
        "horizon": _horizon,
    },
    "cancel": {"id": _string},
    "encode": {"text": _string},
    "render": {"messages": _messages, "think": lambda value: isinstance(value, bool)},
    "unload": {},
    "exit": {},
}


def _request_id(request):
    if request.get("type") in ("generate", "forecast") and _string(request.get("id")):
        return request["id"]
    return None


def _reject_constant(value):
    raise ValueError(f"{value} is not a JSON value")


def _parse_request(payload):
    try:
        request = json.loads(payload.decode("utf-8"), parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "error", _error("protocol", "invalid UTF-8 or JSON")
    except MemoryError as exc:
        return "error", _exception_reply("internal", exc)
    if not isinstance(request, dict) or not _string(request.get("type")):
        return "error", _error("protocol", "expected an object with a string type")
    fields = _FIELDS.get(request["type"])
    if fields is None:
        return "error", _error("protocol", "unknown request type")
    for name, valid in fields.items():
        if not valid(request.get(name)):
            return "error", _error("protocol", f"invalid or missing {name}", _request_id(request))
    if request["type"] == "generate" and "image" in request and not _string(request["image"]):
        return "error", _error("protocol", "invalid image", _request_id(request))
    if (
        request["type"] == "load"
        and "passes" in request
        and not (type(request["passes"]) is int and request["passes"] > 0)
    ):
        return "error", _error("protocol", "invalid passes")
    return "request", request


def _cancel_before_generation(request_id, n_prompt):
    """Report cancellation before the greedy loop starts."""
    return {
        "type": "done",
        "id": request_id,
        "reason": "cancel",
        "n_prompt": n_prompt,
        "n_new": 0,
        "prefill_s": 0.0,
        "decode_s": 0.0,
        "cpu_s": 0.0,
    }


def _close(export, device_handle):
    from . import kernels

    try:
        if device_handle is not None:
            import ttnn

            ttnn.close_device(device_handle)
    finally:
        try:
            if export is not None:
                export.close()
        finally:
            kernels.disable()


def _recover(cleanup, *args):
    try:
        cleanup(*args)
    except Exception:  # noqa: BLE001 - Preserve the original error during recovery.
        _LOG.exception("worker cleanup failed")


def _cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def _version(package, fallback):
    try:
        return version(package) or fallback
    except Exception:  # noqa: BLE001 - Installed metadata may be unavailable or unreadable.
        return fallback


def _as_list(values):
    return values.tolist() if hasattr(values, "tolist") else values


def _finite_outputs(quantiles, mean):
    for row in quantiles:
        for level in row:
            if not all(type(value) in (int, float) and math.isfinite(value) for value in level):
                return False
    for row in mean:
        if not all(type(value) in (int, float) and math.isfinite(value) for value in row):
            return False
    return True


class _Worker:
    def __init__(self, reply_fd):
        self.reply_fd = reply_fd
        self.requests = SimpleQueue()
        self.cancel_lock = threading.Lock()
        self.queued_ids = {}
        self.pending_cancels = set()
        self.running_id = None
        self.canceled = False
        self.export = self.device_handle = self.model = self.device_info = self.tokenizer = None
        self.vocab_size = None

    @property
    def _loaded_chronos3(self):
        return self.export is not None and getattr(self.export, "model_type", None) == "chronos3"

    @property
    def _loaded(self):
        return self.model is not None or self._loaded_chronos3

    def _read_requests(self):
        try:
            while (payload := _read_frame()) is not None:
                action, request = _parse_request(payload)
                if action == "request":
                    if request["type"] == "cancel":
                        with self.cancel_lock:
                            if request["id"] == self.running_id:
                                self.canceled = True
                            elif request["id"] in self.queued_ids:
                                self.pending_cancels.add(request["id"])
                        continue
                    if request["type"] == "exit":
                        break
                    if request["type"] in ("generate", "forecast"):
                        with self.cancel_lock:
                            request_id = request["id"]
                            self.queued_ids[request_id] = self.queued_ids.get(request_id, 0) + 1
                            self.requests.put((action, request))
                        continue
                self.requests.put((action, request))
        except _FrameError as exc:
            with self.cancel_lock:
                if self.running_id is not None:
                    self.canceled = True
            self.requests.put(("fatal", _error("protocol", str(exc))))
        except Exception as exc:  # noqa: BLE001 - Wake the main thread if the reader fails.
            self.requests.put(("fatal", _exception_reply("internal", exc)))
        else:
            self.requests.put(("exit", None))

    def _send(self, reply):
        _write_frame(self.reply_fd, reply)

    def _unload(self):
        self.model = self.tokenizer = self.device_info = self.vocab_size = None
        export, device_handle = self.export, self.device_handle
        self.export = self.device_handle = None
        _close(export, device_handle)

    def _load(self, request):
        from . import device, kernels, models
        from .export import Export

        self._unload()
        export = device_handle = model = vocab_size = None
        loaded = False
        try:
            if request["trace"] and request["kernels"]:
                raise ValueError("trace and kernels cannot be used together")
            if is_chronos3(request["dir"]):
                if request["kernels"]:
                    raise NotImplementedError("Chronos-3 does not support kernels")
                if request["trace"]:
                    raise NotImplementedError("Chronos-3 does not support trace")
            if request["kernels"] and not kernels.enable(os.environ.get("TENSIX_KERNELS")):
                raise FileNotFoundError("TENSIX_KERNELS names no checkout")
            export_start = time.monotonic()
            export = Export(request["dir"])
            export_seconds = time.monotonic() - export_start
            model_type = getattr(export, "model_type", None)
            if model_type == "whisper":
                raise NotImplementedError("Whisper requires transcribe or pcc --audio")
            chronos = model_type == "chronos3"
            if chronos and request["kernels"]:
                raise NotImplementedError("Chronos-3 does not support kernels")
            trace = request["trace"]
            if trace and model_type == "glm4_moe_lite":
                raise NotImplementedError("glm4_moe_lite: traced decode is unsupported")
            check_modes(export, trace=trace)
            if not chronos:
                vocab_size = export.text_config["vocab_size"]
            trace_bytes = request["trace_mb"] * 2**20 if trace else 0
            device_handle = device.open_device(request["device_id"], trace_region_size=trace_bytes)
            info = device.info(device_handle)
            device_info = {
                "arch": info.arch,
                "grid": list(info.grid),
                "dram_banks": info.dram_banks,
                "l1_bytes": info.l1_bytes,
                "simulator": info.simulator,
            }
            if chronos:
                reply = {
                    "type": "loaded",
                    "family": models.FAMILIES[model_type],
                    "max_seq": _FORECAST_MAX_LENGTH,
                    "seconds": export_seconds,
                    "device": device_info,
                }
            else:
                start = time.monotonic()
                load_kw = {"passes": request["passes"]} if "passes" in request else {}
                model = models.load(
                    export, device_handle, max_seq=request["max_seq"], trace=trace, **load_kw
                )
                seconds = time.monotonic() - start
                reply = {
                    "type": "loaded",
                    "family": models.FAMILIES[export.model_type],
                    "max_seq": model.max_seq,
                    "seconds": seconds,
                    "device": device_info,
                }
        except Exception as exc:  # noqa: BLE001 - A failed load is a request error.
            reply = _exception_reply("load", exc)
        else:
            self.export, self.device_handle, self.model = export, device_handle, model
            self.device_info = device_info
            self.vocab_size = vocab_size
            loaded = True
        finally:
            if not loaded:
                model = None
                _recover(_close, export, device_handle)
        return reply

    def _image_prompt(self, tokens, path):
        """Prepare and check the image prompt before the model runs."""
        if not hasattr(self.model, "image_inputs"):
            raise NotImplementedError("this model does not support image input")
        if not os.path.isabs(path):
            raise ValueError("image must be an absolute path")

        from .qwen3_vl_input import image_prompt_from_ids

        tokens, image = image_prompt_from_ids(self.export, tokens, path)
        if len(tokens) > self.model.max_seq:
            raise ValueError(
                f"expanded image prompt has {len(tokens)} tokens, exceeding max_seq "
                f"{self.model.max_seq}"
            )
        return tokens, image

    def _generate(self, request):
        request_id = request["id"]
        tokens = request["tokens"]
        image_path = request.get("image")
        n_prompt = len(tokens)
        with self.cancel_lock:
            self.queued_ids[request_id] -= 1
            if not self.queued_ids[request_id]:
                del self.queued_ids[request_id]
            queued_cancel = request_id in self.pending_cancels
            if queued_cancel:
                self.pending_cancels.remove(request_id)
                if image_path is None or self.model is None:
                    return _cancel_before_generation(request_id, n_prompt)
            self.running_id = request_id
            self.canceled = queued_cancel

        t1 = t2 = None
        try:
            if not self._loaded:
                return _error("state", "no model is loaded", request_id)
            if self._loaded_chronos3:
                return _error(
                    "generate", "Chronos-3 models support forecast, not generate", request_id
                )
            for token in chain(tokens, request["stop_ids"]):
                if token >= self.vocab_size:
                    return {
                        "type": "error",
                        "kind": "generate",
                        "id": request_id,
                        "msg": f"token id {token} is not below vocabulary size {self.vocab_size}",
                    }

            from .generate import generate

            image_options = {}
            if image_path is not None:
                try:
                    tokens, image = self._image_prompt(tokens, image_path)
                except Exception as exc:  # noqa: BLE001 - Image input errors keep the model loaded.
                    return _exception_reply("generate", exc, request_id)
                n_prompt = len(tokens)
                with self.cancel_lock:
                    if self.canceled:
                        return _cancel_before_generation(request_id, n_prompt)

                image_options["image"] = image

            max_new, stop = request["max_new"], set(request["stop_ids"])
            fits = 0 < n_prompt <= self.model.max_seq
            if max_new and fits:
                max_new = min(max_new, self.model.max_seq - n_prompt + 1)
            n_new = 0

            def on_token(token):
                nonlocal n_new, t1, t2
                if n_new == 0:
                    t1 = time.perf_counter()
                self._send({"type": "token", "id": request_id, "t": token})
                n_new += 1
                with self.cancel_lock:
                    if self.canceled:
                        t2 = time.perf_counter()
                        raise _Canceled

            failure = None
            cpu_start = _cpu_seconds()
            t0 = time.perf_counter()
            try:
                out, prefill_s, decode_s = generate(
                    self.model, tokens, max_new, stop, on_token, **image_options
                )
            except _Canceled:
                pass
            except (_ReplyClosed, _ReplyTooLarge):
                raise
            except Exception as exc:  # noqa: BLE001 - Backend failures end this generation.
                failure = _exception_reply("generate", exc, request_id)
            if failure is None:
                cpu_s = _cpu_seconds() - cpu_start
        finally:
            with self.cancel_lock:
                canceled = self.canceled
                self.running_id = None
                self.canceled = False
                if canceled and t2 is None:
                    t2 = time.perf_counter()
        if failure is not None:
            if max_new and fits:
                _recover(self._unload)
            return failure
        if canceled:
            reason = "cancel"
            prefill_s, decode_s = (t1 - t0, t2 - t1) if t1 is not None else (0.0, 0.0)
        else:
            reason = "stop" if out and out[-1] in stop else "length"
        return {
            "type": "done",
            "id": request_id,
            "reason": reason,
            "n_prompt": n_prompt,
            "n_new": n_new,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "cpu_s": cpu_s,
        }

    def _forecast(self, request):
        request_id = request["id"]
        series = request["series"]
        horizon = request["horizon"]
        with self.cancel_lock:
            self.queued_ids[request_id] -= 1
            if not self.queued_ids[request_id]:
                del self.queued_ids[request_id]
            queued_cancel = request_id in self.pending_cancels
            if queued_cancel:
                self.pending_cancels.remove(request_id)
                return _error("cancel", "forecast canceled", request_id)
            self.running_id = request_id
            self.canceled = False

        failure = None
        results = None
        start = time.monotonic()
        try:
            if not self._loaded:
                return _error("state", "no model is loaded", request_id)
            if not self._loaded_chronos3:
                return _error("forecast", "this model does not support forecast", request_id)

            from . import forecast
            from .models.chronos3_export import QUANTILES

            def is_canceled():
                with self.cancel_lock:
                    return self.canceled

            histories = _forecast_histories(series)
            try:
                results = forecast.run(
                    self.export, self.device_handle, histories, horizon, canceled=is_canceled
                )
            except Exception as exc:  # noqa: BLE001 - Forecast failures end this request.
                failure = _exception_reply("forecast", exc, request_id)
                if not isinstance(exc, (ValueError, NotImplementedError)):
                    _recover(self._unload)
        finally:
            with self.cancel_lock:
                canceled = self.canceled
                self.running_id = None
                self.canceled = False
        if failure is not None:
            return failure
        if canceled or results is None:
            return _error("cancel", "forecast canceled", request_id)
        seconds = time.monotonic() - start
        quantiles = [_as_list(q) for q, _ in results]
        mean = [_as_list(m) for _, m in results]
        if not _finite_outputs(quantiles, mean):
            return _error("forecast", "Chronos-3 produced non-finite forecast values", request_id)
        return {
            "type": "forecast_result",
            "id": request_id,
            "levels": list(QUANTILES),
            "quantiles": quantiles,
            "mean": mean,
            "seconds": seconds,
        }

    def _dispatch(self, request):
        from . import generate

        kind = request["type"]
        if kind == "hello":
            return {
                "type": "hello",
                "proto": 1,
                "features": ["image", "forecast"],
                "tensix_runner": _version("tensix-runner", __version__),
                "ttnn": _version("ttnn", None),
                "device": self.device_info,
            }
        if kind == "load":
            return self._load(request)
        if kind == "unload":
            self._unload()
            return {"type": "unloaded"}
        if kind == "generate":
            return self._generate(request)
        if kind == "forecast":
            return self._forecast(request)
        if not self._loaded:
            return _error("state", "no model is loaded", _request_id(request))
        if self._loaded_chronos3:
            return _error("internal", "Chronos-3 models have no tokenizer")
        if kind == "encode":
            if self.tokenizer is None:
                self.tokenizer = generate.tokenizer(self.export)
            ids = self.tokenizer.encode(request["text"], add_special_tokens=False).ids
            return {"type": "encoded", "ids": ids}
        text = generate.chat_prompt(self.export, request["messages"], thinking=request["think"])
        return {"type": "rendered", "text": text}

    def run(self):
        threading.Thread(target=self._read_requests, daemon=True).start()
        request_id = None
        try:
            while True:
                action, request = self.requests.get()
                if action == "exit":
                    return 0
                request_id = request.get("id") if action == "error" else _request_id(request)
                try:
                    try:
                        reply = self._dispatch(request) if action == "request" else request
                    except (_ReplyClosed, _ReplyTooLarge):
                        raise
                    except Exception as exc:  # noqa: BLE001 - Keep the worker available.
                        reply = _exception_reply("internal", exc, request_id)
                    self._send(reply)
                except _ReplyTooLarge as exc:
                    try:
                        self._send(_error("internal", str(exc), request_id))
                    except _ReplyTooLarge:
                        self._send(_error("internal", str(exc)))
                if action == "fatal":
                    return 1
        except _ReplyClosed:
            return 1
        finally:
            _recover(self._unload)


def _terminate(_signum, _frame):
    raise SystemExit


def main():
    signal.signal(signal.SIGTERM, _terminate)
    reply_fd = os.dup(1)
    try:
        os.dup2(2, 1)
        return _Worker(reply_fd).run()
    finally:
        os.close(reply_fd)


if __name__ == "__main__":
    raise SystemExit(main())
