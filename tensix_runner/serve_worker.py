# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Serve protocol 1 frames over stdin and stdout for a parent process."""

import base64
import errno
import json
import logging
import math
import os
import resource
import signal
import sys
import threading
import time
import wave
from contextlib import nullcontext
from dataclasses import asdict
from functools import partial
from importlib.metadata import version
from itertools import chain
from queue import SimpleQueue
from select import POLLOUT, poll
from types import SimpleNamespace

from . import __version__, embedding, image_api, tp4_dense
from .export import check_text_prompt, is_chronos3
from .models import check_modes, trace_region_mb

_LOG = logging.getLogger(__name__)
_MAX_PAYLOAD = 16 * 2**20
_MAX_EMBED_METADATA = 2048
_FORECAST_MAX_SERIES = 1024
_FORECAST_MAX_LENGTH = 8192
_FP32_MAX = float.fromhex("0x1.fffffep127")
_SPEECH_REQUESTS = {
    "whisper": "transcribe",
    "parakeet_tdt": "transcribe",
    "tinyasr": "transcribe",
    "qwen3_tts": "speak",
    "granite_speech": "transcribe",
}
_UNIQUE_ID_JOBS = ("embed", "image_generate")
_JOB_TYPES = ("generate", "forecast", *_UNIQUE_ID_JOBS, *dict.fromkeys(_SPEECH_REQUESTS.values()))


class _FrameError(Exception):
    """A framing error that ends the session."""


class _ReplyClosed(Exception):
    """The parent process closed the reply stream."""


class _ReplyTooLarge(Exception):
    """A reply cannot fit in one frame."""


class _Canceled(Exception):
    """Stop inference at a safe boundary."""


class _AudioError(Exception):
    """An input WAV could not be read."""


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


def _payload(reply):
    text = json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return text.encode("utf-8", errors="backslashreplace")


def _write_frame(fd, reply, *, lock=None, on_written=None):
    payload = _payload(reply)
    if len(payload) > _MAX_PAYLOAD:
        raise _ReplyTooLarge(f"reply is {len(payload)} bytes; limit is {_MAX_PAYLOAD} bytes")
    remaining = memoryview(len(payload).to_bytes(4, "little") + payload)
    guard = lock if lock is not None else nullcontext()
    writable = None
    try:
        while remaining:
            try:
                with guard:
                    written = os.write(fd, remaining)
                    if written == len(remaining) and on_written is not None:
                        on_written()
            except BlockingIOError:
                # The reader can admit requests and record cancels during pipe backpressure.
                if writable is None:
                    writable = poll()
                    writable.register(fd, POLLOUT)
                writable.poll()
                continue
            if not written:
                raise _ReplyClosed
            remaining = remaining[written:]
    except OSError as exc:
        raise _ReplyClosed from exc


def _error(kind, message, request_id=None, *, param=None, reason=None):
    reply = {"type": "error", "kind": kind, "msg": message.strip().partition("\n")[0][:240]}
    if request_id is not None:
        reply["id"] = request_id
    if param is not None:
        reply["param"] = param
    if reason is not None:
        reply["reason"] = reason
    return reply


def _exception_reply(kind, exc, request_id=None):
    message = str(exc) or type(exc).__name__
    cause = exc.__cause__ if isinstance(exc, tp4_dense.DenseDecodeError) else None
    for error in (exc, cause):
        if (
            isinstance(error, MemoryError)
            or (isinstance(error, OSError) and error.errno == errno.ENOMEM)
            or (isinstance(error, RuntimeError) and "out of memory" in str(error).casefold())
        ):
            return _error("oom", message, request_id)
    return _error(kind, message, request_id)


def _string(value):
    return isinstance(value, str)


def _bounded_id(value):
    if not isinstance(value, str) or not 1 <= len(value) <= 128:
        return False
    try:
        return len(value.encode("utf-8")) <= 128
    except UnicodeEncodeError:
        return False


def _absolute_path(value):
    return _string(value) and os.path.isabs(value)


def _read_audio(read_wav, path):
    try:
        return read_wav(path)
    except (OSError, ValueError, NotImplementedError) as exc:
        raise _AudioError from exc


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
    "image_generate": {"id": _bounded_id, **image_api.REQUEST_FIELDS},
    "forecast": {
        "id": _string,
        "series": _series,
        "horizon": _horizon,
    },
    "embed": {
        "id": _bounded_id,
        "inputs": lambda value: isinstance(value, list) and all(map(_string, value)),
        "pooling": _string,
        "normalize": lambda value: isinstance(value, bool),
        "truncate": lambda value: isinstance(value, bool),
        "dimensions": lambda value: value is None or type(value) is int,
        "max_tokens": lambda value: type(value) is int,
        "dtype": _string,
    },
    "transcribe": {"id": _string, "audio": _absolute_path},
    "speak": {"id": _string, "text": _string, "out": _absolute_path},
    "cancel": {"id": _string},
    "encode": {"text": _string},
    "render": {"messages": _messages, "think": lambda value: isinstance(value, bool)},
    "unload": {},
    "exit": {},
}

_OPTIONAL_FIELDS = {
    "generate": {
        "image": _string,
        "audio": _string,
        "temperature": _finite_number,
        "top_k": _nonnegative,
        "top_p": _finite_number,
        "seed": _nonnegative,
        "do_sample": lambda value: isinstance(value, bool),
    },
    "load": {
        "passes": lambda value: type(value) is int and value > 0,
        "chips": lambda value: type(value) is int and value in (1, 4),
    },
    "transcribe": {
        "language": _string,
        "notify_start": lambda value: isinstance(value, bool),
        "prompt": _string,
        "max_new": lambda value: type(value) is int and value > 0,
        "temperature": _finite_number,
        "top_k": _nonnegative,
        "seed": _nonnegative,
    },
    "speak": {
        "notify_start": lambda value: isinstance(value, bool),
        "speaker": _string,
        "language": _string,
        "instruct": _string,
        "ref_audio": _absolute_path,
        "ref_text": _string,
        "x_vector_only": lambda value: isinstance(value, bool),
        "seed": lambda value: type(value) is int,
        "greedy": lambda value: isinstance(value, bool),
    },
}


def _request_id(request):
    kind, request_id = request.get("type"), request.get("id")
    if kind in _UNIQUE_ID_JOBS:
        return request_id if _bounded_id(request_id) else None
    if kind in _JOB_TYPES and _string(request_id):
        return request_id
    return None


def _reject_constant(value):
    raise ValueError(f"{value} is not a JSON value")


def _parse_request(payload):
    try:
        text = payload.decode("utf-8")
        request = json.loads(text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return "error", _error("protocol", "invalid UTF-8 or JSON")
    except MemoryError as exc:
        return "error", _exception_reply("internal", exc)
    if not isinstance(request, dict) or not _string(request.get("type")):
        return "error", _error("protocol", "expected an object with a string type")
    fields = _FIELDS.get(request["type"])
    if fields is None:
        return "error", _error("protocol", "unknown request type")
    optional = _OPTIONAL_FIELDS.get(request["type"], {})
    if request["type"] == "load" and request.get("chips") == 4:
        fields = dict(fields)
        optional = dict(optional, trace_mb=fields.pop("trace_mb"))
    for name, valid in fields.items():
        if name not in request or not valid(request[name]):
            return "error", _error("protocol", f"invalid or missing {name}", _request_id(request))
    for name, valid in optional.items():
        if name in request and not valid(request[name]):
            return "error", _error("protocol", f"invalid {name}", _request_id(request))
    if (
        request["type"] == "image_generate"
        and type(request["guidance"]) is float
        and request["guidance"] == 0
    ):
        # A nonzero decimal can underflow to zero as a float.
        try:
            request["guidance"] = json.loads(text, parse_float=str)["guidance"]
        except MemoryError as exc:
            return "error", _exception_reply("internal", exc, request["id"])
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


def _image_canceled(request_id):
    return _error("cancel", "image generation canceled", request_id)


def _close(export, device_handle, model=None):
    from . import kernels

    if tp4_dense.admitted(model):
        try:
            if model._tp4_state != "failed":
                tp4_dense.close(model)
        finally:
            kernels.disable()
        return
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
    def __init__(self, reply_fd, *, kernels_path=None):
        self.reply_fd = reply_fd
        self.kernels_path = kernels_path
        self.requests = SimpleQueue()
        self.queued_terminals = SimpleQueue()
        self.reply_closed = False
        self.cancel_lock = threading.Lock()
        self.reply_lock = threading.Lock()
        self.queued_ids = {}
        self.queued_images = {}
        self.unique_ids = set()
        self.error_ids = set()
        self.pending_cancels = set()
        self.processing_id = None
        self.running_id = None
        self.canceled = False
        self.export = self.device_handle = self.model = self.device_info = self.tokenizer = None
        self.image_pipeline = None
        self.vocab_size = None

    @property
    def _model_type(self):
        return getattr(self.export, "model_type", None)

    @property
    def _loaded_chronos3(self):
        return self._model_type == "chronos3"

    @property
    def _loaded(self):
        return self.model is not None or self._loaded_chronos3 or self.image_pipeline is not None

    def _cancel_request(self, request_id):
        with self.cancel_lock:
            if request_id == self.running_id:
                self.canceled = True
                return
            if self.queued_images.pop(request_id, None) is not None:
                # The writer releases the reserved ID on the final byte of the terminal frame.
                self.queued_terminals.put(request_id)
            elif request_id in self.queued_ids:
                self.pending_cancels.add(request_id)

    def _write_queued_terminals(self):
        try:
            while (request_id := self.queued_terminals.get()) is not None:
                self._send(
                    _image_canceled(request_id),
                    on_written=partial(self.unique_ids.discard, request_id),
                )
        except (_ReplyClosed, _ReplyTooLarge):
            with self.cancel_lock:
                self.reply_closed = True
                if self.running_id is not None:
                    self.canceled = True
            self.requests.put(("reply_closed", None))

    def _read_requests(self):
        try:
            while (payload := _read_frame()) is not None:
                action, request = _parse_request(payload)
                if action == "error":
                    request_id = request.get("id")
                    if request_id is not None:
                        with self.cancel_lock:
                            if (
                                request_id in self.error_ids
                                or request_id in self.queued_ids
                                or request_id in self.unique_ids
                                or request_id == self.processing_id
                            ):
                                request = _error("protocol", "duplicate in-flight id")
                            else:
                                self.error_ids.add(request_id)
                else:
                    if request["type"] == "cancel":
                        self._cancel_request(request["id"])
                        continue
                    if request["type"] == "exit":
                        break
                    if request["type"] in _JOB_TYPES:
                        with self.cancel_lock:
                            request_id = request["id"]
                            unique = request["type"] in _UNIQUE_ID_JOBS
                            if (
                                request_id in self.error_ids
                                or request_id in self.unique_ids
                                or unique
                                and (
                                    request_id in self.queued_ids
                                    or request_id == self.processing_id
                                )
                            ):
                                self.requests.put(
                                    ("error", _error("protocol", "duplicate in-flight id"))
                                )
                                continue
                            if unique:
                                self.unique_ids.add(request_id)
                            if request["type"] == "image_generate":
                                self.queued_images[request_id] = request
                            else:
                                self.queued_ids[request_id] = self.queued_ids.get(request_id, 0) + 1
                            self.requests.put((action, request))
                        continue
                self.requests.put((action, request))
        except (_FrameError, _ReplyClosed) as exc:
            with self.cancel_lock:
                if self.running_id is not None:
                    self.canceled = True
            self.requests.put(("fatal", _error("protocol", str(exc))))
        except Exception as exc:  # noqa: BLE001 - Wake the main thread if the reader fails.
            self.requests.put(("fatal", _exception_reply("internal", exc)))
        else:
            self.requests.put(("exit", None))

    def _begin_request(self, request_id, *, run_if_canceled=False):
        with self.cancel_lock:
            self.queued_ids[request_id] -= 1
            if not self.queued_ids[request_id]:
                del self.queued_ids[request_id]
            queued_cancel = request_id in self.pending_cancels
            self.pending_cancels.discard(request_id)
            if not queued_cancel or run_if_canceled:
                self.running_id = request_id
                self.canceled = queued_cancel
            return queued_cancel

    def _finish_request(self):
        with self.cancel_lock:
            canceled = self.canceled
            self.running_id = None
            self.canceled = False
            return canceled

    def _check_canceled(self):
        if self._is_canceled():
            raise _Canceled

    def _is_canceled(self):
        with self.cancel_lock:
            return self.canceled

    def _send(self, reply, *, on_written=None):
        lock = self.cancel_lock if on_written is not None else None
        with self.reply_lock:
            _write_frame(self.reply_fd, reply, lock=lock, on_written=on_written)

    def _send_image_terminal(self, reply, *, on_written):
        with self.reply_lock:
            canceled = self._finish_request()
            unsafe = reply.get("kind") in ("internal", "oom") and "reason" not in reply
            if canceled and not unsafe:
                reply = _image_canceled(reply["id"])
            _write_frame(self.reply_fd, reply, lock=self.cancel_lock, on_written=on_written)

    def _release_id(self, request_id, action, kind):
        # The final write and release share the admission lock.
        if action == "error":
            self.error_ids.discard(request_id)
        else:
            self.processing_id = None
            if kind in _UNIQUE_ID_JOBS:
                self.unique_ids.discard(request_id)

    def _unload(self):
        model = self.model
        self.model = self.tokenizer = self.device_info = self.vocab_size = None
        export, device_handle = self.export, self.device_handle
        self.export = self.device_handle = None
        pipeline, self.image_pipeline = self.image_pipeline, None
        dense = tp4_dense.admitted(model)
        try:
            if pipeline is not None:
                pipeline.close()
            if not dense and hasattr(model, "release_trace"):
                model.release_trace()
        finally:
            if dense:
                _close(export, device_handle, model)
            else:
                del model
                _close(export, device_handle)

    def _load_image(self, request):
        if request["trace"] or request["kernels"]:
            raise ValueError("image generation requires trace:false and kernels:false")
        start = time.monotonic()
        pipeline = image_api.load_pipeline(request["dir"], device_id=request["device_id"])
        try:
            info = asdict(pipeline.device_info)
            info["grid"] = list(info["grid"])
        except BaseException:
            _recover(pipeline.close)
            raise
        self.image_pipeline, self.device_info = pipeline, info
        return {
            "type": "loaded",
            "family": image_api.pipeline_family(pipeline),
            "max_seq": image_api.TEXT_POSITIONS,
            "seconds": time.monotonic() - start,
            "device": info,
        }

    def _load(self, request):
        from . import device, generate, kernels, models
        from .export import Export

        self._unload()
        export = device_handle = model = vocab_size = tok = None
        loaded = False
        try:
            chips = request.get("chips", 1)
            traced_kernels = request["trace"] and request["kernels"]
            if traced_kernels and chips != 4:
                raise ValueError("trace and kernels cannot be used together")
            if image_api.is_image_export(request["dir"]):
                if chips != 1:
                    raise ValueError("image generation uses one chip")
                reply = self._load_image(request)
                loaded = True
                return reply
            if is_chronos3(request["dir"]):
                if request["kernels"]:
                    raise NotImplementedError("Chronos-3 does not support kernels")
                if request["trace"]:
                    raise NotImplementedError("Chronos-3 does not support trace")
            export_start = time.monotonic()
            export = Export(request["dir"])
            export_seconds = time.monotonic() - export_start
            if chips == 4 and not tp4_dense.matches_export(export):
                raise ValueError("four-chip serving requires a supported dense text export")
            model_type = getattr(export, "model_type", None)
            metadata = getattr(export, "embedding", None)
            if metadata is not None:
                if request["trace"] or request.get("trace_mb", 0) or request["kernels"]:
                    raise ValueError("embedding requires trace:false, trace_mb:0 and kernels:false")
                tok = embedding.tokenizer(export)
            chronos = model_type == "chronos3"
            if model_type == "tinyasr" and chips != 1:
                raise ValueError("TinyASR requires one chip")
            speech = model_type in _SPEECH_REQUESTS
            trace = request["trace"]
            if speech and (request["kernels"] or trace):
                mode = "trace" if trace else "kernels"
                raise NotImplementedError(f"{model_type} does not support {mode}")
            if chronos and request["kernels"]:
                raise NotImplementedError("Chronos-3 does not support kernels")
            if request["kernels"] and not kernels.enable(
                self.kernels_path or os.environ.get("TENSIX_KERNELS")
            ):
                raise FileNotFoundError("TENSIX_KERNELS names no checkout")
            check_modes(export, trace=trace)
            if model_type == "qwen3_tts":
                from .models.qwen3_tts import SynthesisModel

                model = SynthesisModel(export)
                tok = model.tokenizer
                export_seconds = time.monotonic() - export_start
            elif model_type in ("whisper", "parakeet_tdt", "granite_speech"):
                tok = generate.tokenizer(export)
            if not (chronos or speech):
                vocab_size = export.text_config["vocab_size"]
                if model_type in ("inkling2_loop", "inkling2_loop_text"):
                    vocab_size = export.text_config.get("unpadded_vocab_size", vocab_size)
            trace_mb = trace_region_mb(export, request.get("trace_mb"), chips=chips) if trace else 0
            mesh = {"chips": chips} if chips > 1 else {}
            device_handle = device.open_device(
                request["device_id"], trace_region_size=trace_mb << 20, **mesh
            )
            info = device.info(device_handle)
            device_info = {
                "arch": info.arch,
                "grid": list(info.grid),
                "dram_banks": info.dram_banks,
                "l1_bytes": info.l1_bytes,
                "simulator": info.simulator,
            }
            seconds = export_seconds
            if chronos:
                max_seq = _FORECAST_MAX_LENGTH
            elif model_type == "qwen3_tts":
                max_seq = export.text_config["max_position_embeddings"]
            else:
                start = time.monotonic()
                if model_type == "whisper":
                    model = models.load(export, device_handle)
                    max_seq = export.speech_config.target
                elif model_type == "tinyasr":
                    model = models.load(export, device_handle)
                    max_seq = model.cfg.context
                elif model_type == "parakeet_tdt":
                    from .models.parakeet_tdt import WINDOW, lengths

                    model = models.load(export, device_handle)
                    max_seq = model.cfg.max_symbols * lengths(WINDOW, model.cfg)[2]
                else:
                    options = {"max_seq": request["max_seq"], "trace": trace}
                    if "passes" in request:
                        options["passes"] = request["passes"]
                    if metadata is not None:
                        options["embedding_only"] = True
                    model = models.load(export, device_handle, **options)
                    max_seq = model.max_seq
                seconds = time.monotonic() - start
                from . import kernels

                print(kernels.summary(), file=sys.stderr, flush=True)
                if status := tp4_dense.load_status(model):
                    print(status, file=sys.stderr, flush=True)
            reply = {
                "type": "loaded",
                "family": models.FAMILIES[model_type],
                "max_seq": max_seq,
                "seconds": seconds,
                "device": device_info,
            }
            if metadata is not None:
                reply["embedding"] = metadata
        except Exception as exc:  # noqa: BLE001 - A failed load is a request error.
            if locals().get("trace") and locals().get("trace_mb"):
                from .cli import _is_dram_oom

                if _is_dram_oom(exc) and "--no-trace" not in str(exc):
                    exc_type = (
                        type(exc)
                        if type(exc) in (MemoryError, RuntimeError, ValueError)
                        else MemoryError
                    )
                    exc = exc_type(
                        f"{exc} ({trace_mb} MiB is reserved for the decode trace; "
                        "retry with --no-trace to free that DRAM)"
                    )
            reply = _exception_reply("load", exc)
        else:
            self.export, self.device_handle, self.model = export, device_handle, model
            self.device_info = device_info
            self.vocab_size = vocab_size
            self.tokenizer = tok
            loaded = True
        finally:
            if not loaded:
                if tp4_dense.admitted(model):
                    _recover(_close, export, device_handle, model)
                else:
                    model = None
                    _recover(_close, export, device_handle)
        return reply

    def _image_generate(self, request):
        request_id = request["id"]
        if not self._loaded:
            return _error("state", "no model is loaded", request_id)
        if self.image_pipeline is None:
            return _error(
                "image", "this model does not support image generation", request_id, param="model"
            )

        def on_progress(completed, total):
            self._send(
                {
                    "type": "image_progress",
                    "id": request_id,
                    "stage": "denoise" if completed else "start",
                    "completed": completed,
                    "total": total,
                }
            )

        try:
            for name in request:
                if name not in _FIELDS["image_generate"] and name != "type":
                    raise image_api.ImageRequestError(name, "unsupported image field")
            params = image_api.ImageRequest(
                **{name: request[name] for name in image_api.REQUEST_FIELDS}
            )
            params.validate(image_api.pipeline_family(self.image_pipeline))
            start = time.monotonic()
            png = image_api.generate_png(
                self.image_pipeline, params, cancelled=self._is_canceled, on_progress=on_progress
            )
            seconds = time.monotonic() - start
            if not math.isfinite(seconds) or seconds < 0:
                raise RuntimeError("invalid image generation duration")
            result = {
                "type": "image_result",
                "id": request_id,
                "format": "png",
                "width": params.width,
                "height": params.height,
                "seed": params.seed,
                "png_b64": "",
                "seconds": seconds,
            }
            if len(_payload(result)) > image_api.MAX_METADATA_BYTES:
                raise image_api.ImageReplyTooLarge("image result metadata exceeds 2048 bytes")
            result["png_b64"] = base64.b64encode(png).decode("ascii")
            return result
        except image_api.ImageRequestError as exc:
            return _error("image", str(exc), request_id, param=exc.param)
        except image_api.ImageCanceled:
            return _image_canceled(request_id)
        except image_api.ImageReplyTooLarge as exc:
            return _error("internal", str(exc), request_id, reason="reply_too_large")
        except (_ReplyClosed, _ReplyTooLarge):
            raise
        except Exception as exc:  # noqa: BLE001 - Execution failures require a fresh load.
            failure = _exception_reply("internal", exc, request_id)
            _recover(self._unload)
            return failure

    def _image_prompt(self, tokens, path):
        """Prepare and check the image prompt before the model runs."""
        tokens, image, _ = self._multimodal_prompt(tokens, image_path=path)
        return tokens, image

    def _multimodal_prompt(self, tokens, *, image_path=None, audio_path=None):
        """Prepare and check image and/or audio prompts before the model runs."""
        if image_path is not None:
            if (
                not hasattr(self.model, "image_inputs")
                or getattr(self.model, "vision_cfg", True) is None
            ):
                raise NotImplementedError("this model does not support image input")
            if not os.path.isabs(image_path):
                raise ValueError("image must be an absolute path")
        if audio_path is not None:
            if (
                not hasattr(self.model, "multimodal_inputs")
                or getattr(self.model, "audio_cfg", None) is None
            ):
                raise NotImplementedError("this model does not support audio input")
            if not os.path.isabs(audio_path):
                raise ValueError("audio must be an absolute path")

        from .gemma4_input import GEMMA4_TYPES, gemma4_multimodal_from_ids

        if getattr(self.export, "model_type", None) in GEMMA4_TYPES:
            tokens, image, audio = gemma4_multimodal_from_ids(
                self.export, tokens, image_path=image_path, audio_path=audio_path
            )
        else:
            from .qwen3_vl_input import image_prompt_from_ids

            tokens, image = image_prompt_from_ids(self.export, tokens, image_path)
            audio = None
        if len(tokens) > self.model.max_seq:
            raise ValueError(
                f"expanded multimodal prompt has {len(tokens)} tokens, exceeding max_seq "
                f"{self.model.max_seq}"
            )
        return tokens, image, audio

    def _generate(self, request):
        request_id = request["id"]
        tokens = request["tokens"]
        image_path = request.get("image")
        audio_path = request.get("audio")
        n_prompt = len(tokens)
        validate_mm = (image_path is not None or audio_path is not None) and self.model is not None
        queued_cancel = self._begin_request(request_id, run_if_canceled=validate_mm)
        if queued_cancel and not validate_mm:
            return _cancel_before_generation(request_id, n_prompt)

        t1 = t2 = None
        try:
            if not self._loaded:
                return _error("state", "no model is loaded", request_id)
            if self.image_pipeline is not None:
                return _error(
                    "generate", "this model supports image generation", request_id, param="model"
                )
            if self._loaded_chronos3:
                return _error(
                    "generate", "Chronos-3 models support forecast, not generate", request_id
                )
            if getattr(self.export, "embedding", None) is not None:
                return _error("generate", "this model supports embed", request_id, param="model")
            if speech_request := _SPEECH_REQUESTS.get(self._model_type):
                return _error(
                    speech_request, f"{self._model_type} requires {speech_request}", request_id
                )
            for token in chain(tokens, request["stop_ids"]):
                if token >= self.vocab_size:
                    return {
                        "type": "error",
                        "kind": "generate",
                        "id": request_id,
                        "msg": f"token id {token} is not below vocabulary size {self.vocab_size}",
                    }
            try:
                check_text_prompt(self.export, tokens)
            except ValueError as exc:
                return _error("generate", str(exc), request_id, param="tokens")

            from .generate import generate, sampling_options

            try:
                sampling = sampling_options(
                    self.export,
                    request.get("temperature"),
                    request.get("top_k"),
                    request.get("seed"),
                    request.get("top_p"),
                    request.get("do_sample", False),
                )
            except (ValueError, NotImplementedError) as exc:
                return _exception_reply("generate", exc, request_id)
            options = {"sampling": sampling} if sampling is not None else {}
            if image_path is not None or audio_path is not None:
                try:
                    tokens, image, audio = self._multimodal_prompt(
                        tokens, image_path=image_path, audio_path=audio_path
                    )
                except Exception as exc:  # noqa: BLE001 - Multimodal input errors keep the model loaded.
                    return _exception_reply("generate", exc, request_id)
                n_prompt = len(tokens)
                with self.cancel_lock:
                    if self.canceled:
                        return _cancel_before_generation(request_id, n_prompt)

                if image is not None:
                    options["image"] = image
                if audio is not None:
                    options["audio"] = audio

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
                if max_new == 0:
                    out, prefill_s, decode_s = [], 0.0, 0.0
                else:
                    out, prefill_s, decode_s = generate(
                        self.model, tokens, max_new, stop, on_token, **options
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
            canceled = self._finish_request()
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
        if self._begin_request(request_id):
            return _error("cancel", "forecast canceled", request_id)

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
            canceled = self._finish_request()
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

    def _embed(self, request):
        request_id = request["id"]
        with self.cancel_lock:
            del self.queued_ids[request_id]
            self.running_id = request_id
            self.canceled = request_id in self.pending_cancels
            self.pending_cancels.discard(request_id)

        def check_cancel():
            with self.cancel_lock:
                if self.canceled:
                    raise _Canceled

        try:
            check_cancel()
            reply = self._compute_embeddings(request, check_cancel)
        except _Canceled:
            reply = _error("cancel", "embedding canceled", request_id)
        except embedding.EmbeddingError as exc:
            reply = _error("embed", str(exc), request_id, param=exc.param)
        finally:
            # Commit the outcome against the reader's next cancel.
            with self.cancel_lock:
                canceled = self.canceled
                self.running_id = None
                self.canceled = False
        if canceled and reply.get("kind") not in ("internal", "oom"):
            return _error("cancel", "embedding canceled", request_id)
        return reply

    def _compute_embeddings(self, request, check_cancel):
        request_id = request["id"]
        if not self._loaded:
            return _error("state", "no model is loaded", request_id)
        metadata = getattr(self.export, "embedding", None)
        if metadata is None:
            raise embedding.EmbeddingError("model", "this model does not support embed")
        for field, expected in (("pooling", "model"), ("normalize", True), ("dtype", "f32")):
            if request[field] != expected:
                raise embedding.EmbeddingError(field, f"unsupported {field}")
        dimensions = embedding.dimensions_for(metadata, request["dimensions"])
        limit = min(self.export.text_config["max_position_embeddings"], self.model.max_seq)
        max_tokens = request["max_tokens"]
        if not 1 <= max_tokens <= limit:
            raise embedding.EmbeddingError("max_tokens", f"max_tokens must be from 1 to {limit}")
        prompts, count = embedding.prepare(
            self.tokenizer,
            request["inputs"],
            max_tokens,
            request["truncate"],
            check_cancel=check_cancel,
        )
        check_cancel()
        start = time.monotonic()
        self._send({"type": "embed_start", "id": request_id})
        try:
            vectors = embedding.run(self.model, prompts, dimensions, check_cancel=check_cancel)
        except _Canceled:
            raise
        except Exception as exc:  # noqa: BLE001 - Device failures require a fresh model load.
            failure = _exception_reply("internal", exc, request_id)
        else:
            check_cancel()
            packed = [embedding.pack(vector) for vector in vectors]
            reply = {
                "type": "embed_result",
                "id": request_id,
                "dtype": "f32",
                "encoding": "base64",
                "dimensions": dimensions,
                "embeddings": [""] * len(packed),
                "prompt_tokens": count,
                "seconds": time.monotonic() - start,
            }
            if len(_payload(reply)) > _MAX_EMBED_METADATA:
                raise _ReplyTooLarge("embedding response metadata exceeds 2048 bytes")
            reply["embeddings"] = packed
            return reply
        _recover(self._unload)
        return failure

    def _transcribe(self, request):
        from .whisper_audio import ResampleError, read_wav, transcribe

        segments = []
        if self._model_type == "granite_speech":
            return self._granite_transcribe(request, segments)
        if any(k in request for k in ("prompt", "max_new", "temperature", "top_k", "seed")):
            raise ValueError("prompt, max_new and sampling fields require Granite Speech")
        if self._model_type == "tinyasr":
            from .models.tinyasr import RATE, audio
            from .models.tinyasr import transcribe as tinyasr_transcribe

            samples = audio(request["audio"], partial(_read_audio, read_wav))
            text = tinyasr_transcribe(
                self.model, samples, request.get("language"), self._check_canceled
            )
            return {
                "type": "transcript",
                "segments": [text] if text else [],
                "audio_seconds": len(samples) / RATE,
            }
        if self._model_type == "parakeet_tdt":
            from .models.parakeet_tdt import transcribe as parakeet_transcribe

            if request.get("language") is not None:
                raise NotImplementedError(
                    "Parakeet TDT detects the language; language is unsupported"
                )
            try:
                audio_seconds = parakeet_transcribe(
                    request["audio"],
                    lambda: (self.model, self.tokenizer),
                    segments.append,
                    read_audio=partial(_read_audio, read_wav),
                    check_canceled=self._check_canceled,
                )
            except ResampleError as exc:
                raise _AudioError from exc
            return {"type": "transcript", "segments": segments, "audio_seconds": audio_seconds}
        try:
            audio_seconds = transcribe(
                self.model.generation,
                request["audio"],
                request.get("language"),
                lambda: (self.model, self.tokenizer),
                segments.append,
                read_audio=partial(_read_audio, read_wav),
                check_canceled=self._check_canceled,
            )
        except ResampleError as exc:
            raise _AudioError from exc
        return {"type": "transcript", "segments": segments, "audio_seconds": audio_seconds}

    def _granite_transcribe(self, request, segments):
        from .generate import sampling_options
        from .models.granite_speech import PROMPT, transcribe
        from .whisper_audio import ResampleError, read_wav

        if "language" in request:
            raise ValueError("Granite Speech takes its task from prompt, not language")
        sampling = None
        if request.get("temperature"):
            sampling = sampling_options(
                self.export, request["temperature"], request.get("top_k", 50), request.get("seed")
            )
        elif "top_k" in request or "seed" in request:
            raise ValueError("top_k and seed require a positive temperature")
        try:
            audio_seconds = transcribe(
                self.model,
                self.tokenizer,
                request["audio"],
                segments.append,
                prompt=request.get("prompt", PROMPT),
                max_new=request.get("max_new", 200),
                sampling=sampling,
                read_audio=partial(_read_audio, read_wav),
                check_canceled=self._check_canceled,
            )
        except ResampleError as exc:
            raise _AudioError from exc
        return {"type": "transcript", "segments": segments, "audio_seconds": audio_seconds}

    def _speak(self, request):
        from .models.qwen3_tts import synthesize
        from .models.speech_audio import RATE, read_reference_wav

        options = {
            name: request[name]
            for name in _OPTIONAL_FIELDS["speak"]
            if name != "notify_start" and name in request
        }
        args = SimpleNamespace(text=request["text"], out=request["out"], **options)
        samples = synthesize(
            self.model,
            args,
            lambda: self.device_handle,
            read_reference=partial(_read_audio, read_reference_wav),
            check_canceled=self._check_canceled,
        )
        return {"type": "speech_result", "samples": samples, "sample_rate": RATE}

    def _audio(self, request):
        kind, request_id = request["type"], request["id"]
        if self._begin_request(request_id):
            return _error("cancel", f"{kind} canceled", request_id)
        try:
            if not self._loaded:
                reply = _error("state", "no model is loaded", request_id)
            elif _SPEECH_REQUESTS.get(self._model_type) != kind:
                reply = _error(kind, f"this model does not support {kind}", request_id)
            else:
                start = time.monotonic()
                self._check_canceled()
                if request.get("notify_start"):
                    self._send({"type": "audio_start", "id": request_id})
                reply = self._transcribe(request) if kind == "transcribe" else self._speak(request)
                reply.update(id=request_id, seconds=time.monotonic() - start)
        except _Canceled:
            reply = None
        except (_ReplyClosed, _ReplyTooLarge):
            raise
        except _AudioError as exc:
            reply = _exception_reply("audio", exc.__cause__, request_id)
        except (OSError, wave.Error) as exc:
            reply = _exception_reply("internal", exc, request_id)
        except Exception as exc:  # noqa: BLE001 - Audio request failures keep the model loaded.
            reply = _exception_reply(kind, exc, request_id)
        finally:
            canceled = self._finish_request()
        if canceled or reply is None:
            return _error("cancel", f"{kind} canceled", request_id)
        return reply

    def _dispatch(self, request):
        from . import generate

        kind = request["type"]
        if kind == "hello":
            return {
                "type": "hello",
                "proto": 1,
                "features": [
                    "image",
                    "image_generation",
                    "forecast",
                    "embed",
                    "transcribe",
                    "speech",
                    "audio_start",
                ],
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
        if kind == "image_generate":
            return self._image_generate(request)
        if kind == "forecast":
            return self._forecast(request)
        if kind == "embed":
            return self._embed(request)
        if kind in ("transcribe", "speak"):
            return self._audio(request)
        if not self._loaded:
            return _error("state", "no model is loaded", _request_id(request))
        if self._loaded_chronos3:
            return _error("internal", "Chronos-3 models have no tokenizer")
        if self.image_pipeline is not None:
            return _error("image", "this model supports image generation", param="model")
        if kind == "encode":
            if self.tokenizer is None:
                self.tokenizer = generate.tokenizer(self.export)
            ids = self.tokenizer.encode(request["text"], add_special_tokens=False).ids
            return {"type": "encoded", "ids": ids}
        text = generate.chat_prompt(self.export, request["messages"], thinking=request["think"])
        return {"type": "rendered", "text": text}

    def run(self):
        os.set_blocking(self.reply_fd, False)
        writer = threading.Thread(target=self._write_queued_terminals, daemon=True)
        writer.start()
        threading.Thread(target=self._read_requests, daemon=True).start()
        try:
            while True:
                action, request = self.requests.get()
                if action == "exit":
                    break
                if action == "reply_closed":
                    return 1
                request_id = request.get("id") if action == "error" else _request_id(request)
                on_written = None
                send = self._send
                if request_id is not None:
                    on_written = partial(self._release_id, request_id, action, request["type"])
                if action == "request" and request_id is not None:
                    with self.cancel_lock:
                        if request["type"] == "image_generate":
                            if self.queued_images.get(request_id) is not request:
                                continue
                            del self.queued_images[request_id]
                            self.running_id = request_id
                            send = self._send_image_terminal
                        self.processing_id = request_id
                try:
                    try:
                        reply = self._dispatch(request) if action == "request" else request
                    except (_ReplyClosed, _ReplyTooLarge):
                        raise
                    except Exception as exc:  # noqa: BLE001 - Keep the worker available.
                        reply = _exception_reply("internal", exc, request_id)
                    send(reply, on_written=on_written)
                except _ReplyTooLarge as exc:
                    try:
                        send(
                            _error("internal", str(exc), request_id, reason="reply_too_large"),
                            on_written=on_written,
                        )
                    except _ReplyTooLarge:
                        send(
                            _error("internal", str(exc), reason="reply_too_large"),
                            on_written=on_written,
                        )
                if action == "fatal":
                    return 1
        except _ReplyClosed:
            return 1
        finally:
            self.queued_terminals.put(None)
            _recover(self._unload)
        writer.join()
        return int(self.reply_closed)


def _terminate(_signum, _frame):
    raise SystemExit


def main(initial_load=None, *, kernels_path=None):
    signal.signal(signal.SIGTERM, _terminate)
    reply_fd = os.dup(1)
    worker = None
    try:
        os.dup2(2, 1)
        worker = _Worker(reply_fd, kernels_path=kernels_path)
        if initial_load is not None:
            action, request = _parse_request(_payload(initial_load))
            reply = worker._load(request) if action == "request" else request
            if reply["type"] != "loaded":
                raise SystemExit(reply["msg"])
        return worker.run()
    finally:
        if initial_load is not None and worker is not None and worker._loaded:
            _recover(worker._unload)
        os.close(reply_fd)


if __name__ == "__main__":
    from .cli import configure_tt_logging

    configure_tt_logging()
    raise SystemExit(main())
