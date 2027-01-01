# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""tensix-runner's command line.

tensix-runner download NAME [--repo ORG/NAME] [--dir DIR] [--variant FOLDER]
    fetch a Hugging Face export into DIR or DIR/FOLDER (DIR defaults to exports/<repo name>)
tensix-runner info [--device-id N]                          what ttnn reports about the device
tensix-runner check EXPORT [--host | --device] [--layers 0,1]
    every decoder projection packs at its format without moving a value: --host with
    torch alone (no ttnn), by default through ttnn's packer, with --device also through DRAM
tensix-runner pcc EXPORT [--layers 0,17] [--prefill 32 --decode 2] [--greedy 8]
    device layers on transformers' inputs, and greedy tokens, against transformers on the CPU
tensix-runner forecast EXPORT --input FILE.csv --horizon H
    independent univariate forecasts on the native Chronos-3 quantile grid
tensix-runner embed EXPORT TEXT... [--max-seq 4096] [--dimensions N] [--truncate]
    [--image FILE]... [--query] [--multi-vector]
    normalized embeddings as a JSON array (images and token vectors: granite_vision)
tensix-runner image EXPORT_DIR PROMPT --out FILE.png
    generate one PNG with Z-Image-Turbo or Ming-Image (RGBA)
tensix-runner minimax-h3-image EXPORT [--taps FILE] [--vae DIR] [--out FILE.png]
    run pruned MiniMax-H3-Image DiT (rank-8 AdaLN + 6-step PDD) and optional 24L ViT VAE
tensix-runner remove-background EXPORT PICTURE --out FILE.png [--mask FILE.png]
    cut the foreground out of one picture with BEN3 (RGBA PNG)
tensix-runner run EXPORT PROMPT [--max-new N] [--raw] [--think]     one prompt, greedy
tensix-runner chat EXPORT [--system TEXT]                           a conversation on the terminal
tensix-runner transcribe EXPORT FILE.wav [--language CODE]   text from consecutive audio windows
tensix-runner bench EXPORT [--pp 512] [--tg 128] [--depth 0]        llama-bench's pp and tg, timed here
"""

import argparse
import json
import math
import os
import signal
import stat
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from glob import escape
from pathlib import Path
from types import SimpleNamespace

from . import HF_NAMESPACE, image_api
from .export import GRANITE_VISION, check_text_prompt, checkpoint_model_type, is_chronos3
from .models import FAMILIES, check_modes, trace_unsupported_reason

DEFAULT_MAX_NEW = 2048
THINKING_MAX_NEW = 8192
FIRST_RUN_MESSAGE = "Compiling kernels, only on the first run"
FIRST_RUN_DELAY_S = 5.0
_SERVE_SPEECH_TYPES = frozenset(
    {"whisper", "parakeet_tdt", "tinyasr", "qwen3_tts", "granite_speech"}
)
_THINKING_TAGS = (
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|thought|>", "<|end_of_thought|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
    ("<|start_thought|>", "<|end_thought|>"),
    ("<|channel>thought", "<channel|>"),
    ("<|channel|>analysis", "<|end|>"),
)


def configure_tt_logging(*, verbose=False):
    """Hide TT-Metal/TT-NN info and warning logs unless --verbose or a level env var is set."""
    if verbose:
        return
    if os.environ.get("TT_METAL_LOGGER_LEVEL") or os.environ.get("TT_LOGGER_LEVEL"):
        return
    os.environ["TT_METAL_LOGGER_LEVEL"] = "ERROR"
    os.environ["TT_LOGGER_LEVEL"] = "ERROR"
    os.environ.setdefault("LOGURU_LEVEL", "ERROR")  # ttnn prints its configuration on import


def _slow_dispatch():
    if os.environ.get("TT_METAL_SIMULATOR"):
        return "TT_METAL_SIMULATOR is set"
    if os.environ.get("TT_METAL_SLOW_DISPATCH_MODE", "").strip() not in ("", "0"):
        return "TT_METAL_SLOW_DISPATCH_MODE is set"
    return None


def _resolve_trace(a, ex=None, *, chips=None, reason=None, stream=None):
    """Resolve a tri-state trace option (True=insist, False=off, None=auto) to a bool."""
    req = getattr(a, "trace", False)
    if req is False:
        return False
    if req is True:
        return True
    why = reason if reason is not None else _slow_dispatch()
    if why is None and ex is not None:
        n_chips = getattr(a, "chips", 1) if chips is None else chips
        why = trace_unsupported_reason(ex, chips=n_chips)
    if why is not None:
        print(f"trace: off ({why}; running eager)", file=stream or sys.stderr, flush=True)
        return False
    return True


def _is_dram_oom(exc):
    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, (RuntimeError, ValueError)):
        msg = str(exc).lower()
        if "out of memory" in msg:
            return True
        if "dram" in msg and any(
            word in msg for word in ("free", "need", "fit", "capacity", "exceed", "bytes")
        ):
            return True
    return False


def _raise_with_trace_oom_hint(exc, trace_mb):
    """Attach a --no-trace hint to a DRAM OOM raised while a trace region is reserved."""
    if not trace_mb or not _is_dram_oom(exc):
        raise exc
    hint = (
        f" ({trace_mb} MiB is reserved for the decode trace; "
        "retry with --no-trace to free that DRAM)"
    )
    if "--no-trace" in str(exc):
        raise exc
    exc_type = type(exc) if type(exc) in (MemoryError, RuntimeError, ValueError) else MemoryError
    raise exc_type(f"{exc}{hint}") from exc


class FirstRunNotice:
    """Print one line if a first device program build runs longer than five seconds."""

    def __init__(self, *, delay=FIRST_RUN_DELAY_S, stream=None):
        self.delay = delay
        self.stream = stream
        self._announced = False
        self._told = False
        self._lock = threading.Lock()
        self._timer = None

    def _fire(self):
        with self._lock:
            if self._announced:
                return
            self._announced = True
            print(FIRST_RUN_MESSAGE, file=self.stream or sys.stderr, flush=True)

    def _cancel_locked(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def start(self):
        with self._lock:
            self._cancel_locked()
            if self._announced or os.environ.get("TT_METAL_SIMULATOR"):
                return
            timer = threading.Timer(self.delay, self._fire)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def stop(self):
        with self._lock:
            self._cancel_locked()

    def compiled(self):
        """True once after the line was printed: the times just measured contain the compiling."""
        with self._lock:
            new = self._announced and not self._told
            self._told = self._announced
            return new

    @contextmanager
    def watch(self):
        self.start()
        try:
            yield
        finally:
            self.stop()

    def wrap_tokens(self, on_token):
        """Watch prefill (until token 1) and the first decode step (until token 2)."""
        seen = 0

        def wrapped(token):
            nonlocal seen
            seen += 1
            if seen == 1:
                self.start()
            elif seen == 2:
                self.stop()
            return on_token(token)

        return wrapped


def _has_open_thinking_tag(text):
    """True when rendered text leaves a thinking block open at the end of the prompt."""
    for start, end in _THINKING_TAGS:
        pos = text.rfind(start)
        if pos != -1 and pos > text.rfind(end):
            return True
    return False


def _has_closed_empty_thinking_tail(text):
    """True when a template closed an empty thinking block at the end of the prompt."""
    tail = text.rstrip()
    for start, end in _THINKING_TAGS:
        if tail.endswith(end):
            pos = tail.rfind(start)
            if pos != -1 and not tail[pos + len(start) : -len(end)].strip():
                return True
    return False


def _prompt_tail(rendered, messages):
    """Suffix of rendered text after the last message's content, ignoring user-written tags."""
    if not messages:
        return rendered
    content = messages[-1].get("content")
    if isinstance(content, str) and content:
        pos = rendered.rfind(content)
        if pos != -1:
            return rendered[pos + len(content) :]
    return rendered


def _template_opens_thinking(ex, rendered, messages, *, thinking=False):
    """True when the chat template opens a thinking block for the assistant turn."""
    if rendered is None:
        return False
    tail = _prompt_tail(rendered, messages)
    if _has_open_thinking_tag(tail):
        return True
    if thinking and messages is not None and getattr(ex, "model_type", None) != "qwen4_moe_text":
        from . import generate as g

        try:
            closed_render = g.chat_prompt(ex, messages, thinking=False)
        except Exception:  # noqa: BLE001
            return False
        return _has_closed_empty_thinking_tail(_prompt_tail(closed_render, messages))
    return False


def _resolve_max_new(a, ex, ids, *, rendered=None, messages=None, max_seq=None, multimodal=False):
    """Return (limit, capped_by_context) for run or chat, validating against max_seq."""
    from . import generate as g

    seq_limit = a.max_seq if max_seq is None else max_seq
    if a.max_new is not None:
        g.check_count(a.max_new)
        if a.max_new and len(ids) + a.max_new - 1 > seq_limit:
            if multimodal:
                raise ValueError("expanded multimodal prompt and generation exceed --max-seq")
            raise ValueError(
                f"{len(ids)} prompt tokens and --max-new {a.max_new} exceed --max-seq {seq_limit}"
            )
        return a.max_new, False
    remaining = seq_limit - len(ids) + 1
    if remaining <= 0:
        if multimodal:
            raise ValueError("expanded multimodal prompt exceeds --max-seq")
        raise ValueError(f"{len(ids)} prompt tokens exceed --max-seq {seq_limit}")
    opens = not getattr(a, "raw", False) and _template_opens_thinking(
        ex, rendered, messages, thinking=getattr(a, "think", False)
    )
    target = THINKING_MAX_NEW if opens else DEFAULT_MAX_NEW
    return min(target, remaining), remaining < target


def _context_limit(ex, max_seq):
    """--max-seq, or a Pebble export's own number of positions when that is smaller."""
    if FAMILIES.get(getattr(ex, "model_type", None)) == "pebble":
        return min(max_seq, ex.pebble.max_positions)
    return max_seq


def _limit_notice(limit, max_seq, capped_by_context):
    if capped_by_context:
        return f"[stopped at {limit} tokens: context limit (--max-seq {max_seq}) reached]"
    return f"[stopped at the {limit}-token limit]"


def _is_embedding_dir(root):
    try:
        man = json.loads((Path(root).expanduser() / "quant4.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(man, dict) and man.get("embedding") is not None


def ints(s):
    return {int(x) for x in s.split(",") if x != ""}


def _check_layers(ex, layers):
    if layers is None:
        return
    if not layers:
        raise SystemExit("--layers requires at least one layer number")
    if getattr(ex, "model_type", None) == "tinyasr":
        raise NotImplementedError("TinyASR checks the full model")
    if getattr(ex, "model_type", None) == "whisper":
        ex.speech_config.select("encoder", layers)
        return
    if getattr(ex, "model_type", None) == "parakeet_tdt":
        count = ex.parakeet_config.layers
        for layer in sorted(layers):
            if not 0 <= layer < count:
                raise SystemExit(f"layer {layer} is outside 0..{count - 1}")
        return
    if getattr(ex, "model_type", None) == "chronos3":
        count = ex.chronos3.cfg.layers
    elif getattr(ex, "model_type", None) == "Gr00tN1d7":
        count = ex.config.get("select_layer", 16)
    elif hasattr(ex, "gr00t_spec"):
        count = ex.gr00t_spec.lm_layers
    elif getattr(ex, "model_type", None) == "flung":
        count = ex.config["depth"]
    elif getattr(ex, "model_type", None) in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
        count = ex.config["num_layers"]
    elif ex.text_config.get("model_type") == "RLDX-1":
        count = ex.text_config["select_layer"]
    else:
        count = ex.text_config["num_hidden_layers"]
    for layer in sorted(layers):
        if getattr(ex, "model_type", None) == "glm4_moe_lite" and layer == count:
            raise NotImplementedError(f"model.layers.{layer}: prediction is unsupported")
        if not 0 <= layer < count:
            raise SystemExit(f"layer {layer} is outside 0..{count - 1}")
        if not any(i == layer for i, _ in ex.formats):
            raise SystemExit(f"layer {layer} has no matrices in the manifest")


def _image_bundle_layout(files, prefix):
    return f"{prefix}config.json" in files and (
        f"{prefix}text_encoder/tensix_pack.json" in files
        or f"{prefix}transformer/tensix_pack.json" in files
        or (
            f"{prefix}manifest.json" in files
            and f"{prefix}scheduler/scheduler_config.json" in files
        )
    )


def _repo_segments(name):
    parts = name.split("/")
    if any(part in ("", ".", "..") for part in parts) or any(
        char in "\\:" or ord(char) < 32 for char in name
    ):
        raise SystemExit(f"Unsafe repository-relative path {name!r}.")
    return parts


def _download_layout(files, variant):
    """Return the exact download files and the selected export folder, if any."""
    files = set(files)
    for name in files:
        _repo_segments(name)
    if variant is not None:
        variant = variant.removesuffix("/")
        _repo_segments(variant)

    def has_weights(prefix):
        if f"{prefix}config.json" not in files:
            return False
        return (
            f"{prefix}model.safetensors" in files
            or f"{prefix}model.safetensors.index.json" in files
            or {f"{prefix}export.json", f"{prefix}top.safetensors"} <= files
        )

    image_roots = {
        p.removesuffix("config.json")
        for p in files
        if (p == "config.json" or p.endswith("/config.json"))
        and _image_bundle_layout(files, p.removesuffix("config.json"))
    }
    root_declared = "quant4.json" in files or "" in image_roots
    candidates = {p.split("/", 1)[0] for p in files if "/" in p}
    if "" in image_roots:
        candidates.difference_update(
            (
                "text_encoder",
                "transformer",
                "vae",
                "tokenizer",
                "scheduler",
                "mllm",
                "connector",
                "condition",
            )
        )
    declared = {p for p in candidates if f"{p}/quant4.json" in files}
    if variant is None and (root_declared or (not declared and has_weights(""))):
        return sorted(files), None

    folders = sorted(
        declared
        | {p for p in candidates if has_weights(f"{p}/")}
        | {prefix.rstrip("/") for prefix in image_roots if prefix}
    )
    if not folders:
        if root_declared or has_weights(""):
            raise SystemExit(f"Unknown variant {variant!r}. This repo has one export at its root.")
        raise SystemExit(
            "No export found. Expected quant4.json at the root or in a top-level folder."
        )

    if variant is None:
        if len(folders) > 1:
            raise SystemExit(f"Choose an export folder with --variant ({', '.join(folders)}).")
        variant = folders[0]
    elif variant not in folders:
        raise SystemExit(
            f"Unknown variant {variant!r}. Available export folders are {', '.join(folders)}."
        )
    return sorted(name for name in files if name.startswith(f"{variant}/")), variant


def _check_download_cache(root_fd, directory):
    # The Hub also writes locks, metadata and partial files under this directory.
    with ExitStack() as cache:
        try:
            fd = root_fd
            for part in (".cache", "huggingface"):
                fd = os.open(part, directory, dir_fd=fd)
                cache.callback(os.close, fd)
        except FileNotFoundError:
            return
        for _, dirs, files, parent_fd in os.fwalk(".", dir_fd=fd):
            for name in dirs + files:
                mode = os.stat(name, dir_fd=parent_fd, follow_symlinks=False).st_mode
                if not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):
                    raise OSError(f"unexpected entry in Hub download cache: {name!r}")


def _check_download_paths(root, files, *, required):
    """Walk each selected pathname relative to a directory descriptor without following links."""
    directory = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    path = root
    try:
        with ExitStack() as handles:
            try:
                root_fd = os.open(root, directory)
            except FileNotFoundError:
                if not required:
                    return
                raise
            handles.callback(os.close, root_fd)
            if not required:
                path = root / ".cache" / "huggingface"
                _check_download_cache(root_fd, directory)
            for name in files:
                path = root / name
                *parents, leaf = name.split("/")
                with ExitStack() as ancestry:
                    fd = root_fd
                    try:
                        for part in parents:
                            fd = os.open(part, directory, dir_fd=fd)
                            ancestry.callback(os.close, fd)
                        mode = os.stat(leaf, dir_fd=fd, follow_symlinks=False).st_mode
                    except FileNotFoundError:
                        if required:
                            raise
                        continue
                    if not stat.S_ISREG(mode):
                        raise OSError("expected a regular file")
    except OSError as exc:
        raise SystemExit(f"Unsafe download path {path}: {exc}") from exc


def cmd_download(a):
    from huggingface_hub import HfApi, snapshot_download

    repo = a.repo or f"{HF_NAMESPACE}/{a.name}"
    out = Path(a.dir or Path("exports") / repo.split("/")[-1]).expanduser()
    files = set(HfApi().list_repo_files(repo))
    selected, folder = _download_layout(files, a.variant)
    root = out.parent.resolve() / out.name
    _check_download_paths(root, selected, required=False)
    snapshot_download(repo, local_dir=root, allow_patterns=[escape(name) for name in selected])
    path = root / folder if folder else root
    prefix = f"{folder}/" if folder else ""
    validate_export = _image_bundle_layout(files, prefix) or f"{prefix}quant4.json" not in files
    # Export reports missing required assets for layouts it validates.
    _check_download_paths(root, selected, required=not validate_export)
    if validate_export:
        from .export import Export

        ex = Export(path)
        try:
            if ex.z_image is None and ex.ming_image is None:
                ex.part(ex.head_name)  # validate the head and shard index before reporting success
        finally:
            ex.close()
    print(f"{repo} -> {path}")
    return 0


def cmd_speak(a):
    from .export import Export
    from .models.qwen3_tts import speak

    ex = Export(a.export)
    try:
        a.trace = _resolve_trace(a, ex)
        if a.trace and getattr(a, "chips", 1) > 1:
            raise NotImplementedError("qwen3_tts: trace requires 1 chip")
        trace_mb = getattr(a, "trace_mb", 64) if a.trace else 0
        try:
            return speak(ex, a)
        except (MemoryError, RuntimeError, ValueError) as exc:
            _raise_with_trace_oom_hint(exc, trace_mb)
    finally:
        ex.close()


def cmd_info(a):
    from importlib.metadata import version

    import ttnn

    from .device import info, open_device

    dev = open_device(a.device_id, **_mesh(a))
    try:
        print(f"ttnn {version('ttnn')}: {info(dev)}")
    finally:
        ttnn.close_device(dev)
    return 0


def _export_checks(ex, layers, head, check, device, host):
    """The selected matrix checks and any separate vector checks for this export."""
    from .models.gemma4 import export_checks, needs_memory_plan

    if needs_memory_plan(ex):
        return export_checks(ex, layers, head, check, device, host)

    def matrices():
        head_fmt = ex.head_format
        if device is not None and ex.model_type == "nemotron_h":
            from .models import load

            resident = load(ex, device, max_seq=32, layers=layers, head=True)
            for layer, proj, fmt, name in ex.matrices(layers):
                yield f"layer {layer} {proj}", fmt, resident.packed_equal(layer, proj, name)
            yield "head", head_fmt, resident.packed_equal(None, "head", head)
            return

        qwen_moe = ex.is_qwen35_moe or ex.is_qwen4_moe
        check_bf16 = host or qwen_moe or ex.model_type in ("hunyuan_v1_dense", "unlimited_svg")
        for layer, proj, fmt, name in ex.matrices(layers):
            if fmt == "bf16" and not check_bf16:
                continue  # bf16 packs as it is stored
            for label, w in ex.projection_parts(layer, proj, name):
                yield label, fmt, check(w, fmt)

        if qwen_moe or ex.model_type in (
            "gigachat4",
            "inkling2_loop",
            "inkling2_loop_text",
            "unlimited_svg",
        ):
            part = ex.part(head)
            # Whole output tiles preserve every exponent group while bounding memory use.
            exact = all(
                check(part[start : start + 1024], head_fmt)
                for start in range(0, part.get_shape()[0], 1024)
            )
            yield f"head {head}", head_fmt, exact
        elif head_fmt != "bf16" or check_bf16:
            yield "head", head_fmt, check(ex.get(head), head_fmt)

    return matrices(), ()


def _validate_policy_assets(ex, processor, instruction):
    """Validate local processor and export metadata before opening a Tensix device."""
    from .models.rldx_io import JOINTS, prompt_ids, text_positions

    vlm = {}
    for name in ("config.json", "preprocessor_config.json"):
        path = processor / name
        if not path.is_file():
            raise ValueError(f"{processor}: supply the local GR-1 backbone files with --processor")
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{path}: invalid JSON ({exc})") from exc
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a JSON object")  # noqa: TRY004
        if name == "config.json":
            vlm = data
    if not (processor / "tokenizer.json").is_file():
        raise ValueError(
            f"{processor}: missing tokenizer.json; serialize it from the processor directory first"
        )
    if not any((processor / n).is_file() for n in ("chat_template.jinja", "chat_template.json")):
        tok_cfg = processor / "tokenizer_config.json"
        if not tok_cfg.is_file():
            raise ValueError(f"{processor}: missing chat template and tokenizer_config.json")
        try:
            cfg_data = json.loads(tok_cfg.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{tok_cfg}: invalid JSON ({exc})") from exc
        if not isinstance(cfg_data, dict) or not cfg_data.get("chat_template"):
            raise ValueError(f"{tok_cfg}: missing chat_template")
    ids = prompt_ids(processor, instruction)
    if "image_token_id" not in vlm:
        raise ValueError(f"{processor / 'config.json'}: missing image_token_id")
    text_positions(ids, vlm["image_token_id"])
    emb_path = ex.root / "processor" / "embodiment_id.json"
    if not emb_path.is_file():
        raise ValueError(f"{emb_path}: missing embodiment_id.json")
    try:
        emb = json.loads(emb_path.read_text())
        category = emb["general_embodiment"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{emb_path}: invalid embodiment_id.json ({exc})") from exc
    if type(category) is not int:
        raise ValueError(f"{emb_path}: general_embodiment must be an integer")
    stats_path = ex.root / "processor" / "statistics.json"
    if not stats_path.is_file():
        raise ValueError(f"{stats_path}: missing statistics.json")
    try:
        stats = json.loads(stats_path.read_text())["general_embodiment"]
        for field in ("state", "action"):
            for q in ("q01", "q99"):
                values = [v for joint in JOINTS for v in stats[field][joint][q]]
                if len(values) != 29 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in values
                ):
                    raise ValueError(f"{field}.{q} must contain 29 finite numbers")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{stats_path}: invalid statistics.json ({exc})") from exc


def cmd_act(a):
    """Run a GR00T policy on a stored safetensors observation and write the action chunk."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from .device import info, open_device
    from .export import Export
    from .models import load
    from .models.gr00t_n17 import resolve_profile

    resolve_profile(a.profile)
    ex = Export(a.export)
    dev = None
    try:
        if not hasattr(ex, "gr00t_formats"):
            raise NotImplementedError("act requires a GR00T export")
        with safe_open(a.observation, framework="pt") as f:
            keys = set(f.keys())
            state = f.get_tensor("state")
            init_noise = f.get_tensor("init_noise")
            pixel_values = f.get_tensor("pixel_values") if "pixel_values" in keys else None
            input_ids = f.get_tensor("input_ids") if "input_ids" in keys else None
            backbone_features = (
                f.get_tensor("backbone_features") if "backbone_features" in keys else None
            )
            image_mask = (
                f.get_tensor("image_token_mask").reshape(-1).tolist()
                if "image_token_mask" in keys
                else None
            )
        seq_len_vl = (
            len(image_mask)
            if image_mask is not None
            else (
                backbone_features.shape[-2]
                if backbone_features is not None
                else (input_ids.shape[-1] if input_ids is not None else 96)
            )
        )
        options = {}
        if hasattr(ex, "gr00t_spec"):
            if a.trace is True:
                raise NotImplementedError("GR00T Eagle policies require eager execution")
            if backbone_features is None and (pixel_values is None or input_ids is None):
                raise ValueError("provide backbone_features or both pixel_values and input_ids")
            if backbone_features is not None and (
                pixel_values is not None or input_ids is not None
            ):
                raise ValueError("choose either backbone_features or pixel_values and input_ids")
            if input_ids is not None:
                if input_ids.dtype not in (torch.int32, torch.int64) or tuple(
                    input_ids.shape
                ) not in ((seq_len_vl,), (1, seq_len_vl)):
                    raise ValueError("expected a single sequence of integer input_ids")
                if torch.any((input_ids < 0) | (input_ids >= ex.gr00t_spec.vocab_size)):
                    raise ValueError("GR00T input_ids outside the embedding vocabulary")
            options["backbone_features_only"] = backbone_features is not None
        trace = _resolve_trace(a, ex)
        a.trace = trace
        trace_mb = a.trace_mb if trace else 0
        import ttnn

        dev = open_device(
            a.device_id,
            trace_region_size=trace_mb << 20,
            **_mesh(a),
        )
        print(f"device: {info(dev)}", flush=True)
        try:
            model = load(
                ex,
                dev,
                eid=a.eid,
                profile=a.profile,
                seq_len_vl=seq_len_vl,
                image_token_mask=image_mask,
                **options,
            )
        except (MemoryError, RuntimeError, ValueError) as exc:
            _raise_with_trace_oom_hint(exc, trace_mb)
        try:
            d_state = model._put(state.float(), ttnn.float32)
            d_noise = model._put(init_noise.float(), ttnn.float32)
            d_pix = (
                model._put(pixel_values.float(), ttnn.float32) if pixel_values is not None else None
            )
            d_ids = (
                model._put(input_ids.to(torch.int32).reshape(1, -1), ttnn.uint32, row_major=True)
                if input_ids is not None
                else None
            )
            d_bb = (
                model._put(backbone_features.float(), ttnn.float32)
                if backbone_features is not None
                else None
            )
            fn = model.forward_traced if trace else model.forward
            with FirstRunNotice().watch():
                out = fn(
                    d_pix,
                    d_ids,
                    d_state,
                    d_noise,
                    eid=a.eid,
                    backbone_features=d_bb,
                )
            actions = ttnn.to_torch(out).float()
            save_file({"actions": actions.contiguous()}, a.output)
            print(f"{a.output}: {tuple(actions.shape)} ({a.profile}, eid={a.eid})")
        finally:
            model.release_trace()
    finally:
        try:
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()
    return 0


def cmd_policy(a):
    """Run the GR-1 policy on a stored observation and write its joint trajectory."""
    from safetensors.torch import save_file

    from .device import open_device
    from .models.rldx import Policy
    from .models.rldx_io import PolicyExport, observation

    ex = PolicyExport(a.export)
    try:
        obs = observation(a.observation)
        processor = Path(a.processor) if a.processor else ex.root / "backbone_processor"
        _validate_policy_assets(ex, processor, obs[2])
        import ttnn

        dev = open_device(a.device_id, **_mesh(a))
        try:
            model = Policy(ex, dev, processor)
            action = ttnn.to_torch(model.run(obs)).float()
            if tuple(action.shape) != (40, 29) or not action.isfinite().all():
                raise ValueError("the GR-1 action chunk must contain 40 x 29 finite joint values")
            save_file({"action": action.contiguous()}, a.output)
            print(f"{a.output}: 40 steps, 29 joints")
        finally:
            ttnn.close_device(dev)
    finally:
        ex.close()
    return 0


def cmd_check(a):
    from .export import Export

    ex = Export(a.export)
    dev = None
    n, bad = 0, []
    noun = "matrices"
    comparison = None

    try:
        layers = ints(a.layers) if a.layers else None
        _check_layers(ex, layers)
        if getattr(ex, "model_type", None) == "RLDX-1":
            from .models.rldx_io import check_policy

            ex.close()
            return check_policy(a.export, layers, a.host, a.device, a.device_id)
        if getattr(ex, "model_type", None) == "tinyasr":
            from .models.tinyasr_device import check_weights

            if a.device:
                from .device import open_device

                dev = open_device(a.device_id)
            count = check_weights(ex, a.host, dev)
            print(f"{ex.root.name}: {count} exact TinyASR tensor layouts")
            return 0
        if getattr(ex, "model_type", None) == "parakeet_tdt":
            from .models.parakeet_tdt import check_matrices

            if a.device:
                from .device import info, open_device

                dev = open_device(a.device_id, **_mesh(a))
                print(f"device: {info(dev)}", flush=True)
            t0 = time.monotonic()
            n, moved = check_matrices(ex, layers, a.host, dev)
            how = (
                "torch's dtype check"
                if a.host
                else ("ttnn through DRAM" if a.device else "ttnn's packer")
            )
            print(
                f"{ex.root.name}: {n - len(moved)} of {n} matrices exact ({how}) "
                f"in {time.monotonic() - t0:.0f} s"
            )
            return int(bool(moved))
        if hasattr(ex, "gr00t_formats"):
            if a.host:
                from .bfp import on_grid

                def check_g(w, fmt):
                    return on_grid(w, fmt)
            else:
                from . import weights

                if a.device:
                    from .device import info, open_device

                    dev = open_device(a.device_id, **_mesh(a))
                    print(f"device: {info(dev)}", flush=True)

                def check_g(w, fmt):
                    return weights.check(w, fmt, dev)

            t0 = time.monotonic()
            lm_prefix = ex.prefix + "layers."
            for name, fmt in ex.gr00t_formats.items():
                if layers is not None:
                    if not name.startswith(lm_prefix):
                        continue
                    layer_idx = int(name.removeprefix(lm_prefix).split(".", 1)[0])
                    if layer_idx not in layers:
                        continue
                n += 1
                if not check_g(ex.get(name), fmt):
                    bad.append(f"{name} ({fmt})")
                    print(f"MOVED {name} ({fmt})", flush=True)
            how = (
                "torch's grid check"
                if a.host
                else ("ttnn through DRAM" if a.device else "ttnn's packer")
            )
            print(
                f"{ex.root.name}: {n - len(bad)} of {n} matrices exact ({how}) "
                f"in {time.monotonic() - t0:.0f} s"
            )
            return int(bool(bad))
        if getattr(ex, "model_type", None) == "qwen3_tts":
            from .speech_export import check

            return check(ex, a, layers)
        if getattr(ex, "model_type", None) == GRANITE_VISION:
            from .models.granite_vision import check_export

            return check_export(ex, a, layers)
        if getattr(ex, "model_type", None) == "chronos3":
            if getattr(a, "kernels", None):
                raise NotImplementedError("Chronos-3 does not support --kernels")
            if a.device:
                from .device import info, open_device

                dev = open_device(a.device_id, **_mesh(a))
                print(f"device: {info(dev)}", flush=True)
            n = ex.chronos3.check(a.host, dev, layers)
            how = (
                "torch's grid check"
                if a.host
                else ("ttnn through DRAM" if a.device else "ttnn's packer")
            )
            print(f"{ex.root.name}: {n} of {n} matrices exact ({how})", flush=True)
            return 0
        if getattr(ex, "model_type", None) in (
            "minimax_h3_image_pruned_dit",
            "minimax_h3_image",
            "ben3",
        ):
            if ex.model_type != "ben3":
                from .models.minimax_h3_image import validate_export_layout

                validate_export_layout(ex)
            if a.host:
                from .bfp import on_grid

                def check_mmx(w, fmt):
                    return on_grid(w, fmt)
            else:
                from . import weights

                if a.device:
                    from .device import info, open_device

                    dev = open_device(a.device_id, **_mesh(a))
                    print(f"device: {info(dev)}", flush=True)

                def check_mmx(w, fmt):
                    return weights.check(w, fmt, dev)

            t0 = time.monotonic()
            for layer, proj, fmt, name in ex.matrices(layers):
                n += 1
                if not check_mmx(ex.get(name), fmt):
                    bad.append(f"layer {layer} {proj} ({fmt})")
                    print(f"MOVED layer {layer} {proj} ({fmt})", flush=True)
            how = (
                "torch's grid check"
                if a.host
                else ("ttnn through DRAM" if a.device else "ttnn's packer")
            )
            print(
                f"{ex.root.name}: {n - len(bad)} of {n} matrices exact ({how}) "
                f"in {time.monotonic() - t0:.0f} s"
            )
            return int(bool(bad))
        head = ex.head_name
        if ex.is_qwen35_moe:
            from .models.qwen35 import Config
            from .models.qwen35_moe import validate_weights

            cfg = Config(ex.text_config, moe=True)
            validate_weights(ex, cfg, range(cfg.layers) if layers is None else layers, head=True)
        elif ex.is_qwen4_moe:
            from .models.qwen4_moe import Config, validate_weights

            cfg = Config(ex.text_config)
            validate_weights(ex, cfg, range(cfg.layers) if layers is None else layers, head=True)
        elif ex.model_type == "gigachat4":
            layout = ex.gigachat4
            for spec in layout.selected(
                range(layout.cfg.layers) if layers is None else layers, True
            ):
                spec.validate(ex)
        elif ex.model_type == "unlimited_svg":
            from .models.unlimited_svg import Config, validate

            cfg = Config(ex.text_config)
            validate(ex, cfg, range(cfg.layers) if layers is None else layers)
        if a.host:
            from .bfp import on_grid

            def check_matrix(w, fmt):
                if fmt == "fp32":
                    return str(w.dtype) == "torch.float32"
                partial = (
                    ex.is_qwen35_moe
                    or ex.is_qwen4_moe
                    or ex.model_type
                    in (
                        "inkling2_loop",
                        "inkling2_loop_text",
                    )
                )
                if partial and fmt != "bf16" and w.shape[0] % 16:
                    # A partial final exponent group is zero-filled in the packed tile.
                    from torch.nn.functional import pad

                    w = pad(w, (0, 0, 0, -w.shape[0] % 16))
                return on_grid(w, fmt)
        else:
            from . import weights

            if a.device:
                from .device import info, open_device

                dev = open_device(a.device_id, **_mesh(a))
                print(f"device: {info(dev)}", flush=True)

            def check_matrix(w, fmt):
                return weights.check(w, fmt, dev)

        t0 = time.monotonic()
        if ex.model_type == "glm4_moe_lite":
            ids = range(ex.glm47.cfg.layers) if layers is None else sorted(layers)
            n = ex.glm47.check(ids, a.host, dev)
            print(f"{ex.root.name}: {n} of {n} matrices exact", flush=True)
            return 0
        if ex.model_type == "gpt_oss":
            from .models.gpt_oss import check_matrices

            return check_matrices(ex, layers, check_matrix, a.host, dev)

        if ex.model_type in ("qwen3_vl", "qwen3_vl_text"):
            from .qwen3_vl_check import ValueCheck, layout_checks

            comparison = ValueCheck()
            checks = layout_checks(ex, layers, dev, a.host, comparison=comparison)
            router_vectors = ()
            noun = "tensor layouts"
        elif ex.model_type == "whisper":

            def whisper_checks():
                items = [
                    (f"layer {layer} {proj}", fmt, name)
                    for layer, proj, fmt, name in ex.matrices(layers)
                ]
                items.append(("head", ex.head_format, head))
                for conv in ("conv1", "conv2"):
                    items.append((conv, "bf16", f"model.encoder.{conv}.weight"))
                for label, fmt, name in items:
                    yield f"{label} ({fmt})", check_matrix(ex.get(name).flatten(1), fmt)
                if not a.host:
                    import torch
                    import ttnn

                    table = ex.get(head)
                    packed = ttnn.as_tensor(
                        table, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev
                    )
                    yield head, torch.equal(ttnn.to_torch(packed), table)

            checks = whisper_checks()
            router_vectors = ()
        else:
            matrices, router_vectors = _export_checks(ex, layers, head, check_matrix, dev, a.host)
            checks = ((f"{label} ({fmt})", exact) for label, fmt, exact in matrices)
        for label, exact in checks:
            n += 1
            if not exact:
                bad.append(label)
                print(f"MOVED {label}", flush=True)
        vectors = list(router_vectors)
        for label, exact in vectors:
            if not exact:
                print(f"MOVED {label} (bf16)", flush=True)
    finally:
        try:
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()
    how = "torch's grid check" if a.host else ("ttnn through DRAM" if a.device else "ttnn's packer")
    if vectors:
        print(f"{sum(exact for _, exact in vectors)} of {len(vectors)} router vectors exact")
    if comparison is not None:
        how += f", signed zeros normalized = {comparison.normalized_zeros}"
    print(
        f"{ex.root.name}: {n - len(bad)} of {n} {noun} exact ({how}) in {time.monotonic() - t0:.0f} s"
    )
    return int(bool(bad) or any(not exact for _, exact in vectors))


def _check_pcc_args(a, *, lfm3=False, pebble=False):
    """Refuse a pcc command line that checks nothing or counts wrongly, before a device opens."""
    if a.image and (a.mtp or a.verify or a.spec or a.drift or a.window):
        raise NotImplementedError("image PCC supports --layers and --greedy")
    if a.prefill is None and not a.image:
        a.prefill = 32
    if a.prefill is not None and (
        a.prefill < 1
        or (
            not a.image
            and not getattr(a, "component", None)
            and getattr(a, "prompt_ids", None) is None
            and (a.drift or a.layers and not lfm3)
            and not pebble
            and a.prefill % 32
        )
    ):
        raise SystemExit(
            f"--prefill is {a.prefill}: it must be positive and a multiple of 32 for layer checks"
        )
    for option in ("decode", "spec", "verify", "window"):
        value = getattr(a, option)
        if value < 0:
            raise SystemExit(f"--{option} is {value}: it must be 0 or more")
    if a.verify == 1 or a.verify > (8 if a.kernels else 32):
        raise SystemExit("--verify must be 0 or between 2 and the supported row limit")
    if a.mtp and not 1 < a.prefill <= (8 if a.kernels else 32):
        raise SystemExit("--mtp requires --prefill between 2 and the supported row limit")
    if a.greedy < 0:
        raise SystemExit(f"--greedy is {a.greedy}: it must be 0 or more")
    if getattr(a, "free_running", False) and (not a.greedy or a.image):
        raise SystemExit("--free-running requires a text --greedy check")
    if getattr(a, "out", None) and not a.greedy:
        raise SystemExit("--out requires a speech --greedy check")
    if not math.isfinite(a.bar):
        raise SystemExit(f"--bar is {a.bar}: it must be a finite number")
    # one primary check a run (--greedy runs after it): --layers only selects for --spec and --verify
    primary = [
        name
        for name, on in (
            ("--mtp", a.mtp),
            ("--spec", a.spec),
            ("--verify", a.verify),
            ("--drift", a.drift),
            ("--layers", a.layers and not (a.spec or a.verify)),
        )
        if on
    ]
    if len(primary) > 1:
        raise SystemExit(f"pcc runs one of --mtp, --spec, --verify, --drift, --layers: {primary}")
    if not (a.layers or a.greedy or a.verify or a.spec or a.drift or a.mtp):
        raise SystemExit(
            "pcc checks nothing: give one of --layers, --greedy, --verify, --spec, --drift, --mtp"
        )
    if a.spec:
        from .generate import check_k

        try:
            check_k(a.k, bool(a.kernels))
        except ValueError as e:
            raise SystemExit(f"--k: {e}") from None


def _reference_only(a, ex, tokens):
    """pcc --greedy N --reference FILE --reference-only: transformers' greedy reference into FILE,
    with no device (for a host with the memory the reference needs)."""
    from . import pcc

    if not (a.greedy and a.reference) or a.window or a.layers or a.drift or a.mtp:
        raise SystemExit("--reference-only takes --greedy N and --reference FILE, nothing else")
    rope = ex.text_config.get("rope_scaling") or ex.text_config.get("rope_parameters") or {}
    if rope.get("rope_type", rope.get("type")) == "longrope":
        raise SystemExit("--reference-only does not support LongRoPE exports")
    t0 = time.monotonic()
    want, _ = pcc.greedy_reference(ex, tokens[: a.prefill], a.greedy, cache=a.reference)
    print(f"reference: {want} in {time.monotonic() - t0:.0f} s -> {a.reference}", flush=True)
    return 0


def cmd_pcc(a):
    explicit = getattr(a, "prompt_ids", None)
    if explicit is not None and (a.image or getattr(a, "audio", None) or is_chronos3(a.export)):
        raise SystemExit("--prompt-ids requires a text PCC check")
    if is_chronos3(a.export):
        if any(getattr(a, k, None) for k in ("audio", "stack", "language")):
            raise NotImplementedError("Chronos-3 PCC uses --input and --horizon")
        from .models.chronos3_pcc import command

        return command(a)
    if any(getattr(a, k, None) is not None for k in ("input", "horizon", "base")):
        raise NotImplementedError("forecast PCC options require Chronos-3")
    if checkpoint_model_type(a.export) == "tinyasr":
        from . import tinyasr_pcc
        from .export import Export

        ex = Export(a.export)
        try:
            return tinyasr_pcc.check(ex, a)
        finally:
            ex.close()
    if checkpoint_model_type(a.export) == "parakeet_tdt":
        from . import parakeet_pcc
        from .export import Export

        ex = Export(a.export)
        try:
            return parakeet_pcc.check(ex, a)
        finally:
            ex.close()
    if checkpoint_model_type(a.export) == GRANITE_VISION:
        from .granite_vision_pcc import command

        return command(a)
    if checkpoint_model_type(a.export) == "flung":
        from . import flung_pcc
        from .export import Export

        ex = Export(a.export)
        try:
            return flung_pcc.check(ex, a)
        finally:
            ex.close()
    if getattr(a, "text", None) or getattr(a, "query", False):
        raise NotImplementedError("--text and --query are for granite_vision PCC")
    if any(getattr(a, k, None) for k in ("audio", "stack", "language")):
        mtype = checkpoint_model_type(a.export)
        if mtype in ("gemma4", "gemma4_text", "gemma4_unified", "gemma4_unified_text"):
            if getattr(a, "stack", None) or getattr(a, "language", None):
                raise NotImplementedError("Gemma 4 multimodal pcc uses --image and/or --audio")
            from .gemma4_pcc import multimodal_pcc

            return multimodal_pcc(a)
        if getattr(a, "image", None) or getattr(a, "max_seq", None) is not None:
            raise NotImplementedError("Whisper pcc supports --layers and --greedy")
        if a.stack == "frontend":
            raise NotImplementedError("--stack frontend requires a Parakeet TDT export")
        from . import whisper_pcc
        from .export import Export

        ex = Export(a.export)
        try:
            if ex.model_type == "granite_speech":
                from . import granite_speech_pcc

                return granite_speech_pcc.check(ex, a)
            if a.stack == "projector":
                raise NotImplementedError("--stack projector requires a Granite Speech export")
            return whisper_pcc.check(ex, a)
        finally:
            ex.close()
    model_type = checkpoint_model_type(a.export)
    pebble = FAMILIES.get(model_type) == "pebble"
    _check_pcc_args(a, lfm3=model_type in ("lfm2", "lfm3", "lfm3_omni"), pebble=pebble)
    if a.image:
        if checkpoint_model_type(a.export) in (
            "gemma4",
            "gemma4_text",
            "gemma4_unified",
            "gemma4_unified_text",
        ):
            from .gemma4_pcc import multimodal_pcc

            return multimodal_pcc(a)
        from .qwen3_vl_pcc import image_pcc

        return image_pcc(a)

    from . import pcc, tp4_dense
    from .device import info, open_device
    from .export import Export
    from .models import load

    ex = Export(a.export)
    dev = model = None
    bad = []
    try:
        giga = getattr(ex, "model_type", None) == "gigachat4"
        if getattr(ex, "model_type", None) == "glm4_moe_lite" and (
            a.mtp or a.verify or a.spec or a.window
        ):
            raise NotImplementedError(
                "glm4_moe_lite: prediction, speculative verification and sliding attention "
                "are unsupported"
            )
        if a.window and getattr(ex, "model_type", None) in (
            "glm4v",
            "glm4v_text",
            "ministral3",
            "gigachat4",
            "flung",
            "inkling2_loop",
            "inkling2_loop_text",
            "mobilellm_r2",
            "unlimited_svg",
            "qwen3_omni_moe",
            "qwen3_omni_moe_text",
        ):
            raise NotImplementedError(f"{ex.model_type} does not support --window")
        if getattr(ex, "model_type", None) == "nemotron_h":
            for flag in ("mtp", "spec", "verify", "window"):
                if getattr(a, flag):
                    raise NotImplementedError(f"Nemotron-H does not support --{flag}")
        check_modes(ex, speculative=a.mtp or a.spec or a.verify)
        layers = sorted(ints(a.layers)) if a.layers else None
        if getattr(ex, "model_type", None) == "qwen3_tts":
            from .speech_pcc import check

            return check(ex, a)
        if getattr(a, "component", None):
            raise NotImplementedError("--component is only supported for Qwen3-TTS")
        if getattr(a, "out", None):
            raise NotImplementedError("PCC WAV output requires Qwen3-TTS")
        _text_only(ex)
        if explicit is not None and not (giga or pebble) and (layers or a.drift) and a.prefill % 32:
            raise SystemExit("--prefill must be a multiple of 32 for layer checks")
        if a.window and ex.model_type == "qwen2":
            raise NotImplementedError("Qwen2 does not support pcc --window")
        if a.window and pebble:
            raise NotImplementedError("Pebble pcc --window")
        if a.window and ex.model_type in ("qwen3_vl", "qwen3_vl_text"):
            raise NotImplementedError("Qwen3-VL does not support sliding text attention")
        _check_layers(ex, layers)
        if getattr(a, "routes", False) and (
            ex.model_type
            not in (
                "minicpm5_moe",
                "hy_v3",
                "flint",
                "bailing_hybrid",
                "raon1_mini",
                "unlimited_svg",
                "qwen3_omni_moe",
                "qwen3_omni_moe_text",
            )
            or not layers
        ):
            raise SystemExit(
                "--routes requires --layers and a MiniCPM5 MoE, HY-V3, flint, Ling-3.0, "
                "Raon-1-mini, Unlimited-SVG or Qwen3-Omni-MoE (dots.scribe) export"
            )
        if a.window and ex.model_type == "hunyuan_v1_dense":
            raise NotImplementedError("Hunyuan does not support a sliding window")
        if a.window and getattr(ex, "is_qwen4_moe", False):
            raise NotImplementedError("Qwen4 MoE does not support a sliding window")
        if (a.mtp or a.spec or a.verify) and getattr(ex, "is_qwen35_moe", False):
            raise NotImplementedError(
                "MTP drafting and speculative verification are unsupported for Qwen3.5 MoE"
            )
        n = a.prefill + a.decode + (1 if a.mtp else 0)  # MTP reads one token past the prompt
        if pebble and not layers:
            n = a.prefill  # only the layer checks decode the --decode tokens
        needed = max(n + a.verify + a.spec + (a.k if a.spec else 0) + 1, a.prefill + a.greedy)
        if (giga or pebble) and not (a.mtp or a.spec or a.verify):
            needed = max(n, a.prefill + a.greedy - 1)
        if pebble:
            ex.pebble.check_context(needed)
        max_seq = getattr(a, "max_seq", None)
        if max_seq is None:
            max_seq = max(256, -(-needed // 32) * 32)
        elif max_seq < needed or max_seq % 32:
            raise SystemExit(f"--max-seq {max_seq} must be a multiple of 32 and at least {needed}")
        prompt_n = max(n, a.prefill + a.verify + 1) if a.verify and explicit is not None else n
        tokens = (
            pcc.prompt_tokens(ex, prompt_n, explicit)
            if explicit is not None
            else pcc.prompt_tokens(ex, n)
        )
        attention = None
        if getattr(a, "attention_keys", False):
            if not giga or not layers or a.verify or a.spec:
                raise SystemExit("--attention-keys requires GigaChat4 --layers")
            from .models.gigachat4_pcc import AttentionCheck

            attention = AttentionCheck(ex.gigachat4.cfg, layers, a.prefill, len(tokens))
            if not attention.layers:
                raise SystemExit("--attention-keys needs at least one MLA layer")
        if getattr(a, "reference_only", False):
            return _reference_only(a, ex, tokens)
        import ttnn

        dev = open_device(a.device_id, **_mesh(a))
        print(f"device: {info(dev)}", flush=True)
        t0 = time.monotonic()
        # the whole model for greedy tokens, else only the layers compared (a verify check takes
        # --layers as the model's layers, with the head)
        options = _lofi_options(a)
        if a.window and ex.model_type == "lfm3":
            options["window"] = a.window
        if (
            getattr(a, "chips", 1) == 4
            and ex.model_type in ("qwen3_5", "qwen3_5_text")
            and (a.mtp or a.verify or a.spec)
        ):
            options["tp4_text"] = False
        model_layers = (
            None if a.greedy or a.drift or ((a.verify or a.spec) and not layers) else layers or []
        )
        if giga and model_layers is None and (layers or a.drift):
            # These checks inspect model.layers, so they need every selected layer resident.
            model_layers = range(ex.gigachat4.cfg.layers)
        model = load(
            ex,
            dev,
            max_seq=max_seq,
            layers=model_layers,
            head=a.greedy > 0 or a.verify > 0 or a.spec > 0 or a.drift or a.mtp,
            **options,
        )
        print(f"loaded in {time.monotonic() - t0:.0f} s", flush=True)
        _report_kernels(model)
        overrides = None
        if a.window:  # both sides: the model and the reference
            model.cfg.window = a.window
            overrides = {"sliding_window": a.window}
        if a.mtp:
            from .models.qwen35 import Mtp

            res = pcc.check_mtp(
                model, Mtp(model), tokens, a.prefill, lambda s: print(s, flush=True)
            )
            if not math.isfinite(res[0]) or res[0] < a.bar or res[4]:
                bad.append("mtp")
        elif a.spec:
            from . import generate as g
            from .models.qwen35 import Mtp

            mtp = Mtp(model)
            prompt = tokens[: a.prefill]
            plain, _, t_plain = g.generate(model, prompt, a.spec)
            spec, _, t_spec, kept = g.speculate(model, mtp, prompt, a.spec, a.k)
            same = sum(x == y for x, y in zip(plain, spec))
            print(
                f"spec k={a.k}: {same} of {a.spec} tokens equal to plain; kept a round {kept}"
                f"\n plain {plain}\n spec  {spec}\n (plain {t_plain:.0f} s, spec {t_spec:.0f} s)",
                flush=True,
            )
            if plain != spec:
                bad.append("spec")
        elif a.verify:
            more = (
                tokens[: a.prefill + a.verify + 1]
                if explicit is not None
                else pcc.prompt_tokens(ex, a.prefill + a.verify + 1)
            )
            keep = max(1, a.verify - 1)
            ver, seq, after = pcc.check_verify(
                model, more, a.prefill, a.verify, keep, log=lambda s: print(s, flush=True)
            )
            if ver != seq or after != seq[keep]:
                bad.append("verify")
        elif a.drift:
            res = pcc.check_drift(
                model, tokens, a.prefill, lambda s: print(s, flush=True), overrides
            )
            bad += [k for k, (r, _) in res.items() if not math.isfinite(r) or r < a.bar]
        elif layers:
            if getattr(a, "routes", False):
                is_sparse = getattr(model.cfg, "is_sparse", None)
                sparse = [
                    i
                    for i in layers
                    if (is_sparse(i) if is_sparse else model.cfg.types[i] == "sparse")
                ]
                if sparse or ex.model_type != "unlimited_svg":
                    routes = pcc.check_routes(
                        model, tokens, a.prefill, sparse, lambda s: print(s, flush=True)
                    )
                    bad += [k for k, (same, n, _) in routes.items() if same != n]
            options = {"attention": attention} if attention is not None else {}
            res = pcc.check_layers(
                model,
                tokens,
                a.prefill,
                layers,
                lambda s: print(s, flush=True),
                overrides,
                **options,
            )
            bad += [k for k, (r, _) in res.items() if not math.isfinite(r) or r < a.bar]
        if a.greedy:
            # transformers first: the device decodes its tokens (teacher forcing), so a tie
            # within bf16 rounding at one step leaves the later steps comparable
            prompt = tokens[: a.prefill]
            ref = getattr(a, "reference", None)
            want, logits = pcc.greedy_reference(
                ex,
                prompt,
                a.greedy,
                pcc.reference_overrides(model, overrides),
                **({"cache": ref} if ref else {}),
            )
            if len(want) != a.greedy or len(logits) != a.greedy:
                raise ValueError(
                    f"the reference gave {len(want)} tokens and {len(logits)} logits rows, "
                    f"not the {a.greedy} asked for"
                )
            free = getattr(a, "free_running", False)
            got = [model.prefill(prompt)]  # a stop token is an ordinary token here: N steps run
            for k in range(a.greedy - 1):
                got.append(model.decode(got[-1] if free else want[k], a.prefill + k))
            compared = len(got)
            if free:
                compared = next(
                    (i + 1 for i, (g, w) in enumerate(zip(got, want)) if g != w), compared
                )
            same, ties, wrong = pcc.compare_greedy(
                got[:compared], want[:compared], logits[:compared]
            )
            print(
                f"greedy: {same} of {compared} steps equal, {len(ties)} ties within bf16 "
                f"{ties}, {len(wrong)} other differences {wrong}\n device {got}\n ref    {want}",
                flush=True,
            )
            if wrong or free and got != want:
                bad.append("greedy")
    finally:
        if tp4_dense.admitted(model):
            _close_generation(ex, dev, model)
        else:
            try:
                if dev is not None:
                    ttnn.close_device(dev)
            finally:
                ex.close()
    print(f"{len(bad)} below the bar {a.bar}" + (f": {bad}" if bad else ""))
    return 1 if bad else 0


class Stream:
    """Prints the decoded text of the tokens so far as each new token arrives."""

    def __init__(self, tok, stop):
        self.tok, self.stop, self.ids, self.shown = tok, stop, [], ""
        self.prefix = self.read = 0  # ids[prefix:read] are decoded again as the text's left context

    def __call__(self, t):
        if t in self.stop:
            return
        self.ids.append(t)
        # decode only the tokens since the last complete text, with the one before them as context
        before = self.tok.decode(self.ids[self.prefix : self.read])
        text = self.tok.decode(self.ids[self.prefix :])
        if len(text) > len(before) and not text.endswith("\ufffd"):  # else wait for a character
            new = text[len(before) :]
            print(new, end="", flush=True)
            self.shown += new
            self.prefix, self.read = self.read, len(self.ids)

    def finish(self):
        """Print what the held-back tail decodes to: a replacement character, from a literal one or
        an incomplete sequence at the end, is part of the output, not a wait for more bytes."""
        if self.read == len(self.ids):
            return
        before = self.tok.decode(self.ids[self.prefix : self.read])
        text = self.tok.decode(self.ids[self.prefix :])
        new = text[len(before) :]
        print(new, end="", flush=True)
        self.shown += new
        self.prefix, self.read = self.read, len(self.ids)


class HarmonyStream(Stream):
    """GPT-OSS's channels without their headers: the analysis between <think> and </think>, as other
    thinking models print it, then the text of the other channels."""

    MARKS = ("<|start|>", "<|channel|>", "<|message|>", "<|end|>")

    def __init__(self, tok, stop):
        super().__init__(tok, stop)
        self.start, self.channel, self.message, self.end = (
            tok.token_to_id(mark) for mark in self.MARKS
        )
        self.header = None  # the IDs of a header until <|message|>, None inside a message
        self.thinking = False

    def _show(self, text):
        print(text, end="", flush=True)
        self.shown += text

    def _close(self):
        """Print a held-back tail and start the next message without it as left context."""
        super().finish()
        self.prefix = self.read = len(self.ids)

    def __call__(self, t):
        if t in self.stop:
            return
        if t in (self.start, self.channel, self.end):
            self._close()
            self.header = []
        elif t == self.message and self.header is not None:
            thinking = self.tok.decode(self.header).strip().startswith("analysis")
            self.header = None
            if thinking != self.thinking:
                self._show("<think>\n" if thinking else "\n</think>\n\n")
            elif self.shown:
                self._show("\n\n")
            self.thinking = thinking
        elif self.header is not None:
            self.header.append(t)
        else:
            super().__call__(t)

    def finish(self):
        self._close()
        if self.thinking:
            self._show("\n</think>")
            self.thinking = False


def _stream(ex, tok, stop):
    """The printer for an export's output."""
    harmony = getattr(ex, "model_type", None) == "gpt_oss"
    return (HarmonyStream if harmony else Stream)(tok, stop)


def _text_only(ex):
    if getattr(ex, "model_type", None) == "tinyasr":
        raise NotImplementedError("TinyASR requires transcribe or pcc --audio")
    if getattr(ex, "model_type", None) == "whisper":
        raise NotImplementedError("Whisper requires transcribe or pcc --audio")
    if getattr(ex, "model_type", None) == "parakeet_tdt":
        raise NotImplementedError("Parakeet TDT requires transcribe or pcc --audio")
    if getattr(ex, "model_type", None) == "granite_speech":
        raise NotImplementedError("Granite Speech requires transcribe or pcc --audio")
    if getattr(ex, "model_type", None) == "qwen3_tts":
        raise NotImplementedError("use speak for Qwen3-TTS")
    if hasattr(ex, "gr00t_formats"):
        raise NotImplementedError("use act or check for GR00T policies")
    if getattr(ex, "model_type", None) in ("minimax_h3_image_pruned_dit", "minimax_h3_image"):
        raise NotImplementedError("use minimax-h3-image or check for MiniMax-H3-Image")
    if getattr(ex, "model_type", None) == "ben3":
        raise NotImplementedError("use remove-background or check for BEN3")


def _generation_export(a):
    from .export import Export

    ex = Export(a.export)
    try:
        if getattr(ex, "embedding", None) is not None:
            raise NotImplementedError("this export supports embed")
        if getattr(ex, "model_type", None) == "chronos3":
            raise NotImplementedError("Chronos-3 supports forecast and forecast PCC commands")
        _text_only(ex)
        a.trace = _resolve_trace(a, ex)
        check_modes(ex, trace=a.trace)
    except BaseException:
        ex.close()
        raise
    return ex


def _granite_transcribe(a):
    from .device import open_device
    from .export import Export
    from .generate import sampling_options, tokenizer
    from .models import load
    from .models.granite_speech import PROMPT, transcribe

    if (
        a.num_beams != 1
        or a.task != "transcribe"
        or a.timestamps
        or a.previous
        or a.prompt_ids is not None
        or a.spec
        or a.language is not None
    ):
        raise NotImplementedError(
            "Granite Speech transcribes each window greedily or sampled, with --prompt for the task"
        )
    if not a.do_sample and (a.temperature, a.top_k, a.seed) != (None, None, None):
        raise ValueError("--temperature, --top-k and --seed require --do-sample")
    ex = Export(a.export)
    dev = None
    try:
        a.trace = _resolve_trace(a, ex)
        check_modes(ex, trace=a.trace)
        sampling = None
        if a.do_sample:
            temperature = 1.0 if a.temperature is None else a.temperature
            top_k = 50 if a.top_k is None and temperature else a.top_k
            sampling = sampling_options(ex, temperature, top_k, a.seed)
        tok = tokenizer(ex)
        dev = open_device(a.device_id, **_mesh(a))
        model = load(ex, dev, max_seq=a.max_seq)
        transcribe(
            model,
            tok,
            a.wav,
            lambda text: print(text, flush=True),
            prompt=a.prompt or PROMPT,
            max_new=a.max_new,
            sampling=sampling,
        )
    finally:
        try:
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()


def _cohere_transcribe(a):
    from types import SimpleNamespace

    from .device import open_device
    from .generate import tokenizer
    from .models.cohere_transcribe_v2 import CohereTranscribeV2, transcribe

    if (
        a.do_sample
        or a.num_beams != 1
        or a.task != "transcribe"
        or a.timestamps
        or a.previous
        or a.prompt_ids is not None
        or a.spec
        or a.prompt is not None
        or (a.temperature, a.top_k, a.seed) != (None, None, None)
    ):
        raise NotImplementedError("Cohere Transcribe 2.0 takes --language and --device-id only")
    if a.trace is True:
        raise NotImplementedError("cohere_asr_v2: trace")
    a.trace = _resolve_trace(a, reason="cohere_asr_v2: trace")
    root = Path(a.export).expanduser()
    dev = None

    def load_model():
        nonlocal dev
        tok = tokenizer(SimpleNamespace(root=root))
        dev = open_device(a.device_id, **_mesh(a))
        return CohereTranscribeV2(root, dev), tok

    try:
        transcribe(a.wav, a.language, load_model, lambda text: print(text, flush=True))
    finally:
        if dev is not None:
            import ttnn

            ttnn.close_device(dev)


def cmd_transcribe(a):
    from .export import checkpoint_model_type

    family = checkpoint_model_type(a.export)
    if family == "granite_speech":
        return _granite_transcribe(a)
    if family == "cohere_asr_v2":
        return _cohere_transcribe(a)
    if a.prompt is not None or (a.temperature, a.top_k, a.seed) != (None, None, None):
        raise NotImplementedError("--prompt and sampling options require Granite Speech")
    from .device import open_device
    from .export import Export
    from .generate import tokenizer
    from .models import load
    from .models.whisper_config import Generation, settings
    from .whisper_audio import transcribe

    parakeet = family == "parakeet_tdt"
    tinyasr = family == "tinyasr"
    if tinyasr and getattr(a, "chips", 1) != 1:
        raise NotImplementedError("TinyASR requires one chip")
    if (
        a.do_sample
        or a.num_beams != 1
        or a.task != "transcribe"
        or a.timestamps
        or a.previous
        or a.prompt_ids is not None
        or a.spec
    ):
        if tinyasr:
            raise NotImplementedError("TinyASR supports greedy transcription only")
        raise NotImplementedError(
            "Parakeet TDT supports greedy transcription with independent windows"
            if parakeet
            else "Whisper supports greedy transcription with independent windows and no timestamps"
        )
    if parakeet and a.language is not None:
        raise NotImplementedError("Parakeet TDT detects the language; --language is unsupported")
    if parakeet or tinyasr:
        if a.trace is True:
            raise NotImplementedError(f"{family}: trace")
        a.trace = _resolve_trace(a, reason=f"{family}: trace")
    ex = Export(a.export)
    dev = None
    model = None
    try:
        trace = _resolve_trace(a, ex) if not (parakeet or tinyasr) else False
        a.trace = trace
        if trace and getattr(a, "chips", 1) > 1:
            raise NotImplementedError(f"{ex.model_type}: trace requires 1 chip")
        trace_mb = getattr(a, "trace_mb", 64) if trace else 0

        def load_model():
            nonlocal dev, model
            dev_kw = _mesh(a)
            if trace:
                dev_kw = {**dev_kw, "trace_region_size": trace_mb << 20}
            dev = open_device(a.device_id, **dev_kw)
            try:
                model = load(ex, dev, trace=True) if trace else load(ex, dev)
            except (MemoryError, RuntimeError, ValueError) as exc:
                _raise_with_trace_oom_hint(exc, trace_mb)
            return model, None if tinyasr else tokenizer(ex)

        def show(text):
            print(text, flush=True)

        if tinyasr:
            from .models.tinyasr import audio
            from .models.tinyasr import transcribe as tinyasr_transcribe

            samples = audio(a.wav)
            if a.language not in (None, ex.tinyasr_config.language):
                raise ValueError(f"expected --language {ex.tinyasr_config.language}")
            show(tinyasr_transcribe(load_model()[0], samples, a.language))
            return 0
        if ex.model_type == "parakeet_tdt":
            from .models.parakeet_tdt import transcribe as parakeet_transcribe

            parakeet_transcribe(a.wav, load_model, show)
            return 0
        if ex.model_type != "whisper":
            raise NotImplementedError(
                "transcribe requires a Whisper, TinyASR or Parakeet TDT export"
            )
        generation = Generation(settings(ex.root, "generation_config.json"), ex.speech_config.vocab)
        transcribe(generation, a.wav, a.language, load_model, show)
    finally:
        try:
            if model is not None and hasattr(model, "release_trace"):
                model.release_trace()
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()
    return 0


def _report_kernels(model):
    from . import kernels, tp4_dense

    print(kernels.summary(), flush=True)
    if status := tp4_dense.load_status(model):
        print(status, flush=True)


def _open_model(a, ex=None):
    from .device import info, open_device
    from .models import load, trace_region_mb

    ex = ex or _generation_export(a)
    if getattr(a, "trace", False) is None:
        a.trace = _resolve_trace(a, ex)
    trace = bool(getattr(a, "trace", False))
    dev = None
    try:
        _text_only(ex)
        chips = getattr(a, "chips", 1)
        text = not getattr(a, "image", None)
        override = getattr(a, "trace_mb", None)
        trace_mb = trace_region_mb(ex, override, chips=chips, text=text) if trace else 0
        dev = open_device(a.device_id, trace_region_size=trace_mb << 20, **_mesh(a))
        print(f"device: {info(dev)}", flush=True)
        t0 = time.monotonic()
        options = _lofi_options(a)
        if chips == 4 and not text:
            from .models import FAMILIES

            if FAMILIES.get(ex.model_type) == "qwen35":
                options["tp4_text"] = False
        try:
            model = load(ex, dev, max_seq=a.max_seq, trace=trace, **options)
        except (MemoryError, RuntimeError, ValueError) as exc:
            _raise_with_trace_oom_hint(exc, trace_mb)
        print(f"{ex.root.name} loaded in {time.monotonic() - t0:.0f} s", flush=True)
        _report_kernels(model)
        return ex, dev, model
    except BaseException:
        try:
            if dev is not None:
                import ttnn

                ttnn.close_device(dev)
        finally:
            ex.close()
        raise


def _summary(out, t_pf, t_dec, n_prompt, trace=False, compiled=False):
    dec = max(len(out) - 1, 0)
    rate = f", decode {dec / t_dec:.2f} tok/s" if dec and t_dec > 0 else ""
    how = "traced decode" if trace else "eager, no trace"
    if compiled:
        how += "; times include compiling, the next run is faster"
    return f"[{n_prompt} prompt tokens in {t_pf:.2f} s, {len(out)} new{rate}; {how}]"


def _text_prompt(ex, tok, a):
    """The token ids of run's text prompt, and (rendered text, messages) when templated."""
    from . import generate as g

    if a.raw:
        return (
            g.template_bos(ex, tok) + tok.encode(a.prompt, add_special_tokens=False).ids,
            None,
            None,
        )
    msgs = [{"role": "user", "content": a.prompt}]
    if getattr(ex, "model_type", None) == "qwen4_moe_text":
        enc = g.qwen4_encoder(tok)
        ids = enc.render_tokens(msgs, add_generation_prompt=True, enable_thinking=a.think)
        rendered = (
            enc.render_string(msgs, add_generation_prompt=True, enable_thinking=a.think)
            if a.max_new is None
            else None
        )
        return ids, rendered, msgs
    rendered = g.chat_prompt(ex, msgs, thinking=a.think)
    return tok.encode(rendered, add_special_tokens=False).ids, rendered, msgs


def _check_effort(ex, a):
    """Refuse an effort the model or the prompt cannot use before the weights load."""
    effort = getattr(a, "effort", None)
    if not effort:
        return
    if ex.model_type != "raon1_mini":
        raise NotImplementedError(f"{ex.model_type}: --effort")
    if not a.think:
        raise ValueError("--effort applies with --think")
    from .models.raon1 import Config

    Config(ex.text_config).effort_scale(effort)


def _text_sampling(ex, a):
    from .generate import sampling_options

    _check_effort(ex, a)
    if FAMILIES.get(getattr(ex, "model_type", None)) == "pebble" and getattr(a, "think", False):
        raise NotImplementedError("Pebble --think")

    sampling = sampling_options(
        ex,
        getattr(a, "temperature", None),
        getattr(a, "top_k", None),
        getattr(a, "seed", None),
        getattr(a, "top_p", None),
        getattr(a, "do_sample", False),
    )
    return {"sampling": sampling} if sampling is not None else {}


def _close_generation(ex, dev, model):
    import ttnn

    from . import tp4_dense

    if tp4_dense.admitted(model):
        if model._tp4_state != "failed":
            tp4_dense.close(model)
        return
    try:
        if hasattr(model, "release_trace"):
            model.release_trace()
    finally:
        try:
            ttnn.close_device(dev)
        finally:
            ex.close()


def cmd_run(a):
    from . import generate as g

    image = audio = None
    has_image = bool(getattr(a, "image", None))
    has_audio = bool(getattr(a, "audio", None))
    if has_image or has_audio:
        from .export import Export
        from .gemma4_input import GEMMA4_TYPES, gemma4_multimodal_prompt
        from .qwen3_vl_input import image_prompt

        ex = Export(a.export)
        try:
            a.trace = _resolve_trace(a, ex)
            check_modes(ex, trace=a.trace)
            options = _text_sampling(ex, a)
            if ex.model_type in GEMMA4_TYPES:
                ids, image, audio = gemma4_multimodal_prompt(
                    ex,
                    a.prompt,
                    images=a.image or (),
                    audios=a.audio or (),
                    raw=a.raw,
                    thinking=a.think,
                )
            elif has_audio:
                raise NotImplementedError(f"{ex.model_type} does not support audio input")
            else:
                ids, image = image_prompt(ex, a.prompt, a.image, raw=a.raw, thinking=a.think)
            rendered = None
            msgs = [{"role": "user", "content": a.prompt}] if not a.raw else None
            if a.max_new is None and not a.raw:
                tok = g.tokenizer(ex)
                rendered = tok.decode(ids[-32:], skip_special_tokens=False)
            limit, capped_by_context = _resolve_max_new(
                a, ex, ids, rendered=rendered, messages=msgs, multimodal=True
            )
            seq_limit = a.max_seq
        except BaseException:
            ex.close()
            raise
    else:
        ex = _generation_export(a)
        try:  # a prompt that cannot run is refused before the device opens and the weights load
            options = _text_sampling(ex, a)
            tok = g.tokenizer(ex)
            ids, rendered, msgs = _text_prompt(ex, tok, a)
            check_text_prompt(ex, ids)
            if FAMILIES.get(getattr(ex, "model_type", None)) == "pebble":
                ex.pebble.check_context(len(ids) + max((a.max_new or 0) - 1, 0))
            seq_limit = a.max_seq if a.max_new is not None else _context_limit(ex, a.max_seq)
            limit, capped_by_context = _resolve_max_new(
                a, ex, ids, rendered=rendered, messages=msgs, max_seq=seq_limit
            )
        except BaseException:
            ex.close()
            raise
    ex, dev, model = _open_model(a, ex)
    if getattr(a, "effort", None):
        model.set_reasoning_effort(a.effort)

    try:
        if image is not None or audio is not None:
            tok = g.tokenizer(ex)
        stop = g.stop_ids(ex, tok)
        stream = _stream(ex, tok, stop)
        if image is not None:
            options["image"] = image
        if audio is not None:
            options["audio"] = audio
        notice = FirstRunNotice()
        notice.start()
        try:
            out, t_pf, t_dec = g.generate(
                model, ids, limit, stop, notice.wrap_tokens(stream), **options
            )
        finally:
            notice.stop()
        stream.finish()
        summary = _summary(out, t_pf, t_dec, len(ids), a.trace, notice.compiled())
        cut = limit > 0 and len(out) == limit and out[-1] not in stop
        if cut:
            print("\n" + _limit_notice(limit, seq_limit, capped_by_context), flush=True)
            print(summary, flush=True)
        else:
            print("\n" + summary, flush=True)
    finally:
        _close_generation(ex, dev, model)
    return 0


def cmd_chat(a):
    from . import generate as g

    ex = _generation_export(a)
    try:
        options = _text_sampling(ex, a)
        template = g.chat_template(ex)  # refuse a base model before loading its weights
        single_turn = template == g.pebble_chat_template(ex)
        if single_turn and a.system:
            raise NotImplementedError("Pebble chat --system")
    except BaseException:
        ex.close()
        raise
    ex, dev, model = _open_model(a, ex)
    if getattr(a, "effort", None):
        model.set_reasoning_effort(a.effort)
    msgs = [{"role": "system", "content": a.system}] if a.system else []
    notice = FirstRunNotice()

    try:
        tok = g.tokenizer(ex)
        stop = g.stop_ids(ex, tok)
        while True:
            try:
                line = input("> ")
            except EOFError:
                break
            if not line.strip():
                continue
            msgs.append({"role": "user", "content": line})
            if a.max_new is None:
                if getattr(ex, "model_type", None) == "qwen4_moe_text":
                    enc = g.qwen4_encoder(tok)
                    ids = enc.render_tokens(
                        msgs, add_generation_prompt=True, enable_thinking=a.think
                    )
                    rendered = enc.render_string(
                        msgs, add_generation_prompt=True, enable_thinking=a.think
                    )
                else:
                    rendered = g.chat_prompt(ex, msgs, thinking=a.think)
                    ids = tok.encode(rendered, add_special_tokens=False).ids
                seq_limit = _context_limit(
                    ex, getattr(model, "max_seq", getattr(a, "max_seq", 2048))
                )
                limit, capped_by_context = _resolve_max_new(
                    a, ex, ids, rendered=rendered, messages=msgs, max_seq=seq_limit
                )
            else:
                ids = g.encode_chat_prompt(ex, tok, msgs, thinking=a.think)
                seq_limit = _context_limit(
                    ex, getattr(model, "max_seq", getattr(a, "max_seq", 2048))
                )
                limit, capped_by_context = a.max_new, False
            check_text_prompt(ex, ids)
            s = _stream(ex, tok, stop)
            notice.start()
            try:
                out, t_pf, t_dec = g.generate(
                    model, ids, limit, stop, notice.wrap_tokens(s), **options
                )
            finally:
                notice.stop()
            s.finish()
            summary = _summary(out, t_pf, t_dec, len(ids), a.trace, notice.compiled())
            cut = limit > 0 and len(out) == limit and out[-1] not in stop
            if cut:
                print("\n" + _limit_notice(limit, seq_limit, capped_by_context), flush=True)
                print(summary, flush=True)
            else:
                print("\n" + summary, flush=True)
            if single_turn:
                msgs.clear()
            elif getattr(ex, "model_type", None) == "gigachat4":
                msgs.append(g.gigachat4_reply(tok, out, stop, a.think))
            else:
                content = model.chat_answer(tok, out) if hasattr(model, "chat_answer") else s.shown
                msgs.append({"role": "assistant", "content": content})
    finally:
        _close_generation(ex, dev, model)
    return 0


def _bench_texts(path, tokens):
    """The prompts of bench: the text of `path`, or three passages of English prose (each begins
    another prompt and the others follow it), repeated only past their end. No text has fewer
    than one token in eight characters."""
    from pathlib import Path

    files = [Path(path)] if path else sorted((Path(__file__).parent / "bench_texts").glob("*.txt"))
    texts = [f.read_text(encoding="utf-8").strip() for f in files]
    if not all(texts):
        raise SystemExit("--text: the file is empty")
    times = tokens * 8 // sum(map(len, texts)) + 1
    return ["\n\n".join((texts[i:] + texts[:i]) * times) for i in range(len(texts))]


def cmd_bench(a):
    """pp and tg in llama-bench's form, one user, timed on this device (each pp from position 0;
    tg as tg_n decode steps after a pp of the depth)."""
    import statistics

    from . import generate as g

    pps, depths = sorted(ints(a.pp)), sorted(ints(a.depth))
    for option, values, minimum in (
        ("pp", pps, 1),
        ("depth", depths, 0),
        ("tg", [a.tg], 1),
        ("repeat", [a.repeat], 1),
    ):
        if not values:
            raise SystemExit(f"--{option} requires at least one value")
        for value in values:
            if value < minimum:
                raise SystemExit(f"--{option} {value}: must be at least {minimum}")
    ex = _generation_export(a)

    tok = g.tokenizer(ex)
    if FAMILIES.get(getattr(ex, "model_type", None)) == "pebble":
        try:
            ex.pebble.check_context(max(pps[-1], max(depths[-1], 1) + a.tg))
        except BaseException:
            ex.close()
            raise
    # Run r reads text r % 3. One repeated sentence would send its tokens to few experts of a
    # mixture-of-experts model, and its prompt speed says little about ordinary text.
    longest = max(pps + depths)
    prompts = [
        tok.encode(text, add_special_tokens=False).ids
        for text in _bench_texts(a.text, longest)[: a.repeat]
    ]
    ids = min(prompts, key=len)
    for n in pps:  # every length is checked before the device opens, so no partial table prints
        if n > len(ids):
            raise SystemExit(f"--pp {n}: only {len(ids)} prompt tokens are available")
        if n > a.max_seq:
            raise SystemExit(f"--pp {n} exceeds --max-seq {a.max_seq}")
    for d in depths:
        if d > len(ids):
            raise SystemExit(f"--depth {d}: only {len(ids)} prompt tokens are available")
        if max(d, 1) + a.tg > a.max_seq:
            raise SystemExit(
                f"--depth {d} with --tg {a.tg} needs {max(d, 1) + a.tg} positions, "
                f"more than --max-seq {a.max_seq}"
            )
    try:
        for prompt in prompts:
            check_text_prompt(ex, prompt[:longest])
    except ValueError:
        ex.close()
        raise
    ex, dev, model = _open_model(a, ex)
    try:
        # compile every program once, untimed: each prefill length, then a decode step (with
        # trace its capture too), whose state the measured runs reset by prefilling again
        notice = FirstRunNotice()
        for n in pps:
            for ids in prompts:
                with notice.watch():
                    model.prefill(ids[:n])
        with notice.watch():
            t = model.prefill(prompts[0][: max(depths[0], 1)])
        with notice.watch():
            model.decode(t, max(depths[0], 1))

        def row(test, depth, rates):
            low, high = min(rates), max(rates)
            speed = f"{statistics.median(rates):.2f} | {low:.2f} to {high:.2f}"
            return f"| {test} | {depth} | {speed} | {len(rates)} |"

        print("| test | depth | tok/s | range | runs |\n|---|---:|---:|---:|---:|")
        for n in pps:
            rates = []
            for r in range(a.repeat):
                ids = prompts[r % len(prompts)][:n]
                t0 = time.perf_counter()
                model.prefill(ids)
                rates.append(len(ids) / (time.perf_counter() - t0))  # tokens prefilled
            print(row(f"pp{n}", 0, rates), flush=True)
        for d in depths:
            rates = []
            for r in range(a.repeat):
                t = model.prefill(prompts[r % len(prompts)][: max(d, 1)])
                t0 = time.perf_counter()
                if a.trace and getattr(type(model), "_trace_history_rows", 1) > 1:
                    g.decode_fixed(model, t, max(d, 1), a.tg)
                else:
                    for k in range(a.tg):
                        t = model.decode(t, max(d, 1) + k)
                rates.append(a.tg / (time.perf_counter() - t0))
            print(row(f"tg{a.tg}", d, rates), flush=True)
        print(("traced decode" if a.trace else "eager (no trace)") + "; one user")
        source = a.text or "English prose, three passages in turn"
        print(f"prompt: {source}; tok/s is the median of the runs")
    finally:
        _close_generation(ex, dev, model)
    return 0


def _mesh(a):
    """open_device's keyword for --chips N (N visible chips as one tensor-parallel mesh); none for
    one chip."""
    n = getattr(a, "chips", 1) or 1
    return {"chips": n} if n > 1 else {}


def _serve_trace_reason(a):
    """Reason string if `serve` cannot trace by default for this export and options, else None."""
    if why := _slow_dispatch():
        return why
    if image_api.is_image_export(a.export):
        return "image generation does not support trace"
    if is_chronos3(a.export):
        return "Chronos-3 does not support trace"
    if a.chips == 1 and bool(a.kernels):
        return "trace and kernels cannot be used together on one chip"
    mt = checkpoint_model_type(a.export)
    if mt in _SERVE_SPEECH_TYPES:
        return f"{mt} does not support trace in serve"
    if _is_embedding_dir(a.export):
        return "embedding does not support trace"
    if mt is not None:
        return trace_unsupported_reason(SimpleNamespace(model_type=mt), chips=a.chips)
    return None


def cmd_serve(a):
    from .serve_worker import main

    trace = _resolve_trace(a, reason=_serve_trace_reason(a)) if a.trace is None else bool(a.trace)
    a.trace = trace
    load = {
        "type": "load",
        "dir": a.export,
        "chips": a.chips,
        "device_id": a.device_id,
        "max_seq": a.max_seq,
        "trace": trace,
        "kernels": bool(a.kernels),
    }
    if hasattr(a, "trace_mb"):
        load["trace_mb"] = a.trace_mb
    elif a.chips == 1:
        load["trace_mb"] = 64 if trace else 0
    return main(load, kernels_path=a.kernels)


def _kernel_args(
    p,
    help_text="a tensix-kernels checkout to run matrices with its dense reader",
    *,
    chip_counts=(1, 2, 4),
):
    p.add_argument(
        "--chips",
        type=int,
        default=1,
        choices=chip_counts,
        help="split output columns over a 1 x N mesh. Set TT_VISIBLE_DEVICES to the N chips "
        "and TT_MESH_GRAPH_DESC_PATH to the matching line descriptor",
    )
    p.add_argument(
        "--kernels",
        metavar="PATH",
        default=os.environ.get("TENSIX_KERNELS"),
        help=f"{help_text} (default %(default)s, from $TENSIX_KERNELS when set)",
    )


def _lofi_args(p):
    p.add_argument(
        "--bfp4-lofi",
        action="store_true",
        help="use LoFi math fidelity on bfloat4_b weights (Gemma 4 / MedGemma-2)",
    )
    p.add_argument(
        "--head-lofi",
        action="store_true",
        help="use LoFi math fidelity on bfloat4_b vocabulary scan tables",
    )
    p.add_argument(
        "--topk-swar",
        action="store_true",
        help="enable SWAR whole-row rejection in dense_reader top-k when supported",
    )
    p.add_argument(
        "--passes",
        type=int,
        default=None,
        help="recurrent core pass count (1..5) for varloop inkling2_loop exports",
    )


def _lofi_options(a):
    opts = {}
    for flag in ("bfp4_lofi", "head_lofi", "topk_swar"):
        if getattr(a, flag, False):
            opts[flag] = True
    passes = getattr(a, "passes", None)
    if passes is not None:
        opts["passes"] = passes
    return opts


def _trace_args(p, *, automatic=False):
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--trace",
        dest="trace",
        action="store_true",
        default=None,
        help="require traced decode (fail if the export or setup cannot trace)",
    )
    group.add_argument(
        "--no-trace",
        dest="trace",
        action="store_false",
        help="run eager without a device trace",
    )
    help_text = "the device's trace region, MiB"
    if automatic:
        help_text += (
            " (default 64, 96 for dense four-chip decode, 256 for Kolibri-1.1 or Bienenelfe-1.1,"
            " minimum 256 for GPT-OSS and Inkling-2)"
        )
    p.add_argument(
        "--trace-mb", type=int, default=argparse.SUPPRESS if automatic else 64, help=help_text
    )


def _image_arg(p, *, allow_audio=False):
    p.add_argument(
        "--image", action="append", metavar="FILE", help="one still image for multimodal models"
    )
    if not allow_audio:
        p.add_argument(
            "--audio",
            action="append",
            metavar="FILE",
            help="one audio WAV clip for multimodal models (Gemma 4)",
        )

    def unsupported_media(_):
        raise NotImplementedError("video inputs are unsupported")

    p.add_argument("--video", type=unsupported_media, help=argparse.SUPPRESS)


class _DefaultsParser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", argparse.ArgumentDefaultsHelpFormatter)
        super().__init__(*args, **kwargs)


def cmd_forecast(a):
    from .forecast import command

    if a.trace is None:
        a.trace = _resolve_trace(a, reason="Chronos-3 does not support trace")
    return command(a)


def cmd_embed(a):
    from .embedding import command

    return command(a)


def cmd_minimax_h3_image(a):
    from .models.minimax_h3_image import run_cli

    return run_cli(a)


def cmd_remove_background(a):
    from .models.ben3 import run_cli

    return run_cli(a)


def cmd_image(a):
    interrupted = False

    def cancel(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    def cancelled():
        return interrupted

    previous = signal.signal(signal.SIGINT, cancel)
    try:
        if not a.out:
            raise ValueError("--out requires a nonempty path")
        if a.device_id < 0:
            raise ValueError("--device-id must be nonnegative")
        width, height = a.size
        seed = image_api.resolve_seed(a.seed)
        print(f"Seed: {seed}", file=sys.stderr, flush=True)
        family = image_api.export_family(a.export) or image_api.FAMILY
        steps = image_api.FAMILY_STEPS[family] if a.steps is None else a.steps
        guidance = (
            a.guidance
            if a.guidance is not None
            else "1"
            if family == image_api.MING_FAMILY
            else "0"
        )
        request = image_api.ImageRequest(a.prompt, width, height, steps, guidance, seed)
        request.validate(family)
        if interrupted:
            return 130
        pipeline = image_api.load_pipeline(a.export, device_id=a.device_id)
        try:
            png = image_api.generate_png(pipeline, request, cancelled=cancelled)
        finally:
            pipeline.close()
        image_api.write_png_atomic(a.out, png, cancelled=cancelled)
    except (KeyboardInterrupt, image_api.ImageCanceled):
        return 130
    except (OSError, ValueError, RuntimeError, image_api.ImageReplyTooLarge) as exc:
        if interrupted:
            return 130
        print(str(exc), file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGINT, previous)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tensix-runner", description=__doc__.split("\n")[0])
    ap.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="show TT-Metal and TT-NN info and warning logs",
    )
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=_DefaultsParser)
    p = sub.add_parser(
        "download",
        help="fetch an export from Hugging Face",
        description="Root exports land in DIR and folder exports land in DIR/FOLDER.",
    )
    p.add_argument("name", help="the export's name, e.g. Qwen3-4B-Tenstorrent-Tensix")
    p.add_argument("--repo", help=f"the full repo id (default {HF_NAMESPACE}/NAME)")
    p.add_argument("--dir", help="base download directory (default exports/<repo name>)")
    p.add_argument("--variant", metavar="FOLDER", help="the export folder to download")
    p.set_defaults(fn=cmd_download)
    p = sub.add_parser("info", help="what ttnn reports about the device")
    p.add_argument("--device-id", type=int, default=0, help="device index")
    p.set_defaults(fn=cmd_info)
    p = sub.add_parser(
        "speak",
        help="synthesize one mono 24 kHz PCM16 WAV",
        description="Use a Qwen3-TTS bfp4 or bfp8 precision folder as EXPORT.",
    )
    p.add_argument("export")
    p.add_argument("text")
    p.add_argument("--out", required=True, metavar="FILE.wav")
    p.add_argument("--speaker", help="CustomVoice speaker (default Ryan)")
    p.add_argument("--language", default="Auto", help="Auto or a language in the checkpoint config")
    p.add_argument("--instruct", help="VoiceDesign description or 1.7B-CustomVoice style")
    p.add_argument("--ref-audio", help="Base reference, mono 24 kHz PCM16 or float32 WAV")
    p.add_argument("--ref-text", help="Base in-context reference transcript")
    p.add_argument(
        "--x-vector-only", action="store_true", help="use only the reference speaker vector"
    )
    alignment = p.add_mutually_exclusive_group()
    alignment.add_argument("--full-text", dest="full", action="store_true")
    alignment.add_argument("--staggered", dest="full", action="store_false")
    p.set_defaults(full=None)
    p.add_argument("--greedy", action="store_true", help="use argmax in both speech stacks")
    p.add_argument("--seed", type=int, help="seed the device sampler across frames and groups")
    p.add_argument(
        "--max-new-tokens",
        type=int,
        help="talker selection cap (public default 8192, at most cap minus one completed frames)",
    )
    for name in (
        "temperature",
        "top-p",
        "subtalker-temperature",
        "subtalker-top-p",
        "repetition-penalty",
    ):
        p.add_argument("--" + name, type=float)
    for name in ("top-k", "subtalker-top-k"):
        p.add_argument("--" + name, type=int)
    _trace_args(p)
    p.add_argument("--device-id", type=int, default=0)
    _kernel_args(p)
    p.set_defaults(fn=cmd_speak)
    p = sub.add_parser("act", help="run a GR00T N1, N1.5, N1.6 or N1.7 observation on one chip")
    p.add_argument("export", help="the bfp8 or bfp4 folder")
    p.add_argument(
        "observation",
        help="safetensors with state, init_noise, pixel_values and input_ids (or backbone_features), "
        "and optional image_token_mask. For N1 through N1.6, supply one 16x16 grid of normalized "
        "RGB patches [1, 256, 588], flattened HWC for N1.6 or CHW for N1 and N1.5.",
    )
    p.add_argument("output", help="output safetensors for the predicted action chunk")
    p.add_argument("--eid", type=int, default=0, help="embodiment id (0..31)")
    p.add_argument(
        "--profile",
        choices=("safe", "lofi", "turbo"),
        default="safe",
        help="precision and fidelity profile",
    )
    _trace_args(p)
    p.add_argument("--device-id", type=int, default=0, help="device index")
    p.set_defaults(fn=cmd_act)
    p = sub.add_parser("policy", help="run an RLDX-1.1 GR-1 observation on one chip")
    p.add_argument("export", help="the bfp8 or bfp4 folder")
    p.add_argument("observation", help="RGB frames, joint state and instruction in safetensors")
    p.add_argument("output", help="the 40 x 29 action chunk in safetensors")
    p.add_argument("--processor", help="local backbone processor and config directory")
    p.add_argument("--device-id", type=int, default=0, help="device index")
    p.set_defaults(fn=cmd_policy)
    p = sub.add_parser("check", help="every matrix packs without moving a value")
    p.add_argument("export", help="the export's directory")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--host", action="store_true", help="torch alone, no ttnn")
    g.add_argument("--device", action="store_true", help="also write each matrix to DRAM and back")
    p.add_argument("--device-id", type=int, default=0, help="device index")
    p.add_argument("--layers", help="comma-separated layer numbers; all when omitted")
    p.add_argument(
        "--kernels",
        metavar="PATH",
        help="a tensix-kernels checkout for packed device checks (from $TENSIX_KERNELS with --device)",
    )
    p.set_defaults(fn=cmd_check)
    p = sub.add_parser("pcc", help="layers and greedy tokens against transformers (the ref extra)")
    _image_arg(p, allow_audio=True)
    p.add_argument("export", help="the export's directory")
    p.add_argument("--audio", help="Whisper reference WAV, one window")
    p.add_argument("--language", help="Whisper language code")
    p.add_argument(
        "--stack",
        choices=("frontend", "encoder", "decoder", "projector"),
        help="Whisper tower for layer checks; Parakeet TDT: frontend or decoder layer kinds; "
        "Granite Speech: encoder, decoder or projector",
    )
    p.add_argument("--layers", help="comma-separated layers to compare one by one")
    p.add_argument("--input", help="Chronos-3 history CSV")
    p.add_argument("--horizon", type=int, help="Chronos-3 future steps")
    p.add_argument("--base", help="Chronos-3 public base checkpoint for a CPU rounding comparison")
    p.add_argument(
        "--component",
        choices=("talker", "code-predictor", "codec-decoder"),
        help="Qwen3-TTS component (default talker)",
    )
    p.add_argument(
        "--prefill",
        type=int,
        help="prompt rows (text default 32, Whisper audio 4, image the whole expanded prompt)",
    )
    p.add_argument("--decode", type=int, default=2, help="decode steps after the prompt")
    p.add_argument("--prompt-ids", help="comma-separated token IDs or @path to a JSON array")
    p.add_argument(
        "--attention-keys",
        action="store_true",
        help="GigaChat4: compare MLA key selection and outputs",
    )
    p.add_argument(
        "--max-seq", type=int, help="allocated context length for this check (aligned to 32)"
    )
    p.add_argument(
        "--greedy",
        type=int,
        default=0,
        help="whole model: this many greedy steps, each on transformers' tokens",
    )
    p.add_argument(
        "--free-running", action="store_true", help="greedy steps on each model's own IDs"
    )
    p.add_argument(
        "--reference",
        metavar="FILE",
        help="--greedy: read transformers' reference from FILE when it matches the export, "
        "prompt and steps, else write it there",
    )
    p.add_argument(
        "--reference-only",
        action="store_true",
        help="with --greedy and --reference: write the reference without opening a device",
    )
    p.add_argument(
        "--mtp",
        action="store_true",
        help="Qwen3.5's MTP module on transformers' last-layer rows of the prompt (--prefill rows, 2 to 32; up to 8 with --kernels)",
    )
    p.add_argument(
        "--drift",
        action="store_true",
        help="whole model: each layer's output in one prefill against transformers' (errors add up)",
    )
    p.add_argument(
        "--spec",
        type=int,
        default=0,
        help="MTP drafting: this many tokens drafted and verified against plain greedy (with --layers: those only)",
    )
    p.add_argument("--k", type=int, default=2, help="--spec: drafts a round")
    p.add_argument(
        "--verify",
        type=int,
        default=0,
        help="verify 2 to 32 teacher-forced rows against decode steps (up to 8 with --kernels; --layers selects layers)",
    )
    p.add_argument(
        "--window",
        type=int,
        default=0,
        help="a sliding window for this check, set on both sides (reaches the window's edge in a short prompt)",
    )
    p.add_argument("--ref-audio", help="Base speech reference for PCC")
    p.add_argument("--ref-text", help="Base reference transcript for PCC")
    p.add_argument(
        "--out", metavar="FILE.wav", help="write the device WAV from a speech --greedy check"
    )
    p.add_argument(
        "--x-vector-only", action="store_true", help="Base speaker-only PCC conditioning"
    )
    p.add_argument("--bar", type=float, default=0.99, help="the PCC every output must reach")
    p.add_argument("--text", action="append", help="granite_vision: an input text (repeatable)")
    p.add_argument(
        "--query", action="store_true", help="granite_vision: expand short texts as queries"
    )
    p.add_argument(
        "--routes",
        action="store_true",
        help="with --layers on MiniCPM5 MoE, HY-V3, flint, Ling-3.0, Raon-1-mini, Unlimited-SVG "
        "or dots.scribe, compare each sparse layer's expert choices against the reference "
        "on the same inputs",
    )
    p.add_argument("--device-id", type=int, default=0, help="device index")
    _kernel_args(p)
    _lofi_args(p)
    p.set_defaults(fn=cmd_pcc)
    p = sub.add_parser("forecast", help="forecast independent Chronos-3 series from CSV")
    p.add_argument("export", help="the export's directory")
    p.add_argument("--input", required=True, help="CSV with value or series_id,value columns")
    p.add_argument("--horizon", required=True, type=int, help="number of future steps, 1–1,024")
    p.add_argument("--device-id", type=int, default=0, help="device index")
    _kernel_args(p)
    _trace_args(p)
    for option in ("grouped", "covariates", "text", "aggregation"):
        p.add_argument(f"--{option}", nargs="?", const=True, help=argparse.SUPPRESS)
    p.set_defaults(fn=cmd_forecast)
    p = sub.add_parser(
        "embed",
        help="embed texts (and granite_vision images) with an embedding export",
        allow_abbrev=False,
    )
    p.add_argument("export", help="the export's directory")
    p.add_argument("text", nargs="*", help="1 to 64 input texts")
    p.add_argument(
        "--image", action="append", metavar="FILE", help="granite_vision: an image document"
    )
    p.add_argument(
        "--query", action="store_true", help="granite_vision: embed the texts as queries"
    )
    p.add_argument(
        "--multi-vector",
        action="store_true",
        help="granite_vision: each input's normalized token vectors (late interaction)",
    )
    p.add_argument("--device-id", type=int, default=0, help="device index")
    p.add_argument("--max-seq", type=int, default=4096, help="maximum input tokens per text")
    p.add_argument("--dimensions", type=int, help="output dimensions (default: native width)")
    p.add_argument(
        "--truncate", action="store_true", help="truncate overlong inputs from the right"
    )
    p.set_defaults(fn=cmd_embed)
    p = sub.add_parser(
        "image", help="generate one PNG with Z-Image-Turbo or Ming-Image", allow_abbrev=False
    )
    p.add_argument("export", metavar="EXPORT_DIR", help="the image bundle's directory")
    p.add_argument("prompt", help="text to render as an image")
    p.add_argument("--out", required=True, metavar="FILE.png", help="destination PNG path")
    p.add_argument(
        "--size",
        type=image_api.parse_size,
        default=image_api.DEFAULT_SIZE,
        metavar="WxH",
        help="image size",
    )
    p.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="K",
        help="inference steps, 2 to 100 (default 9 for Z-Image-Turbo, 12 for Ming-Image)",
    )
    p.add_argument(
        "--guidance",
        default=None,
        metavar="G",
        help="guidance: 0 for Z-Image-Turbo (the default), 0 to 1 for Ming-Image (default 1)",
    )
    p.add_argument("--seed", type=int, metavar="U32", help="unsigned 32-bit seed")
    p.add_argument("--device-id", type=int, default=0, metavar="N", help="device index")
    p.set_defaults(fn=cmd_image)
    p = sub.add_parser(
        "minimax-h3-image",
        help="run MiniMax-H3-Image pruned DiT and optional 24L ViT VAE",
        allow_abbrev=False,
    )
    p.add_argument("export", metavar="EXPORT_DIR", help="the bfp8 or bfp4-mixed DiT folder")
    p.add_argument(
        "--taps", metavar="FILE", help="precomputed layer-50 text taps (.safetensors/.pt/.npy)"
    )
    p.add_argument("--prompt", help="text prompt (requires --text-encoder)")
    p.add_argument(
        "--text-encoder", metavar="DIR", help="local Qwen3-VL-32B text_encoder directory"
    )
    p.add_argument(
        "--vae", metavar="DIR", help="local 24-layer ViT Image VAE directory or safetensors"
    )
    p.add_argument("--out", metavar="FILE.png", help="destination RGB8 PNG path (requires --vae)")
    p.add_argument(
        "--out-latent", metavar="FILE.safetensors", help="optional denoised latent output"
    )
    p.add_argument("--width", type=int, default=1024, help="image width (multiple of 32)")
    p.add_argument("--height", type=int, default=1024, help="image height (multiple of 32)")
    p.add_argument("--steps", type=int, default=None, help="PDD denoising steps (1..6, default 6)")
    p.add_argument("--seed", type=int, default=42, help="unsigned 32-bit noise seed")
    p.add_argument(
        "--text-len", type=int, default=128, help="text token count for --budget estimates"
    )
    p.add_argument(
        "--backend",
        choices=("device", "torch"),
        default="device",
        help="execution backend: Tensix device (ttnn) or host PyTorch reference",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="validate export and print DRAM budget only"
    )
    p.add_argument(
        "--budget", action="store_true", help="print Blackhole p300c DRAM budget and exit"
    )
    p.add_argument("--device-id", type=int, default=0, metavar="N", help="device index")
    p.set_defaults(fn=cmd_minimax_h3_image)
    p = sub.add_parser(
        "remove-background",
        help="cut the foreground out of one picture with BEN3",
        allow_abbrev=False,
    )
    p.add_argument("export", metavar="EXPORT_DIR", help="the export's directory")
    p.add_argument("picture", metavar="PICTURE", help="any image file Pillow reads")
    p.add_argument("--out", required=True, metavar="FILE.png", help="destination RGBA PNG")
    p.add_argument("--mask", metavar="FILE.png", help="also write the alpha plane alone")
    p.add_argument(
        "--hypothesis",
        type=int,
        choices=(0, 1, 2),
        help="use this mask instead of the one the model ranks first",
    )
    p.add_argument(
        "--runs", type=int, default=0, metavar="N", help="time N more passes over the picture"
    )
    p.add_argument(
        "--trace", action="store_true", help="record the commands once and replay them (for --runs)"
    )
    p.add_argument("--device-id", type=int, default=0, metavar="N", help="device index")
    p.set_defaults(fn=cmd_remove_background)
    p = sub.add_parser("transcribe", help="transcribe a WAV with a speech model")
    p.add_argument("export")
    p.add_argument("wav")
    p.add_argument("--language", help="language code (default: detect for each window)")
    p.add_argument("--device-id", type=int, default=0)
    p.add_argument("--task", default="transcribe")
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--do-sample", action="store_true")
    p.add_argument("--timestamps", "--return-timestamps", action="store_true")
    p.add_argument("--condition-on-prev-tokens", dest="previous", action="store_true")
    p.add_argument("--prompt-ids", help="previous-window prompts are unsupported")
    p.add_argument("--spec", action="store_true")
    p.add_argument("--prompt", help="Granite Speech task prompt (default: punctuated transcript)")
    p.add_argument("--max-new", type=int, default=200, help="Granite Speech tokens per window")
    p.add_argument("--max-seq", type=int, default=1024, help="Granite Speech KV cache length")
    p.add_argument("--temperature", type=float, help="Granite Speech sampling temperature")
    p.add_argument("--top-k", type=int, help="Granite Speech sampling candidates (default 50)")
    p.add_argument("--seed", type=int, help="Granite Speech sampling seed")
    _kernel_args(p)
    _trace_args(p)
    p.set_defaults(fn=cmd_transcribe)
    for name, fn, what in (
        ("run", cmd_run, "one prompt, printed as it is decoded"),
        ("chat", cmd_chat, "a conversation on the terminal (each turn prefills the whole history)"),
    ):
        p = sub.add_parser(name, help=what)
        p.add_argument("export", help="the export's directory")
        if name == "run":
            _image_arg(p)
            p.add_argument("prompt")
            p.add_argument(
                "--raw",
                action="store_true",
                help="do not render the prompt with the chat template; prepend its BOS token when used",
            )
        else:
            p.add_argument("--system", help="a system message")
        p.add_argument(
            "--think", action="store_true", help="the template's thinking mode, where it has one"
        )
        p.add_argument(
            "--effort",
            help="Raon-1-mini with --think: the reasoning effort (low, medium, high, xhigh, max; "
            "default: the export's)",
        )
        p.add_argument(
            "--max-new",
            type=int,
            default=None,
            help="maximum new tokens (default: 2048, or 8192 when the chat template opens a "
            "thinking block, capped at the context left after the prompt)",
        )
        p.add_argument(
            "--temperature", type=float, help="sampling temperature (default: greedy; 0 is greedy)"
        )
        p.add_argument(
            "--top-k",
            type=int,
            help="sampling candidates (0: full vocabulary; LFM3 1 to 64, GLM-4.6V 1 to 32)",
        )
        p.add_argument(
            "--top-p", type=float, help="nucleus probability (MiniCPM5, GigaChat4, GLM-4.6V)"
        )
        p.add_argument("--seed", type=int, help="sampling seed from 1 through 4294967295")
        p.add_argument(
            "--do-sample",
            action="store_true",
            help="sample with the export's generation_config.json values for omitted options",
        )
        p.add_argument(
            "--max-seq", type=int, default=2048, help="the KV cache's length, a multiple of 32"
        )
        _trace_args(p, automatic=True)
        p.add_argument("--device-id", type=int, default=0, help="device index")
        _kernel_args(p)
        _lofi_args(p)
        p.set_defaults(fn=fn)
    p = sub.add_parser("bench", help="pp and tg in llama-bench's form, timed on this device")
    p.add_argument("export", help="the export's directory")
    p.add_argument("--pp", default="512", help="prompt lengths, comma-separated")
    p.add_argument("--tg", type=int, default=128, help="decode steps per tg run")
    p.add_argument("--depth", default="0", help="tg depths, comma-separated")
    p.add_argument("--repeat", type=int, default=3, help="runs per measurement")
    p.add_argument("--text", help="a text file for the prompts (default: three prose passages)")
    p.add_argument(
        "--max-seq", type=int, default=4096, help="the KV cache's length, a multiple of 32"
    )
    _trace_args(p, automatic=True)
    p.add_argument("--device-id", type=int, default=0, help="device index")
    _kernel_args(p)
    _lofi_args(p)
    p.set_defaults(fn=cmd_bench)
    p = sub.add_parser("serve", help="load a model and serve framed requests on stdin and stdout")
    p.add_argument("export", help="the export's directory")
    p.add_argument(
        "--max-seq", type=int, default=2048, help="the KV cache's length, a multiple of 32"
    )
    _trace_args(p, automatic=True)
    p.add_argument("--device-id", type=int, default=0, help="device index")
    _kernel_args(p, chip_counts=(1, 4))
    p.set_defaults(fn=cmd_serve)
    for parser in sub.choices.values():
        parser.add_argument(
            "--verbose",
            action="store_true",
            default=argparse.SUPPRESS,
            help="show TT-Metal and TT-NN info and warning logs",
        )
    a = ap.parse_args(argv)
    configure_tt_logging(verbose=a.verbose)
    if a.cmd == "check" and a.device and a.kernels is None:
        a.kernels = os.environ.get("TENSIX_KERNELS")
    if (
        getattr(a, "kernels", None)
        and hasattr(a, "export")
        and checkpoint_model_type(a.export) == "tinyasr"
    ):
        # Speech uses the FP32 operations in tensix-kernels, bypassing the BFP dense reader.
        root = Path(a.kernels).expanduser().resolve()
        if not (root / "tensix_kernels" / "speech.py").is_file():
            raise FileNotFoundError(f"{root}: TinyASR requires tensix_kernels/speech.py")
        sys.path.insert(0, str(root))
        a.kernels = None
    if a.cmd in ("run", "chat", "bench", "check", "pcc") and (
        checkpoint_model_type(a.export) == "unlimited_svg"
    ):
        for flag in ("image", "audio", "window", "kernels"):
            if getattr(a, flag, None):
                raise NotImplementedError(f"unlimited_svg: --{flag}")
        if _mesh(a):
            raise NotImplementedError("unlimited_svg: --chips must be 1")
    if a.cmd in ("run", "chat", "bench") and is_chronos3(a.export):
        raise NotImplementedError("Chronos-3 supports forecast and forecast PCC commands")
    if a.cmd == "pcc" and a.prefill is None and not a.image:
        a.prefill = 4 if a.audio else 32
    if getattr(a, "kernels", None) and a.cmd != "serve":
        if a.cmd == "forecast" or is_chronos3(a.export):
            raise NotImplementedError("Chronos-3 does not support --kernels")
        if FAMILIES.get(checkpoint_model_type(a.export)) == "pebble":
            raise NotImplementedError("Pebble --kernels")
        if a.cmd == "check" and not a.device:
            ap.error("checking dense-reader weights requires --device")
        from . import kernels

        kernels.enable(a.kernels)
        print(f"kernels: the dense reader from {kernels.where()}", flush=True)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
