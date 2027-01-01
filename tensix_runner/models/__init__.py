# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""The model families, by the checkpoint's model_type."""

FAMILIES = {
    "z_image_turbo": "z_image_turbo",
    "bailingmm_moe_v2_lite": "ming_image",
    "chronos3": "chronos3",
    "whisper": "whisper",
    "parakeet_tdt": "parakeet_tdt",
    "tinyasr": "tinyasr",
    "qwen2": "qwen2",
    "spark2_5": "spark2_5",
    "nemotron_h": "nemotron_h",
    "nemotron_h_puzzle": "nemotron_h",
    "nemotron_h_omni": "nemotron_h",
    "pebble_10m": "pebble",
    "pebble_25m": "pebble",
    "qwen3": "qwen3",
    "qwen3_vl": "qwen3_vl",
    "qwen3_vl_text": "qwen3_vl",
    "qwen3_omni_moe": "qwen3_omni_moe",
    "qwen3_omni_moe_text": "qwen3_omni_moe",
    "qwen3_tts": "qwen3_tts",
    "llama": "llama",
    "nanbeige": "nanbeige",
    "lfm3": "lfm3",
    "lfm2": "lfm3",
    "mistral": "llama",
    "granite": "granite",
    "granite_docling_text": "granite",
    "granite4_vision_text": "granite",
    "paddleocr_vl": "paddleocr_vl",
    "unlimited_svg": "unlimited_svg",
    "granite_speech": "granite_speech",
    "ministral3": "llama",
    "gpt_oss": "gpt_oss",
    "hunyuan_v1_dense": "hunyuan",
    "qwen3_5_text": "qwen35",
    "qwen3_5": "qwen35",
    "qwen3_5_moe_text": "qwen35",
    "qwen3_5_moe": "qwen35",
    "qwen4_moe_text": "qwen4_moe",
    "qwen4_moe": "qwen4_moe",
    "maxwell_moe": "maxwell_moe",
    "gemma4_text": "gemma4",
    "gemma4": "gemma4",
    "gemma4_unified_text": "gemma4",
    "gemma4_unified": "gemma4",
    "glm4_moe_lite": "glm47",
    "minicpm5_moe": "minicpm5",
    "hy_v3": "hy_v3",
    "gigachat4": "gigachat4",
    "glm4v": "glm4v_text",
    "glm4v_text": "glm4v_text",
    "Gr00tN1d7": "gr00t_n17",
    "Gr00tN1d6": "gr00t_eagle",
    "gr00t_n1_6": "gr00t_eagle",
    "Gr00tN1d5": "gr00t_eagle",
    "gr00t_n1_5": "gr00t_eagle",
    "GR00T_N1": "gr00t_eagle",
    "Gr00tN1": "gr00t_eagle",
    "gr00t_n1": "gr00t_eagle",
    "cohere_asr_v2": "cohere_transcribe_v2",
    "cohere_transcribe_v2": "cohere_transcribe_v2",
    "kandinsky_sr2": "kandinsky_sr2",
    "kandinsky_imagesr_2": "kandinsky_sr2",
    "lemondecider": "lemondecider",
    "lemon_decider": "lemondecider",
    "flung": "flung",
    "minimax_h3_image_pruned_dit": "minimax_h3_image",
    "minimax_h3_image": "minimax_h3_image",
    "ben3": "ben3",
    "inkling2_loop": "inkling2_loop",
    "inkling2_loop_text": "inkling2_loop",
    "modernvbertr2_granite_naflex_qformer": "granite_vision",
    "muse_glimmer": "muse_glimmer",
    "muse_glimmer_text": "muse_glimmer",
    "mixtral": "mixtral",
    "kormo": "kormo",
    "aion_instruct": "aion",
    "flint": "flint",
    "bailing_hybrid": "ling3",
    "mobilellm_r2": "mobilellm_r2",
    "raon1_nano": "raon1",
    "raon1_mini": "raon1",
    "kanana2_o": "kanana2_o",
    "kanana2_o_text": "kanana2_o",
    "kolibri1_1": "kolibri",
    "bienenelfe1_1": "kolibri",
}


def check_modes(export, *, trace=False, speculative=False):
    """Check requested execution modes before opening a device or rendering a prompt."""
    if (trace or speculative) and FAMILIES.get(getattr(export, "model_type", None)) == "pebble":
        mode = "trace" if trace else "speculative decode and MTP"
        raise NotImplementedError(f"{export.model_type}: {mode}")
    if (trace or speculative) and getattr(export, "model_type", None) == "z_image_turbo":
        raise NotImplementedError("Z-Image-Turbo supports eager caption prefill")
    if speculative and getattr(export, "model_type", None) in (
        "gpt_oss",
        "minicpm5_moe",
        "kolibri1_1",
        "bienenelfe1_1",
        "flung",
        "lfm2",
        "lfm3",
        "muse_glimmer",
        "muse_glimmer_text",
        "mixtral",
        "spark2_5",
        "inkling2_loop",
        "inkling2_loop_text",
        "kormo",
        "paddleocr_vl",
        "aion_instruct",
        "flint",
        "bailing_hybrid",
        "mobilellm_r2",
        "raon1_nano",
        "raon1_mini",
        "nemotron_h_puzzle",
        "nemotron_h_omni",
        "kanana2_o",
        "kanana2_o_text",
        "qwen3_omni_moe",
        "qwen3_omni_moe_text",
    ):
        raise NotImplementedError(f"{export.model_type}: speculative decode and MTP")
    if (trace or speculative) and getattr(export, "model_type", None) == "chronos3":
        raise NotImplementedError("Chronos-3 supports raw singleton forecasting")
    if (trace or speculative) and getattr(export, "model_type", None) == "hy_v3":
        mode = "trace" if trace else "speculative decode and MTP"
        raise NotImplementedError(f"hy_v3: {mode}")
    if (trace or speculative) and getattr(export, "model_type", None) == "maxwell_moe":
        mode = "trace" if trace else "speculative decode and MTP"
        raise NotImplementedError(f"maxwell_moe: {mode}")
    if speculative and getattr(export, "is_qwen4_moe", False):
        raise NotImplementedError("qwen4_moe: speculative decode and MTP")
    if speculative and getattr(export, "model_type", None) in (
        "Gr00tN1d7",
        "Gr00tN1d6",
        "gr00t_n1_6",
        "Gr00tN1d5",
        "gr00t_n1_5",
        "GR00T_N1",
        "Gr00tN1",
        "gr00t_n1",
        "cohere_asr_v2",
        "cohere_transcribe_v2",
    ):
        raise NotImplementedError(f"{export.model_type} does not support speculative text decoding")
    if (trace or speculative) and getattr(export, "model_type", None) == "granite_speech":
        mode = "trace" if trace else "speculative decode and MTP"
        raise NotImplementedError(f"granite_speech: {mode}")
    if (trace or speculative) and getattr(export, "model_type", None) in (
        "gigachat4",
        "glm4v",
        "glm4v_text",
        "kandinsky_sr2",
        "kandinsky_imagesr_2",
        "minimax_h3_image_pruned_dit",
        "minimax_h3_image",
        "lemondecider",
        "lemon_decider",
        "parakeet_tdt",
        "tinyasr",
        "modernvbertr2_granite_naflex_qformer",
        "flint",
        "bailing_hybrid",
        "mobilellm_r2",
        "raon1_nano",
        "raon1_mini",
        "unlimited_svg",
        "qwen3_omni_moe",
        "qwen3_omni_moe_text",
    ):
        mode = "trace" if trace else "speculative decode and MTP"
        raise NotImplementedError(f"{export.model_type}: {mode}")


_SINGLE_CHIP_TRACE_TYPES = frozenset({"whisper", "qwen3_tts", "Gr00tN1d7"})
_GR00T_EAGLE_TYPES = frozenset(
    {"Gr00tN1d6", "gr00t_n1_6", "Gr00tN1d5", "gr00t_n1_5", "GR00T_N1", "Gr00tN1", "gr00t_n1"}
)


def trace_unsupported_reason(export, *, chips=1):
    """Return a short reason string if this export cannot trace on `chips`, else None."""
    try:
        check_modes(export, trace=True)
    except NotImplementedError as exc:
        return str(exc)
    if getattr(export, "embedding", None) is not None:
        return "embedding does not support trace"
    mt = getattr(export, "model_type", None)
    if mt == "bailingmm_moe_v2_lite":
        return "Ming-Image does not support trace"
    if hasattr(export, "gr00t_spec") or mt in _GR00T_EAGLE_TYPES:
        return "GR00T Eagle policies require eager execution"
    if chips > 1 and mt in _SINGLE_CHIP_TRACE_TYPES:
        return f"{mt}: trace requires 1 chip"
    return None


def min_trace_mb(export, *, chips=1, text=True):
    """Minimum device trace region (MiB) for families whose decode trace outgrows the 64 MiB default."""
    if getattr(export, "model_type", None) in (
        "inkling2_loop",
        "inkling2_loop_text",
        "gpt_oss",
        "nemotron_h_puzzle",
        "nemotron_h_omni",
    ):
        return 256
    if chips == 4 and text:
        from .. import kernels, tp4_dense

        if kernels.enabled() and tp4_dense.requested() and tp4_dense.matches_export(export):
            return tp4_dense.TRACE_MB
    return 0


def trace_region_mb(export, override, *, chips=1, text=True):
    """Size the default for the selected path and preserve explicit overrides above the floor."""
    if override is None:
        # Leave room for the four NVFP4 chains in addition to the MoE layers.
        if FAMILIES.get(getattr(export, "model_type", None)) == "kolibri":
            return 256
        return max(64, min_trace_mb(export, chips=chips, text=text))
    return max(override, min_trace_mb(export))


def check_batch_support(export):
    """Reject exports without independent KV slots and batched decode."""
    mt = export.model_type
    if mt not in ("qwen3", "llama", "mistral"):
        raise NotImplementedError(f"{mt} does not support max_users > 1")
    if mt in ("llama", "mistral"):
        from .qwen3 import Config

        if Config(export.text_config, llama=True).phi4:
            raise NotImplementedError("Phi-4 DRAM preflight does not support max_users > 1")


def load(export, device, **kw):
    """The model for an export's model_type."""
    mt = export.model_type
    if mt == "mistral3" or getattr(export, "config", {}).get("model_type") == "mistral3":
        raise NotImplementedError("the mistral3 wrapper requires a standalone ministral3 export")
    if mt not in FAMILIES:
        raise NotImplementedError(f"model_type {mt!r}: not supported yet ({sorted(FAMILIES)})")
    max_users = kw.get("max_users", 1)
    if type(max_users) is int and max_users > 1:
        check_batch_support(export)
    family = FAMILIES[mt]
    if family == "lfm3":
        from .lfm3 import Lfm3

        return Lfm3(export, device, **kw)
    if family == "ming_image":
        raise NotImplementedError("Ming-Image generates images: use `tensix-runner image`")
    if family == "z_image_turbo":
        from .z_image.caption import CaptionEncoder

        return CaptionEncoder(export.z_image, device, **kw)
    if family == "qwen3_vl":
        from .qwen3_vl import Qwen3VL

        return Qwen3VL(export, device, **kw)
    if family == "qwen3_omni_moe":
        from .qwen3_omni_moe import Qwen3OmniMoe

        return Qwen3OmniMoe(export, device, **kw)
    if family == "chronos3":
        from .chronos3 import Chronos3

        return Chronos3(export, device, **kw)
    if family == "whisper":
        from .whisper import Whisper

        if "max_seq" in kw:
            raise NotImplementedError("Whisper requires transcribe or pcc --audio")
        return Whisper(export, device, **kw)
    if family == "tinyasr":
        from .tinyasr_device import TinyASR

        if "max_seq" in kw or "trace" in kw:
            raise NotImplementedError("TinyASR requires transcribe or pcc --audio")
        return TinyASR(export, device, **kw)
    if family == "parakeet_tdt":
        from .parakeet_tdt import Parakeet

        if "max_seq" in kw or "trace" in kw:
            raise NotImplementedError("Parakeet TDT requires transcribe or pcc --audio")
        return Parakeet(export, device, **kw)
    if family == "qwen3_tts":
        raise NotImplementedError("Qwen3-TTS requires the speak entry point")
    if family == "qwen2":
        from .qwen2 import Qwen2

        return Qwen2(export, device, **kw)
    if family == "spark2_5":
        from .spark2_5 import Spark2_5

        return Spark2_5(export, device, **kw)
    if mt == "ministral3":
        from .ministral3 import Ministral3

        return Ministral3(export, device, **kw)
    if family == "nemotron_h":
        from .nemotron_h import NemotronH

        return NemotronH(export, device, **kw)
    if family == "pebble":
        from .pebble import Pebble

        return Pebble(export, device, **kw)
    if family in ("qwen3", "llama"):
        from .qwen3 import Qwen3

        return Qwen3(export, device, llama=family == "llama", **kw)
    if family == "nanbeige":
        from .nanbeige import Nanbeige

        return Nanbeige(export, device, **kw)
    if family == "granite":
        from .granite import Granite

        return Granite(export, device, **kw)
    if family == "granite_speech":
        from .granite_speech import GraniteSpeech

        return GraniteSpeech(export, device, **kw)
    if family == "hunyuan":
        from .hunyuan import Hunyuan

        return Hunyuan(export, device, **kw)
    if family == "qwen35":
        from .qwen35 import Qwen35

        return Qwen35(export, device, **kw)
    if family == "qwen4_moe":
        from .qwen4_moe import Qwen4Moe

        return Qwen4Moe(export, device, **kw)
    if family == "maxwell_moe":
        from .maxwell_moe import MaxwellMoe

        return MaxwellMoe(export, device, **kw)
    if family == "gemma4":
        from .gemma4 import Gemma4

        return Gemma4(export, device, **kw)
    if family == "glm47":
        from .glm47 import Glm47

        return Glm47(export, device, **kw)
    if family == "minicpm5":
        from .minicpm5 import MiniCPM5

        return MiniCPM5(export, device, **kw)
    if family == "hy_v3":
        from .hy_v3 import HyV3

        return HyV3(export, device, **kw)
    if family == "gigachat4":
        from .gigachat4 import GigaChat4
        from .gigachat4_stream import StreamedGigaChat4, streamed_layers

        unsupported = kw.keys() - {"max_seq", "layers", "head", "trace"}
        if unsupported:
            flags = ", ".join(f"--{name.replace('_', '-')}" for name in sorted(unsupported))
            raise NotImplementedError(f"gigachat4: unsupported options: {flags}")
        max_seq = kw.get("max_seq", 1024)
        resident = streamed_layers(
            export,
            device,
            max_seq,
            layers=kw.get("layers"),
            head=kw.get("head", True),
            trace=kw.get("trace", False),
        )
        if resident is not None:
            return StreamedGigaChat4(export, device, max_seq, resident)
        return GigaChat4(export, device, **kw)
    if family == "glm4v_text":
        from .glm4v_text import Glm4vText

        return Glm4vText(export, device, **kw)
    if family == "gpt_oss":
        from .gpt_oss import GptOss

        return GptOss(export, device, **kw)
    if family == "gr00t_n17":
        from .gr00t_n17 import Gr00tN1d7

        return Gr00tN1d7(export, device, **kw)
    if family == "gr00t_eagle":
        from .gr00t_eagle import Gr00tEagleDiT

        return Gr00tEagleDiT(export, device, **kw)
    if family == "cohere_transcribe_v2":
        from .cohere_transcribe_v2 import CohereTranscribeV2

        return CohereTranscribeV2(export, device, **kw)
    if family == "kandinsky_sr2":
        from .kandinsky_sr2 import KandinskySR2DiT

        return KandinskySR2DiT(export, device, **kw)
    if family == "minimax_h3_image":
        from .minimax_h3_image import MiniMaxH3ImageDiT

        return MiniMaxH3ImageDiT(export, device, **kw)
    if family == "lemondecider":
        from .lemondecider import LemonDecider

        return LemonDecider(export, device, **kw)
    if family == "flung":
        from .flung import Flung

        return Flung(export, device, **kw)
    if family == "granite_vision":
        from .granite_vision import GraniteVision

        return GraniteVision(export, device, **kw)
    if family == "muse_glimmer":
        from .muse_glimmer import MuseGlimmer

        return MuseGlimmer(export, device, **kw)
    if family == "mixtral":
        from .mixtral import Mixtral

        return Mixtral(export, device, **kw)
    if family == "paddleocr_vl":
        from .paddleocr_vl import PaddleOCRVL

        return PaddleOCRVL(export, device, **kw)
    if family == "unlimited_svg":
        from .unlimited_svg import UnlimitedSVG

        return UnlimitedSVG(export, device, **kw)
    if family == "kormo":
        from .kormo import Kormo

        return Kormo(export, device, **kw)
    if family == "flint":
        from .flint import Flint

        return Flint(export, device, **kw)
    if family == "ling3":
        from .ling3 import Ling3

        return Ling3(export, device, **kw)
    if family == "mobilellm_r2":
        from .mobilellm_r2 import MobileLLMR2

        return MobileLLMR2(export, device, **kw)
    if family == "raon1":
        from .raon1 import Raon1

        return Raon1(export, device, **kw)
    if family == "inkling2_loop":
        from .inkling2_loop import Inkling2Loop

        return Inkling2Loop(export, device, **kw)
    if family == "aion":
        from .aion import AionInstruct

        return AionInstruct(export, device, **kw)
    if family == "kanana2_o":
        from .kanana2_o import Kanana2O

        return Kanana2O(export, device, **kw)
    if family == "kolibri":
        from .kolibri import Kolibri

        return Kolibri(export, device, **kw)
    raise AssertionError(mt)
