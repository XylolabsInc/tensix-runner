# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
"""Cohere Transcribe 2.0 and 2.0-Nano Conformer ASR runner on one Tensix chip.

Runs the full speech-to-token (and optional 10 ms word-timestamp / word-boundary alignment)
pipeline on device:
  - Hi/lo BF16 512-point Hann DFT + 128-bin Slaney log-mel front end with masked per-feature norm.
  - Native BF16 x8 depthwise/pointwise subsampling preserving residual_stream_scale precision.
  - Conformer encoder with pre-RMSNorm (eps=2.44140625e-10), Macaron SwiGLU FFNs, bidirectional
    self-attention with QK-RMSNorm + pairwise RoPE, GLU + k=9 depthwise conv with folded BatchNorm.
  - Decoder with bias-free encoder_bridge, GQA self-attention (QK-RMSNorm + RoPE), cross-attention
    with precomputed K/V per utterance, SwiGLU MLP, tied LM head, and on-device argmax.
  - Single-bucket trace lifecycle (`SingleBucketTrace` with explicit `release()`), 10 ms alignment
    heads, and auto-LID prompt construction.
"""

import json
import math
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import torch

from .. import ops
from ..host_memory import safe_open

HOP = 160
NFFT = 512
WIN = 400
NMEL = 128
PREEMPH = 0.97
NB = 288
LOG_GUARD = 2.0**-24
TMAX = 512
EOS = 3
TILE = 32
MAX_SAMPLES = 30 * 16000
SEARCH = 5 * 16000
QUIET = 1600
LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
DEFAULT_BUCKETS = (32, 64, 96, 128, 160, 192, 224, 256, 384)


@dataclass(frozen=True)
class CohereV2Config:
    """Validated encoder, decoder and optional alignment configuration."""

    d: int
    h: int
    dk: int
    ff: int
    kconv: int
    nl: int
    enc_eps: float
    enc_rope_theta: float
    ff_scale: float
    dd: int
    dh: int
    dkv: int
    ddk: int
    dff: int
    ndl: int
    vocab: int
    dec_eps: float
    dec_rope_theta: float
    sub_channels: int = 256
    has_align: bool = False
    ts_layer: int = 0
    ts_vocab: int = 0
    bnd_layer: int = 0
    bnd_hidden: int = 0
    bnd_kernel: int = 5
    bnd_dilations: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, cfg):
        ec = cfg["encoder_config"]
        dc = cfg["decoder_config"]
        ac = cfg.get("alignment_head_config")
        d = int(ec["hidden_size"])
        h = int(ec["num_attention_heads"])
        dk = int(ec.get("head_dim") or d // h)
        dd = int(dc["hidden_size"])
        dh = int(dc["num_attention_heads"])
        dkv = int(dc.get("num_key_value_heads", dh))
        ddk = int(dc.get("head_dim") or dd // dh)
        return cls(
            d=d,
            h=h,
            dk=dk,
            ff=int(ec["intermediate_size"]),
            kconv=int(ec.get("conv_kernel_size", 9)),
            nl=int(ec["num_hidden_layers"]),
            enc_eps=float(ec.get("rms_norm_eps", 2.44140625e-10)),
            enc_rope_theta=float(ec.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            ff_scale=float(ec.get("feed_forward_residual_scale", 0.5)),
            dd=dd,
            dh=dh,
            dkv=dkv,
            ddk=ddk,
            dff=int(dc["intermediate_size"]),
            ndl=int(dc["num_hidden_layers"]),
            vocab=int(dc.get("vocab_size", cfg.get("vocab_size", 16384))),
            dec_eps=float(dc.get("rms_norm_eps", 2.44140625e-10)),
            dec_rope_theta=float(dc.get("rope_parameters", {}).get("rope_theta", 10000.0)),
            sub_channels=int(ec.get("subsampling_conv_channels", 256)),
            has_align=ac is not None,
            ts_layer=int(ac["word_timestamp_layer"]) if ac else 0,
            ts_vocab=int(ac["vocab_size"]) if ac else 0,
            bnd_layer=int(ac["word_boundary_layer"]) if ac else 0,
            bnd_hidden=int(ac["hidden_size"]) if ac else 0,
            bnd_kernel=int(ac.get("kernel_size", 5)) if ac else 5,
            bnd_dilations=tuple(int(x) for x in ac.get("word_boundary_dilations", ()))
            if ac
            else (),
        )


def bucket_of(n_samples, buckets=DEFAULT_BUCKETS):
    """Select the smallest tile-aligned encoder frame bucket covering `n_samples` at 16 kHz."""
    frames = 1 + int(n_samples) // HOP
    lv = -(-frames // 8)
    need = TILE * -(-lv // TILE)
    for b in buckets:
        if b >= need:
            return b
    return need


def rows_of(wav, lp):
    """Pack a 1D 16 kHz waveform into `[8*lp + 3, 160]` centered STFT rows."""
    t = 8 * lp
    x = torch.as_tensor(wav, dtype=torch.float32).reshape(-1)
    r = torch.zeros((t + 3) * HOP, dtype=torch.float32)
    n = min(int(x.numel()), t * HOP)
    r[2 * HOP : 2 * HOP + n] = x[:n]
    return r.reshape(t + 3, HOP)


def dft_matrix(dtype=torch.float64):
    """Build `[1280, 576]` centered 512-pt Hann DFT matrix with pre-emphasis fold."""
    win = torch.hann_window(WIN, periodic=False, dtype=torch.float32).to(dtype)
    w512 = torch.zeros(NFFT, dtype=dtype)
    w512[56 : 56 + WIN] = win
    m = torch.arange(NFFT, dtype=dtype)
    f = torch.arange(NFFT // 2 + 1, dtype=dtype)
    ang = 2 * math.pi * torch.outer(m, f) / NFFT
    cy = torch.zeros(640, 2 * NB, dtype=dtype)
    cy[64 : 64 + NFFT, : NFFT // 2 + 1] = w512[:, None] * torch.cos(ang)
    cy[64 : 64 + NFFT, NB : NB + NFFT // 2 + 1] = -w512[:, None] * torch.sin(ang)
    c = torch.zeros(1280, 2 * NB, dtype=dtype)
    c[:640] = cy
    c[640 : 640 + 639] = -PREEMPH * cy[1:]
    return c


def slaney_mel_filters(sr=16000, n_fft=NFFT, n_mels=NMEL, fmin=0.0, fmax=8000.0):
    """Compute `[n_mels, n_fft // 2 + 1]` Slaney triangular mel filters in float64."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        return min_log_mel + math.log(hz / min_log_hz) / logstep if hz >= min_log_hz else hz / f_sp

    def mel_to_hz(mels):
        out = mels * f_sp
        return torch.where(
            mels >= min_log_mel, min_log_hz * torch.exp(logstep * (mels - min_log_mel)), out
        )

    mels = torch.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2, dtype=torch.float64)
    mel_f = mel_to_hz(mels)
    fftfreqs = torch.linspace(0.0, sr / 2.0, n_fft // 2 + 1, dtype=torch.float64)
    fdiff = mel_f[1:] - mel_f[:-1]
    ramps = mel_f[:, None] - fftfreqs[None, :]
    weights = torch.clamp(
        torch.minimum(-ramps[:-2] / fdiff[:-1, None], ramps[2:] / fdiff[1:, None]), min=0.0
    )
    return weights * (2.0 / (mel_f[2 : n_mels + 2] - mel_f[:n_mels]))[:, None]


def mel_matrix(dtype=torch.float64, fb_tensor=None):
    """Build padded `[288, 128]` Slaney mel matrix."""
    mf = fb_tensor.squeeze(0).to(dtype) if fb_tensor is not None else slaney_mel_filters().to(dtype)
    m = torch.zeros(NB, NMEL, dtype=dtype)
    m[: NFFT // 2 + 1] = mf.T
    return m


def neox_to_llama_perm(dk):
    """Permutation mapping NeoX half-split `[a..., b...]` to interleaved pairs `[a0, b0, ...]`."""
    h = dk // 2
    return torch.stack([torch.arange(h), torch.arange(h, dk)], dim=1).reshape(-1)


def llama_rope_cos_sin(seq_len, dk, theta=10000.0):
    """Float64-derived pairwise-interleaved `[seq_len, dk]` cos/sin tables."""
    inv = 1.0 / (theta ** (torch.arange(0, dk, 2, dtype=torch.float64) / dk))
    ang = torch.arange(seq_len, dtype=torch.float64)[:, None] * inv[None, :]
    return torch.cos(ang).float().repeat_interleave(2, dim=-1), torch.sin(
        ang
    ).float().repeat_interleave(2, dim=-1)


def llama_trans_mat():
    """Standard `[1, 1, 32, 32]` pairwise rotation matrix for `rotary_embedding_llama`."""
    t = torch.zeros(1, 1, 32, 32, dtype=torch.float32)
    t[..., torch.arange(0, 32, 2), torch.arange(1, 32, 2)] = 1.0
    t[..., torch.arange(1, 32, 2), torch.arange(0, 32, 2)] = -1.0
    return t


def shift_matrix(lp, kconv=9):
    """Tile-grouped `[lp, kconv * lp]` shift matrix for depthwise Conv1d in pure matmul form."""
    pad = (kconv - 1) // 2
    m = torch.zeros(lp, lp // TILE, kconv, TILE, dtype=torch.float32)
    for t in range(lp):
        for k in range(kconv):
            j = t + k - pad
            if 0 <= j < lp:
                m[t, j // TILE, k, j % TILE] = 1.0
    return m.reshape(lp, kconv * lp)


def extract_word_timestamps_10ms(
    boundary_logits, n_frames, *, start_threshold=0.5, end_threshold=0.5
):
    """Decode `[T, 2]` 10 ms word-boundary logits into `(start_s, end_s)` spans at 10 ms resolution."""
    probs = torch.sigmoid(torch.as_tensor(boundary_logits, dtype=torch.float32)[:n_frames, :2])
    starts = (probs[:, 0] >= start_threshold).nonzero(as_tuple=False).reshape(-1).tolist()
    ends = (probs[:, 1] >= end_threshold).nonzero(as_tuple=False).reshape(-1).tolist()
    spans = []
    ei = 0
    for s in starts:
        while ei < len(ends) and ends[ei] < s:
            ei += 1
        if ei < len(ends):
            spans.append((round(s * 0.01, 3), round((ends[ei] + 1) * 0.01, 3)))
            ei += 1
    return spans


def build_prompt_ids(vocab_map, *, language="auto", mode="verbatim"):
    """Construct decoder prompt IDs supporting explicit languages and auto-LID (`language='auto'`)."""
    mode_tok = "<|clean|>" if mode == "clean" else "<|verbatim|>"
    if "<|startofcontext|>" in vocab_map and "<|pnc|>" in vocab_map:
        lang_tok = "<|unklang|>" if language in (None, "auto") else f"<|{language}|>"
        ids = []
        for tok in (
            "\u2581",
            "<|startofcontext|>",
            "<|startoftranscript|>",
            "<|pnc|>",
            mode_tok,
            lang_tok,
        ):
            if tok in vocab_map:
                ids.append(int(vocab_map[tok]))
        return ids
    bos = int(vocab_map.get("<|startoftranscript|>", 2))
    lang_tok = "<|autolang|>" if language in (None, "auto") else f"<|{language}|>"
    ids = [bos]
    for tok in (lang_tok, mode_tok, "<|transcribe|>"):
        if tok in vocab_map:
            ids.append(int(vocab_map[tok]))
    return ids


def split_audio(samples):
    """Cut 16 kHz mono samples into parts of at most 30 s, at the quietest 0.1 s of the last 5 s."""
    parts = []
    while len(samples) > MAX_SAMPLES:
        tail = samples[MAX_SAMPLES - SEARCH : MAX_SAMPLES].reshape(-1, QUIET)
        cut = MAX_SAMPLES - SEARCH + int((tail**2).mean(-1).argmin()) * QUIET + QUIET // 2
        parts.append(samples[:cut])
        samples = samples[cut:]
    if len(samples) >= WIN:
        parts.append(samples)
    return parts


def transcribe(path, language, load_model, on_segment, *, read_audio=None, check_canceled=None):
    """Emit the text of each part of the WAV in order; return the input duration in seconds."""
    from ..whisper_audio import read_wav, resample

    if language is not None and language not in LANGUAGES:
        raise ValueError(f"--language must be one of {', '.join(LANGUAGES)}, got {language!r}")
    samples, rate = (read_wav if read_audio is None else read_audio)(path)
    audio_seconds = len(samples) / rate
    if check_canceled is not None:
        check_canceled()
    parts = split_audio(resample(samples, rate, check_canceled=check_canceled).mean(-1))
    if not parts:
        return audio_seconds
    model, tok = load_model()
    prompt = build_prompt_ids(tok.get_vocab(), language=language)
    for part in parts:
        ids = model.transcribe_ids(part, prompt, check_canceled=check_canceled)
        text = " ".join(tok.decode(ids, skip_special_tokens=True).splitlines()).strip()
        if text:
            on_segment(text)
    return audio_seconds


@contextmanager
def _captured_trace(ttnn, dev, graph_fn):
    tid = ttnn.begin_trace_capture(dev, cq_id=0)
    try:
        try:
            out = graph_fn()
        finally:
            ttnn.end_trace_capture(dev, tid, cq_id=0)
        yield tid, out
    finally:
        ttnn.release_trace(dev, tid)


def _ttnn_dtype(ttnn, fmt):
    return {
        "float32": ttnn.float32,
        "bfloat16": ttnn.bfloat16,
        "bfloat8_b": ttnn.bfloat8_b,
        "bfloat4_b": ttnn.bfloat4_b,
    }[fmt]


class CohereTranscribeV2:
    """Config-driven Cohere Transcribe 2.0 / 2.0-Nano runner on Wormhole / Blackhole (or ttsim)."""

    def __init__(self, root, device, *, load_align=False, max_enc_layers=None, max_dec_layers=None):
        import ttnn

        self.ttnn = ttnn
        self.device = device
        self.root = Path(root if isinstance(root, (str, Path)) else root.root)
        if (self.root / "tensix_pack.json").exists():
            raise NotImplementedError(
                "Cohere Transcribe reads its components, not tensix_pack.json"
            )
        cfg_dict = json.loads((self.root / "config.json").read_text(encoding="utf-8"))
        self.cfg = CohereV2Config.from_dict(cfg_dict)
        self.nl = self.cfg.nl if max_enc_layers is None else min(self.cfg.nl, max_enc_layers)
        self.ndl = self.cfg.ndl if max_dec_layers is None else min(self.cfg.ndl, max_dec_layers)
        self.dram = ttnn.DRAM_MEMORY_CONFIG
        self.ck_hi = ops.compute_config("hifi4")
        self.ck_mm = ops.compute_config("hifi2")
        self.trans = self._up(llama_trans_mat(), ttnn.bfloat16)
        self._buckets = {}
        self.align_w = None

        if not (self.root / "component.json").is_file():
            raise FileNotFoundError(
                f"{self.root}: expected portable component pack with component.json "
                "(export with tensix_bfp.export --config configs/cohere-transcribe-2.0*.toml)"
            )
        self._comp_doc = json.loads((self.root / "component.json").read_text(encoding="utf-8"))
        self._load_components(load_align=load_align)

    def _up(self, t, dtype=None, layout=None):
        ttnn = self.ttnn
        return ttnn.from_torch(
            t.contiguous(),
            dtype=dtype or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            device=self.device,
            memory_config=self.dram,
        )

    def _load_comp(self, name):
        ttnn = self.ttnn
        rec = self._comp_doc["components"][name]
        out = {}
        with safe_open(str(self.root / rec["file"]), framework="pt", device="cpu") as f:
            for full_key, meta in rec["tensors"].items():
                parts = full_key.rsplit(".", 2)
                base_key = parts[0]
                fmt = meta["native_format"]
                lay = (
                    ttnn.ROW_MAJOR_LAYOUT
                    if meta["source_layout"] == "row_major"
                    else ttnn.TILE_LAYOUT
                )
                ten = f.get_tensor(full_key)
                if fmt in ("bfloat8_b", "bfloat4_b"):
                    ten = ten.float()
                out[base_key] = self._up(ten, _ttnn_dtype(ttnn, fmt), lay)
        return out

    def _load_components(self, *, load_align=False):
        fe = self._load_comp("fe")
        self.dft = (fe["fe.dft.hi"], fe["fe.dft.lo"])
        self.mel = (fe["fe.mel.hi"], fe["fe.mel.lo"])
        self.ones32 = fe["fe.ones32"]

        # Subsampling weights are strictly native bfloat16 (preserves residual_stream_scale).
        self.sub = self._load_comp("sub")
        sub_rec = self._comp_doc["components"]["sub"]
        with safe_open(str(self.root / sub_rec["file"]), framework="pt", device="cpu") as sf:
            sub_keys = {k.rsplit(".", 2)[0]: k for k in sub_rec["tensors"]}
            dw2_raw = sf.get_tensor(sub_keys["sub.dw2"]).to(torch.bfloat16)
            db2_raw = sf.get_tensor(sub_keys["sub.db2"]).to(torch.bfloat16).reshape(-1)
            dw3_raw = sf.get_tensor(sub_keys["sub.dw3"]).to(torch.bfloat16)
            db3_raw = sf.get_tensor(sub_keys["sub.db3"]).to(torch.bfloat16).reshape(-1)
        self.w2rows = [
            [self._up(dw2_raw[:, a, b].repeat(16)[None, :]) for b in range(3)] for a in range(3)
        ]
        self.b2row = self._up(db2_raw.repeat(16)[None, :])
        self.w3rows = [
            [self._up(dw3_raw[:, a, b].repeat(16)[None, :]) for b in range(3)] for a in range(3)
        ]
        self.b3row = self._up(db3_raw.repeat(16)[None, :])
        self._lrot = {}

        self.enc_layers = []
        for i in range(self.nl):
            c = self._load_comp(f"encoder_{i:02d}")
            p = f"enc.{i}."
            dw_raw = self.ttnn.to_torch(c[p + "dw"]).float()  # [kconv, d]
            taps32 = self._up(
                dw_raw.reshape(1, self.cfg.kconv, 1, self.cfg.d)
                .expand(1, self.cfg.kconv, TILE, self.cfg.d)
                .contiguous()
            )
            c[p + "taps32"] = taps32
            self.enc_layers.append(c)

        self.dec_layers = [self._load_comp(f"decoder_{i:02d}") for i in range(self.ndl)]
        self.dec = self._load_comp("dec")
        self.head_w = self._load_comp("head")["head.w"]
        if load_align and "align" in self._comp_doc["components"]:
            self.align_w = self._load_comp("align")

    def bucket(self, lp):
        if lp not in self._buckets:
            bcomp = self._load_comp(f"b{lp}")
            t = 8 * lp
            k_ar = torch.arange(t, dtype=torch.float32)
            tail = HOP * (k_ar[:, None] - 2) + torch.arange(640, dtype=torch.float32)[None] + 2
            t3 = torch.arange(lp, dtype=torch.float32)
            b = {
                "cos": bcomp[f"b{lp}.cos"],
                "sin": bcomp[f"b{lp}.sin"],
                "frame": bcomp[f"b{lp}.frame"],
                "tail": self._up(tail, self.ttnn.float32),
                "t3": bcomp[f"b{lp}.t3_0"],
                "t3row": self._up((HOP * (8 * t3 + 1))[None, :], self.ttnn.float32),
                "shift": self._up(shift_matrix(lp, self.cfg.kconv)[None]),
                "down": self._up(
                    torch.eye(lp, dtype=torch.bfloat16)
                    .roll(1, dims=0)
                    .index_fill(0, torch.tensor([0]), 0.0)
                ),
                "zeros_sub": self._up(torch.zeros(lp, self.cfg.sub_channels)),
            }
            for r in range(-3, 4):
                t1 = 4 * t3 + r
                thr = torch.where(t1 >= 0, HOP * (2 * t1 + 1), torch.full_like(t1, 1e9))
                b[f"t1_{r}"] = self._up(thr[:, None], self.ttnn.float32)
            t2_list = []
            for s in (-1, 0, 1):
                t2 = 2 * t3 + s
                thr = torch.where(t2 >= 0, HOP * (4 * t2 + 1), torch.full_like(t2, 1e9))
                b[f"t2_{s}"] = self._up(thr[:, None], self.ttnn.float32)
                t2_list.extend([thr, thr])
            b["t2stack"] = self._up(torch.cat(t2_list)[:, None], self.ttnn.float32)
            self._buckets[lp] = b
        return self._buckets[lp]

    def _mm(self, x, w, bias=None, ck=None, dtype=None):
        ttnn = self.ttnn
        return ttnn.linear(
            x,
            w,
            bias=bias,
            compute_kernel_config=ck or self.ck_mm,
            dtype=dtype or ttnn.bfloat16,
            memory_config=self.dram,
        )

    def _rmsnorm(self, x, w, eps):
        ttnn = self.ttnn
        return ttnn.rms_norm(
            x, epsilon=eps, weight=w, compute_kernel_config=self.ck_hi, memory_config=self.dram
        )

    def _llama_rot_mat(self, dk):
        if dk not in self._lrot:
            t = torch.zeros(dk, dk, dtype=torch.float32)
            t[torch.arange(0, dk, 2), torch.arange(1, dk, 2)] = 1.0
            t[torch.arange(1, dk, 2), torch.arange(0, dk, 2)] = -1.0
            self._lrot[dk] = self._up(t)
        return self._lrot[dk]

    def _apply_rope(self, x, cos, sin):
        ttnn = self.ttnn
        if x.shape[-2] >= TILE:
            kw = {"compute_kernel_config": self.ck_hi} if x.shape[-1] <= 128 else {}
            return ttnn.experimental.rotary_embedding_llama(
                x, cos, sin, self.trans, is_decode_mode=False, memory_config=self.dram, **kw
            )
        xr = self._mm(x, self._llama_rot_mat(x.shape[-1]), ck=self.ck_hi)
        return ttnn.add(ttnn.multiply(x, cos), ttnn.multiply(xr, sin))

    def _as_sample_count(self, n_t):
        if isinstance(n_t, (int, float)):
            return self._up(torch.tensor([[float(n_t)]], dtype=torch.float32), self.ttnn.float32)
        return n_t

    def _mask(self, thr, n_t, dtype=None):
        ttnn = self.ttnn
        return ttnn.typecast(ttnn.le(thr, n_t, memory_config=self.dram), dtype or ttnn.bfloat16)

    def _colsum(self, x, rows):
        ttnn = self.ttnn
        s = ttnn.matmul(
            self.ones32,
            ttnn.reshape(x, [rows // TILE, TILE, x.shape[-1]]),
            compute_kernel_config=self.ck_hi,
            dtype=ttnn.float32,
        )
        return ttnn.sum(s, dim=0, keepdim=False)

    def frontend(self, rows, n_t, lp):
        """Compute normalized `[8*lp, 128]` log-mel spectrogram on device."""
        ttnn = self.ttnn
        if isinstance(rows, torch.Tensor):
            rows = self._up(rows.to(torch.float32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        n_t = self._as_sample_count(n_t)
        k = self.bucket(lp)
        t = 8 * lp
        parts = [ttnn.slice(rows, [d, 0], [d + t, HOP]) for d in range(4)]
        fr = ttnn.to_layout(ttnn.concat(parts, dim=-1), ttnn.TILE_LAYOUT)
        tail = self._mask(k["tail"], n_t, ttnn.float32)
        fr2 = ttnn.concat([fr, ttnn.multiply(fr, tail)], dim=-1)

        def mm3(a, b):
            ah = ttnn.typecast(a, ttnn.bfloat16)
            al = ttnn.typecast(ttnn.subtract(a, ttnn.typecast(ah, ttnn.float32)), ttnn.bfloat16)
            bh, bl = b
            s = ttnn.add(
                self._mm(ah, bh, ck=self.ck_hi, dtype=ttnn.float32),
                self._mm(ah, bl, ck=self.ck_hi, dtype=ttnn.float32),
            )
            return ttnn.add(s, self._mm(al, bh, ck=self.ck_hi, dtype=ttnn.float32))

        x = mm3(fr2, self.dft)
        re, im = ttnn.slice(x, [0, 0], [t, NB]), ttnn.slice(x, [0, NB], [t, 2 * NB])
        power = ttnn.add(ttnn.multiply(re, re), ttnn.multiply(im, im))
        mel = mm3(power, self.mel)
        lg = ttnn.log(ttnn.add(mel, LOG_GUARD))
        m = self._mask(k["frame"], n_t, ttnn.float32)
        tv = self._colsum(m, t)
        mean = ttnn.multiply(self._colsum(ttnn.multiply(lg, m), t), ttnn.reciprocal(tv))
        dev = ttnn.multiply(ttnn.subtract(lg, mean), m)
        var = ttnn.multiply(
            self._colsum(ttnn.multiply(dev, dev), t), ttnn.reciprocal(ttnn.subtract(tv, 1.0))
        )
        inv = ttnn.reciprocal(ttnn.add(ttnn.sqrt(var), 1e-5))
        return ttnn.typecast(ttnn.multiply(dev, inv), ttnn.bfloat16)

    def subsample(self, feat, n_t, lp):
        """Run native BF16 x8 depthwise/pointwise subsampling from `[8*lp, 128]` to `[1, lp, d]`."""
        ttnn, pc = self.ttnn, self.cfg
        n_t = self._as_sample_count(n_t)
        k = self.bucket(lp)
        ch = pc.sub_channels
        w16 = 16 * ch
        f8 = ttnn.reshape(feat, [lp, 8 * NMEL])
        f8p = self._mm(k["down"], f8, ck=self.ck_hi)
        f2 = ttnn.concat([f8p, f8], dim=-1)
        h1 = {}
        for r in range(-3, 4):
            a = ttnn.slice(f2, [0, (2 * r + 7) * NMEL], [lp, (2 * r + 10) * NMEL])
            y = ttnn.silu(self._mm(a, self.sub["sub.m1"], self.sub["sub.b1"]))
            h1[r] = ttnn.multiply(y, self._mask(k[f"t1_{r}"], n_t))

        def fblock(plane, q):
            if q >= 0:
                return ttnn.slice(plane, [0, q * w16], [lp, (q + 1) * w16])
            b = ttnn.slice(plane, [0, 3 * w16], [lp, 4 * w16 - ch])
            return ttnn.concat([k["zeros_sub"], b], dim=-1)

        def dw(blocks, rows, bias):
            acc = None
            for dt in range(3):
                for df in range(3):
                    term = ttnn.multiply(blocks(dt, df), rows[dt][df])
                    acc = term if acc is None else ttnn.add(acc, term)
            return ttnn.add(acc, bias)

        planes = []
        for s in (-1, 0, 1):
            m = self._mask(k[f"t2_{s}"], n_t)
            for pf in (0, 1):
                acc = dw(
                    lambda dt, df, s=s, pf=pf: fblock(h1[2 * s + dt - 1], 2 * pf + df - 1),
                    self.w2rows,
                    self.b2row,
                )
                planes.append(ttnn.multiply(acc, m))
        st = ttnn.reshape(ttnn.concat(planes, dim=0), [6 * lp * 16, ch])
        y = ttnn.silu(self._mm(st, self.sub["sub.pw2"], self.sub["sub.pb2"]))
        y = ttnn.multiply(ttnn.reshape(y, [6 * lp, w16]), self._mask(k["t2stack"], n_t))
        h2 = {}
        for j, key in enumerate((s, pf) for s in (-1, 0, 1) for pf in (0, 1)):
            h2[key] = ttnn.slice(y, [j * lp, 0], [(j + 1) * lp, w16])

        def f2block(dt, df):
            s = dt - 1
            if df == 1:
                return h2[(s, 0)]
            b = h2[(s, 1)]
            if df == 2:
                return b
            return ttnn.concat([k["zeros_sub"], ttnn.slice(b, [0, 0], [lp, w16 - ch])], dim=-1)

        m3 = self._mask(k["t3"], n_t)
        acc = ttnn.multiply(dw(f2block, self.w3rows, self.b3row), m3)
        y = ttnn.silu(
            self._mm(ttnn.reshape(acc, [lp * 16, ch]), self.sub["sub.pw3"], self.sub["sub.pb3"])
        )
        h3 = ttnn.multiply(ttnn.reshape(y, [lp, w16]), m3)
        return ttnn.reshape(self._mm(h3, self.sub["sub.wo"], self.sub["sub.bo"]), [1, lp, pc.d])

    def encode_features(self, x_sub, n_t, lp, *, keep_align=False):
        """Run Conformer encoder stack over `[1, lp, d]` subsampled frames."""
        ttnn, pc = self.ttnn, self.cfg
        n_t = self._as_sample_count(n_t)
        k = self.bucket(lp)
        valid_row = self._mask(k["t3row"], n_t)
        keymask = ttnn.reshape(ttnn.multiply(ttnn.rsub(valid_row, 1.0), -1e9), [1, 1, 1, lp])
        rowmask = ttnn.reshape(self._mask(k["t3"], n_t), [1, lp, 1])

        x = x_sub
        h_ctc = h_bnd = None
        for i, layer in enumerate(self.enc_layers):
            p = f"enc.{i}."
            # Macaron FFN1
            for which in ("ff1",):
                h = self._rmsnorm(x, layer[p + which + ".n"], pc.enc_eps)
                g = ttnn.silu(self._mm(h, layer[p + which + ".gw"], layer[p + which + ".gb"]))
                u = self._mm(h, layer[p + which + ".uw"], layer[p + which + ".ub"])
                x = ttnn.add(
                    x,
                    self._mm(
                        ttnn.multiply(g, u), layer[p + which + ".dw"], layer[p + which + ".db"]
                    ),
                )

            # Bidirectional self-attention with QK-RMSNorm + pairwise RoPE
            h = self._rmsnorm(x, layer[p + "an"], pc.enc_eps)
            qkv = self._mm(h, layer[p + "qkv.w"])
            q, kk, v = ttnn.transformer.split_query_key_value_and_split_heads(
                qkv, num_heads=pc.h, transpose_key=False, memory_config=self.dram
            )
            q = self._apply_rope(self._rmsnorm(q, layer[p + "qn"], pc.enc_eps), k["cos"], k["sin"])
            kk = self._apply_rope(
                self._rmsnorm(kk, layer[p + "kn"], pc.enc_eps), k["cos"], k["sin"]
            )
            sc = ttnn.matmul(
                q, kk, transpose_b=True, compute_kernel_config=self.ck_hi, memory_config=self.dram
            )
            att = ttnn.softmax(
                ttnn.add(ttnn.multiply(sc, pc.dk**-0.5), keymask),
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=self.ck_hi,
                memory_config=self.dram,
            )
            o = ttnn.transformer.concatenate_heads(
                self._mm(att, v, ck=self.ck_hi), memory_config=self.dram
            )
            x = ttnn.add(x, self._mm(o, layer[p + "ow"], layer[p + "ob"]))

            # Conformer conv module (GLU + rowmask + depthwise k=9 + SiLU + pw2)
            g = self._mm(
                self._rmsnorm(x, layer[p + "cn"], pc.enc_eps), layer[p + "p1w"], layer[p + "p1b"]
            )
            glu = ttnn.multiply(
                ttnn.slice(g, [0, 0, 0], [1, lp, pc.d]),
                ttnn.sigmoid(ttnn.slice(g, [0, 0, pc.d], [1, lp, 2 * pc.d])),
            )
            glu = ttnn.multiply(glu, rowmask)
            t9 = ttnn.multiply(ttnn.reshape(glu, [lp // TILE, 1, TILE, pc.d]), layer[p + "taps32"])
            dw_y = ttnn.add(
                self._mm(k["shift"], ttnn.reshape(t9, [1, pc.kconv * lp, pc.d]), ck=self.ck_hi),
                layer[p + "dwb"],
            )
            x = ttnn.add(x, self._mm(ttnn.silu(dw_y), layer[p + "p2w"], layer[p + "p2b"]))

            # Macaron FFN2
            h = self._rmsnorm(x, layer[p + "ff2.n"], pc.enc_eps)
            g = ttnn.silu(self._mm(h, layer[p + "ff2.gw"], layer[p + "ff2.gb"]))
            u = self._mm(h, layer[p + "ff2.uw"], layer[p + "ff2.ub"])
            x = ttnn.add(x, self._mm(ttnn.multiply(g, u), layer[p + "ff2.dw"], layer[p + "ff2.db"]))

            if keep_align:
                if i == pc.ts_layer:
                    h_ctc = x
                if i == pc.bnd_layer:
                    h_bnd = x

        x = self._rmsnorm(x, self.dec["enc.final_norm"], pc.enc_eps)
        if keep_align:
            return x, keymask, h_ctc, h_bnd
        return x, keymask

    def cross_kv(self, enc, lp):
        """Precompute decoder cross-attention `(K^T, V)` pairs once per utterance."""
        ttnn, pc = self.ttnn, self.cfg
        enc_b = self._mm(enc, self.dec["dec.bridge"])
        out = []
        for i, layer in enumerate(self.dec_layers):
            p = f"dec.{i}."
            kv = self._mm(enc_b, layer[p + "ckv.w"])
            k = ttnn.slice(kv, [0, 0, 0], [1, lp, pc.dd])
            v = ttnn.slice(kv, [0, 0, pc.dd], [1, lp, 2 * pc.dd])
            kh = ttnn.permute(ttnn.reshape(k, [1, lp, pc.dh, pc.ddk]), (0, 2, 1, 3))
            vh = ttnn.permute(ttnn.reshape(v, [1, lp, pc.dh, pc.ddk]), (0, 2, 1, 3))
            kh = self._rmsnorm(kh, layer[p + "ckn"], pc.dec_eps)
            out.append((ttnn.transpose(kh, -2, -1), vh))
        return out

    def decode_step_logits(self, tok_id, pos_idx, st):
        """Run one autoregressive decoder step at `pos_idx`, updating `st` KV caches."""
        ttnn, pc = self.ttnn, self.cfg
        tok_t = self._up(
            torch.tensor([[tok_id]], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        )
        pos_t = self._up(
            torch.tensor([[pos_idx]], dtype=torch.int32), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT
        )
        x = ttnn.embedding(tok_t, self.dec["dec.emb"], layout=ttnn.TILE_LAYOUT)
        cos_p = ttnn.reshape(
            ttnn.embedding(pos_t, self.dec["dec.cos_tab"], layout=ttnn.TILE_LAYOUT),
            [1, 1, 1, pc.ddk],
        )
        sin_p = ttnn.reshape(
            ttnn.embedding(pos_t, self.dec["dec.sin_tab"], layout=ttnn.TILE_LAYOUT),
            [1, 1, 1, pc.ddk],
        )
        kv_w = pc.dkv * pc.ddk
        scale = pc.ddk**-0.5
        rep = pc.dh // pc.dkv

        smask_h = torch.full((1, 1, 1, TMAX), -1e9, dtype=torch.bfloat16)
        smask_h[..., : pos_idx + 1] = 0.0
        smask = self._up(smask_h)
        oh_h = torch.zeros((1, 1, TMAX, 1), dtype=torch.bfloat16)
        oh_h[0, 0, pos_idx, 0] = 1.0
        oh = self._up(oh_h)

        for i, layer in enumerate(self.dec_layers):
            p = f"dec.{i}."
            qkv = self._mm(self._rmsnorm(x, layer[p + "sn"], pc.dec_eps), layer[p + "sqkv.w"])
            qr = ttnn.permute(
                ttnn.reshape(ttnn.slice(qkv, [0, 0, 0], [1, 1, pc.dd]), [1, 1, pc.dh, pc.ddk]),
                (0, 2, 1, 3),
            )
            kr = ttnn.permute(
                ttnn.reshape(
                    ttnn.slice(qkv, [0, 0, pc.dd], [1, 1, pc.dd + kv_w]), [1, 1, pc.dkv, pc.ddk]
                ),
                (0, 2, 1, 3),
            )
            vh = ttnn.permute(
                ttnn.reshape(
                    ttnn.slice(qkv, [0, 0, pc.dd + kv_w], [1, 1, pc.dd + 2 * kv_w]),
                    [1, 1, pc.dkv, pc.ddk],
                ),
                (0, 2, 1, 3),
            )
            qh = self._apply_rope(self._rmsnorm(qr, layer[p + "sqn"], pc.dec_eps), cos_p, sin_p)
            kh = self._apply_rope(self._rmsnorm(kr, layer[p + "skn"], pc.dec_eps), cos_p, sin_p)
            st["kc"][i] = ttnn.add(st["kc"][i], ttnn.multiply(oh, kh))
            st["vc"][i] = ttnn.add(st["vc"][i], ttnn.multiply(oh, vh))
            if rep > 1:
                kc_r = ttnn.reshape(st["kc"][i], [pc.dkv, 1, TMAX, pc.ddk])
                vc_r = ttnn.reshape(st["vc"][i], [pc.dkv, 1, TMAX, pc.ddk])
                k_full = ttnn.reshape(ttnn.concat([kc_r] * rep, dim=1), [1, pc.dh, TMAX, pc.ddk])
                v_full = ttnn.reshape(ttnn.concat([vc_r] * rep, dim=1), [1, pc.dh, TMAX, pc.ddk])
            else:
                k_full, v_full = st["kc"][i], st["vc"][i]
            sc = ttnn.matmul(
                qh,
                k_full,
                transpose_b=True,
                compute_kernel_config=self.ck_hi,
                memory_config=self.dram,
            )
            att = ttnn.softmax(
                ttnn.add(ttnn.multiply(sc, scale), smask),
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=self.ck_hi,
            )
            o = ttnn.reshape(
                ttnn.permute(self._mm(att, v_full, ck=self.ck_hi), (0, 2, 1, 3)), [1, 1, pc.dd]
            )
            x = ttnn.add(x, self._mm(o, layer[p + "so.w"]))

            cq = ttnn.permute(
                self._rmsnorm(
                    ttnn.reshape(
                        self._mm(self._rmsnorm(x, layer[p + "cn"], pc.dec_eps), layer[p + "cq.w"]),
                        [1, 1, pc.dh, pc.ddk],
                    ),
                    layer[p + "cqn"],
                    pc.dec_eps,
                ),
                (0, 2, 1, 3),
            )
            kt, vv = st["ckv"][i]
            catt = ttnn.softmax(
                ttnn.add(ttnn.multiply(self._mm(cq, kt, ck=self.ck_hi), scale), st["cmask"]),
                dim=-1,
                numeric_stable=True,
                compute_kernel_config=self.ck_hi,
            )
            co = ttnn.reshape(
                ttnn.permute(self._mm(catt, vv, ck=self.ck_hi), (0, 2, 1, 3)), [1, 1, pc.dd]
            )
            x = ttnn.add(x, self._mm(co, layer[p + "co.w"]))

            fh = self._rmsnorm(x, layer[p + "fn"], pc.dec_eps)
            fg = ttnn.silu(self._mm(fh, layer[p + "gate.w"]))
            fu = self._mm(fh, layer[p + "up.w"])
            x = ttnn.add(x, self._mm(ttnn.multiply(fg, fu), layer[p + "down.w"]))

        logits = self._mm(
            self._rmsnorm(x, self.dec["dec.final_norm"], pc.dec_eps),
            self.head_w,
            ck=self.ck_hi,
            dtype=ttnn.float32,
        )
        return ttnn.reshape(logits, [1, pc.vocab])

    def init_decode_state(self, enc, cmask, lp):
        """Allocate per-utterance self KV caches and precomputed cross KV."""
        pc = self.cfg
        z = torch.zeros(1, pc.dkv, TMAX, pc.ddk, dtype=torch.bfloat16)
        return {
            "ckv": self.cross_kv(enc, lp),
            "cmask": cmask,
            "kc": [self._up(z) for _ in range(self.ndl)],
            "vc": [self._up(z) for _ in range(self.ndl)],
        }

    def transcribe_ids(self, waveform, prompt, *, check_canceled=None):
        """Greedy token IDs of at most 30 s of 16 kHz mono audio, without the end token."""
        ttnn = self.ttnn
        lp = bucket_of(len(waveform))
        n_t = self._as_sample_count(len(waveform))
        feat = self.frontend(rows_of(waveform, lp), n_t, lp)
        enc, cmask = self.encode_features(self.subsample(feat, n_t, lp), n_t, lp)
        st = self.init_decode_state(enc, cmask, lp)
        for pos, token in enumerate(prompt):
            logits = self.decode_step_logits(token, pos, st)
        out = []
        for pos in range(len(prompt), TMAX + 1):
            if check_canceled is not None:
                check_canceled()
            top = ttnn.argmax(ttnn.to_layout(logits, ttnn.ROW_MAJOR_LAYOUT), dim=-1)
            token = int(ttnn.to_torch(top).reshape(-1)[0])
            if token == EOS:
                break
            out.append(token)
            if pos < TMAX:
                logits = self.decode_step_logits(token, pos, st)
        return out


class SingleBucketTrace:
    """Single-bucket trace lifecycle managing capture and clean `release()` between buckets."""

    def __init__(self, model: CohereTranscribeV2, lp: int, *, capture: bool = False):
        self.model = model
        self.lp = int(lp)
        self.capture = bool(capture)
        self._stack = ExitStack()
        self._buffers = []
        self._trace_id = None
        self._out = None

    def bind(self, graph_fn, *buffers):
        """Capture `graph_fn` once when `capture=True` and track owned device buffers."""
        self._buffers.extend(buffers)
        if not self.capture:
            self._graph_fn = graph_fn
            return self
        graph_fn()
        self.model.ttnn.synchronize_device(self.model.device)
        tid, out = self._stack.enter_context(
            _captured_trace(self.model.ttnn, self.model.device, graph_fn)
        )
        self.model.ttnn.synchronize_device(self.model.device)
        self._trace_id = tid
        self._out = out
        return self

    def run(self):
        """Execute captured trace or eager graph."""
        if self.capture:
            self.model.ttnn.execute_trace(
                self.model.device, self._trace_id, cq_id=0, blocking=False
            )
            return self._out
        return self._graph_fn()

    def release(self):
        """Release trace region and deallocate all bucket scratch buffers before bucket switch."""
        self._stack.close()
        for t in self._buffers:
            with suppress(RuntimeError):
                self.model.ttnn.deallocate(t)
        self._buffers.clear()
        self._trace_id = None
        self._out = None
