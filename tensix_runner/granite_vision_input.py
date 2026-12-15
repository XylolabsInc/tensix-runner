# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
# The grid search, the short-query rule and its templates are adapted from
# processing_modernvbert_granite_naflex_qformer.py of ibm-granite/granite-embedding-748m-vision-r2
# (revision 7998c8b, Apache-2.0); see ORIGINS.md.
"""Host input preparation for Granite-Embedding-748M-Vision-R2: the NaFlex patch grid of an image,
its normalized patches, the image prompt's tokens, and the expansion of one- and two-word queries.
"""

import math
import unicodedata

import numpy as np
import torch
import torch.nn.functional as F

IMAGE_TOKEN = "<image>"

SHORT_QUERY_TEMPLATES = {
    "en": "pages about {q}",
    "fr": "pages sur {q}",
    "de": "Seiten über {q}",
    "es": "páginas sobre {q}",
    "hi": "{q} के बारे में पृष्ठ",
    "zh": "关于{q}的页面",
    "ja": "{q}に関するページ",
    "ar": "صفحات عن {q}",
    "th": "หน้าเกี่ยวกับ{q}",
}

# Scripts written without word spaces count letters instead of words (kana up to 7, Han up to 4,
# Thai, Lao, Myanmar and Khmer up to 10); the first script present in this order decides.
_NOSPACE_RANGES = {
    "kana": ((0x3040, 0x30FF), (0x31F0, 0x31FF)),
    "han": ((0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF), (0x20000, 0x323AF)),
    "thai": ((0x0E00, 0x0E7F),),
    "other": ((0x0E80, 0x0EFF), (0x1000, 0x109F), (0x1780, 0x17FF)),
}
_NOSPACE_MAX = {"kana": 7, "han": 4, "thai": 10, "other": 10}
_NOSPACE_LANGUAGE = {"kana": "ja", "han": "zh", "thai": "th"}
_DOWNSCALED = (-2, -1, 0, 1)
_UPSCALED = (-1, 0, 1, 2)


def _script(ch):
    cp = ord(ch)
    for script, ranges in _NOSPACE_RANGES.items():
        if any(lo <= cp <= hi for lo, hi in ranges):
            return script
    return None


def short_query_language(query):
    """The template language for a query short enough to expand ("" for the default), else None."""
    scripts, units, in_run = set(), 0, False
    for ch in unicodedata.normalize("NFKC", query):
        category = unicodedata.category(ch)
        if category.startswith("M"):
            continue
        script = _script(ch) if category.startswith("L") else None
        if script is not None:
            scripts.add(script)
            units += 1
            in_run = False
        elif ch.isalnum():
            units += not in_run
            in_run = True
        else:
            in_run = False
    script = next((s for s in _NOSPACE_RANGES if s in scripts), None)
    if script is None:
        return "" if 1 <= len(query.split()) <= 2 else None
    return _NOSPACE_LANGUAGE.get(script, "") if 1 <= units <= _NOSPACE_MAX[script] else None


def query_text(text):
    """A retrieval query as the model's processor writes it: one or two words become a sentence."""
    query = text.strip()
    language = short_query_language(query) if IMAGE_TOKEN not in text else None
    if language is None:
        return text
    return SHORT_QUERY_TEMPLATES.get(language or "en", SHORT_QUERY_TEMPLATES["en"]).format(q=query)


def _round_to_windows(target_h, target_w, window, max_patches, min_patches, scale):
    """The window-aligned grid near the target that best keeps the aspect ratio, preferring grids
    within the patch budget, then the closest patch count (in log space)."""
    log_aspect = math.log(target_w / target_h)
    target = target_h * target_w
    hw, ww = round(target_h / window), round(target_w / window)
    offsets = _DOWNSCALED if scale < 1.0 else _UPSCALED
    best = best_err = None
    for dh in offsets:
        for dw in offsets:
            nh, nw = hw + dh, ww + dw
            if nh < 1 or nw < 1:
                continue
            h, w = nh * window, nw * window
            count = h * w
            outside = count > max_patches or count < min_patches
            err = (int(outside), abs(math.log(w / h) - log_aspect), abs(math.log(count / target)))
            if best_err is None or err < best_err:
                best, best_err = (h, w), err
    return best


def target_grid(height, width, patch, window, max_patches, min_patches):
    """The (rows, columns) patch grid for an image of height x width pixels."""
    th, tw = height / patch, width / patch
    count = th * tw
    scale = 1.0
    if count < min_patches:
        scale = math.sqrt(min_patches / count)
    elif count > max_patches:
        scale = math.sqrt(max_patches / count)
    return _round_to_windows(th * scale, tw * scale, window, max_patches, min_patches, scale)


def image_patches(image, cfg):
    """Resize an RGB image to its grid (antialiased bilinear on bytes), scale to [-1, 1] and cut
    [rows * columns, patch * patch * 3] patches in raster order, channels last in each patch."""
    if getattr(image, "n_frames", 1) != 1:
        raise NotImplementedError("granite_vision embeds one still image per input")
    if min(image.width, image.height) < 1:
        raise ValueError("empty image")
    p = cfg.patch
    gh, gw = target_grid(
        image.height, image.width, p, cfg.window_side, cfg.max_patches, cfg.min_patches
    )
    rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None]
    pixels = F.interpolate(
        rgb, (gh * p, gw * p), mode="bilinear", align_corners=False, antialias=True
    )
    pixels = (pixels[0].float() * (1 / 255) - 0.5) / 0.5
    patches = pixels.reshape(3, gh, p, gw, p).permute(1, 3, 2, 4, 0).reshape(gh * gw, -1)
    return patches, (gh, gw)


def image_prompt(tok, cfg, grid):
    """The token ids of an image document: the post-processor's specials around the image run."""
    from .models.granite_vision import image_tokens

    count = image_tokens(cfg, *grid)
    ids = tok.encode(IMAGE_TOKEN * count, add_special_tokens=True).ids
    if ids.count(cfg.image_token) != count:
        raise ValueError(f"the tokenizer does not keep {IMAGE_TOKEN} as one token")
    return ids
