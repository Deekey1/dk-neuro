from __future__ import annotations

import base64
import hashlib
import io
import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


_COLOR_KEYWORDS: List[Tuple[Tuple[str, ...], Tuple[float, float, float]]] = [
    (("красн", "алый", "розов", "red", "crimson", "pink"), (0.92, 0.22, 0.22)),
    (("оранж", "рыж", "orange", "amber"), (0.95, 0.55, 0.15)),
    (("жёлт", "желт", "золот", "yellow", "gold"), (0.94, 0.85, 0.22)),
    (("зелён", "зелен", "трав", "лес", "green", "emerald"), (0.20, 0.78, 0.30)),
    (("голуб", "неб", "бирюз", "cyan", "sky"), (0.25, 0.75, 0.92)),
    (("син", "мор", "blue", "navy"), (0.20, 0.38, 0.88)),
    (("фиолет", "сирен", "purple", "violet"), (0.62, 0.28, 0.85)),
    (("бел", "светл", "снег", "облак", "white", "bright", "snow"), (0.94, 0.94, 0.94)),
    (("чёрн", "черн", "тёмн", "темн", "тень", "black", "dark", "shadow"), (0.10, 0.10, 0.12)),
]


def _decode_b64_bytes(image_b64: str) -> bytes:
    s = image_b64.strip()
    if "," in s and s.lower().startswith("data:"):
        s = s.split(",", 1)[1]
    s = re.sub(r"\s+", "", s)
    return base64.b64decode(s)


def _rgb_to_hex(r: float, g: float, b: float) -> str:
    ri = max(0, min(255, int(round(r * 255.0))))
    gi = max(0, min(255, int(round(g * 255.0))))
    bi = max(0, min(255, int(round(b * 255.0))))
    return f"#{ri:02x}{gi:02x}{bi:02x}"


def _sobel_edge_map(gray: np.ndarray) -> np.ndarray:
    """Fast vectorized 3x3 Sobel edge magnitude in [0, 1]."""
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy)
    mx = float(np.percentile(mag, 99.0)) + 1e-6
    return np.clip(mag / mx, 0.0, 1.0)


def analyze_image_b64(
    image_b64: str,
    max_side: int = 1024,
    preview_max_side: int = 512,
    patch_size_px: int = 14,
    spatial_merge: int = 2,
) -> Dict[str, Any]:
    """
    Decodes an uploaded image, normalizes orientation & resolution for Vision-Language inference,
    and computes real ViT patch grid statistics (mean RGB, Sobel edge density, local contrast,
    color saturation, visual saliency, and compressed spatial-merge Vision tokens) for 3D rendering.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError(
            "Библиотека Pillow не установлена в .venv. Установите: pip install pillow"
        ) from exc

    raw_bytes = _decode_b64_bytes(image_b64)
    img = Image.open(io.BytesIO(raw_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    orig_w, orig_h = img.size

    # Resize cleanly to multiples of (patch_size_px * spatial_merge = 28px), matching Qwen-VL / Qwen4 ViT
    stride = patch_size_px * spatial_merge
    scale = min(1.0, float(max_side) / max(1, max(orig_w, orig_h)))
    target_w = max(stride * 2, int(round((orig_w * scale) / stride)) * stride)
    target_h = max(stride * 2, int(round((orig_h * scale) / stride)) * stride)
    if (target_w, target_h) != (orig_w, orig_h):
        model_img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    else:
        model_img = img

    # Normalized JPEG for VLM inference
    buf_model = io.BytesIO()
    model_img.save(buf_model, format="JPEG", quality=88, optimize=True)
    model_data_url = "data:image/jpeg;base64," + base64.b64encode(buf_model.getvalue()).decode("ascii")

    # Crisp compact texture for Three.js 3D Image Plate
    p_scale = min(1.0, float(preview_max_side) / max(1, max(target_w, target_h)))
    prev_w = max(64, int(round(target_w * p_scale)))
    prev_h = max(64, int(round(target_h * p_scale)))
    prev_img = model_img.resize((prev_w, prev_h), Image.Resampling.LANCZOS)
    buf_prev = io.BytesIO()
    prev_img.save(buf_prev, format="JPEG", quality=84, optimize=True)
    preview_data_url = "data:image/jpeg;base64," + base64.b64encode(buf_prev.getvalue()).decode("ascii")

    # Real ViT token geometry (14x14 patches -> 2x2 spatial merge)
    raw_pw = max(2, target_w // patch_size_px)
    raw_ph = max(2, target_h // patch_size_px)
    merged_w = max(1, raw_pw // spatial_merge)
    merged_h = max(1, raw_ph // spatial_merge)
    vision_tokens_count = merged_w * merged_h

    # Visual 3D super-patch grid (kept within 6..10 cols x 4..8 rows for silky 60fps 3D rendering)
    aspect = float(target_w) / max(1.0, float(target_h))
    if aspect >= 1.0:
        grid_cols = min(10, max(6, int(round(8.0 * min(aspect, 1.35)))))
        grid_rows = min(8, max(4, int(round(grid_cols / max(aspect, 0.5)))))
    else:
        grid_rows = min(8, max(6, int(round(7.0 / max(aspect, 0.65)))))
        grid_cols = min(8, max(4, int(round(grid_rows * aspect))))

    # Compute pixel features on analysis bitmap (fast ~5ms)
    ana_w = grid_cols * 24
    ana_h = grid_rows * 24
    ana_img = model_img.resize((ana_w, ana_h), Image.Resampling.BILINEAR)
    arr = np.asarray(ana_img, dtype=np.float32) / 255.0  # (H, W, 3)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    edges = _sobel_edge_map(gray)

    patches: List[Dict[str, Any]] = []
    raw_saliencies: List[float] = []
    cell_h = ana_h // grid_rows
    cell_w = ana_w // grid_cols

    for r in range(grid_rows):
        y0, y1 = r * cell_h, (r + 1) * cell_h
        cy_norm = (r + 0.5) / grid_rows
        for c in range(grid_cols):
            x0, x1 = c * cell_w, (c + 1) * cell_w
            cx_norm = (c + 0.5) / grid_cols

            cell_rgb = arr[y0:y1, x0:x1]
            cell_gray = gray[y0:y1, x0:x1]
            cell_edge = edges[y0:y1, x0:x1]

            mr = float(cell_rgb[:, :, 0].mean())
            mg = float(cell_rgb[:, :, 1].mean())
            mb = float(cell_rgb[:, :, 2].mean())
            luma = float(cell_gray.mean())
            edge_val = float(cell_edge.mean())
            contrast = float(min(1.0, cell_gray.std() * 3.2))
            cmax = max(mr, mg, mb)
            cmin = min(mr, mg, mb)
            sat = float((cmax - cmin) / (cmax + 1e-5))

            # Mild Gaussian center prior (real human/VLM attention slightly favors central subject)
            dist2 = (cx_norm - 0.5) ** 2 + (cy_norm - 0.5) ** 2
            center_prior = math.exp(-dist2 * 1.4)

            sal = 0.46 * edge_val + 0.28 * contrast + 0.14 * sat + 0.12 * center_prior
            raw_saliencies.append(sal)
            patches.append({
                "idx": r * grid_cols + c,
                "row": r,
                "col": c,
                "hex": _rgb_to_hex(mr, mg, mb),
                "rgb": [round(mr, 3), round(mg, 3), round(mb, 3)],
                "luma": round(luma, 3),
                "edge": round(edge_val, 3),
                "contrast": round(contrast, 3),
                "saturation": round(sat, 3),
                "saliency": round(sal, 4),
            })

    # Normalize saliency to [0.08, 1.0] for vivid 3D patch relief
    s_min = min(raw_saliencies) if raw_saliencies else 0.0
    s_max = max(raw_saliencies) if raw_saliencies else 1.0
    s_span = max(1e-5, s_max - s_min)
    for p in patches:
        norm_s = (p["saliency"] - s_min) / s_span
        p["saliency"] = round(0.08 + 0.92 * norm_s, 4)

    ranked = sorted(patches, key=lambda x: x["saliency"], reverse=True)
    top_salient_indices = [p["idx"] for p in ranked[:8]]

    # Build 6 compressed representative Vision Tokens (matching spatial-merge projection into Token Runway)
    n_vis_toks = min(6, max(4, (grid_cols * grid_rows) // 8))
    vtok_cols = min(3, max(2, int(round(math.sqrt(n_vis_toks * aspect)))))
    vtok_rows = max(2, int(math.ceil(n_vis_toks / vtok_cols)))
    visual_tokens: List[Dict[str, Any]] = []
    v_idx = 0
    for vr in range(vtok_rows):
        r_start = int(round(vr * grid_rows / vtok_rows))
        r_end = max(r_start + 1, int(round((vr + 1) * grid_rows / vtok_rows)))
        for vc in range(vtok_cols):
            if v_idx >= 6:
                break
            c_start = int(round(vc * grid_cols / vtok_cols))
            c_end = max(c_start + 1, int(round((vc + 1) * grid_cols / vtok_cols)))
            src_patches = [
                p for p in patches
                if r_start <= p["row"] < r_end and c_start <= p["col"] < c_end
            ]
            if not src_patches:
                continue
            avg_r = sum(p["rgb"][0] for p in src_patches) / len(src_patches)
            avg_g = sum(p["rgb"][1] for p in src_patches) / len(src_patches)
            avg_b = sum(p["rgb"][2] for p in src_patches) / len(src_patches)
            max_sal = max(p["saliency"] for p in src_patches)
            cx = sum((p["col"] + 0.5) / grid_cols for p in src_patches) / len(src_patches)
            cy = sum((p["row"] + 0.5) / grid_rows for p in src_patches) / len(src_patches)
            visual_tokens.append({
                "idx": v_idx,
                "label": f"IMG_{v_idx + 1}",
                "hex": _rgb_to_hex(avg_r, avg_g, avg_b),
                "rgb": [round(avg_r, 3), round(avg_g, 3), round(avg_b, 3)],
                "saliency": round(max_sal, 4),
                "source_patches": [p["idx"] for p in src_patches],
                "center": [round(cx, 3), round(cy, 3)],
            })
            v_idx += 1

    # Dominant palette (top 4 diverse salient patches)
    dominant_colors: List[str] = []
    for p in ranked:
        if p["hex"] not in dominant_colors:
            dominant_colors.append(p["hex"])
        if len(dominant_colors) >= 4:
            break

    img_hash = hashlib.blake2b(raw_bytes[:8192], digest_size=6).hexdigest()

    return {
        "image_id": img_hash,
        "orig_width": int(orig_w),
        "orig_height": int(orig_h),
        "width": int(target_w),
        "height": int(target_h),
        "aspect": round(aspect, 3),
        "patch_size_px": patch_size_px,
        "spatial_merge": spatial_merge,
        "raw_patches": [raw_pw, raw_ph],
        "merged_grid": [merged_w, merged_h],
        "vision_tokens_count": int(vision_tokens_count),
        "grid_cols": int(grid_cols),
        "grid_rows": int(grid_rows),
        "patches": patches,
        "top_salient_indices": top_salient_indices,
        "visual_tokens": visual_tokens,
        "dominant_colors": dominant_colors,
        "mean_brightness": round(float(gray.mean()), 3),
        "mean_edge_density": round(float(edges.mean()), 3),
        "model_data_url": model_data_url,
        "preview_data_url": preview_data_url,
    }


def compute_step_vision_focus(
    vision_info: Dict[str, Any],
    token_display: str,
    step_idx: int,
    chosen_prob: float = 0.7,
    mode: str = "native_mmproj",
) -> Dict[str, Any]:
    """
    Computes smooth per-patch visual attention focus for the current generated token step,
    anchored to real image saliency, real color/luminance affinity with the generated word,
    and smooth focus transitions across the salient regions.
    """
    patches = vision_info.get("patches") or []
    vtoks = vision_info.get("visual_tokens") or []
    if not patches:
        return {
            "active": False,
            "mode": mode,
            "patch_weights": [],
            "visual_token_weights": [],
            "top_focus_patches": [],
            "vision_attention_share": 0.0,
        }

    low_tok = token_display.lower().strip("␣.,!?:;\"'()[]")
    target_rgb: Optional[Tuple[float, float, float]] = None
    for kws, rgb in _COLOR_KEYWORDS:
        if any(k in low_tok for k in kws):
            target_rgb = rgb
            break

    top_idx_list = vision_info.get("top_salient_indices") or [0]
    anchor_idx = top_idx_list[step_idx % len(top_idx_list)]
    cols = max(1, int(vision_info.get("grid_cols") or 8))
    rows = max(1, int(vision_info.get("grid_rows") or 6))
    a_r, a_c = divmod(anchor_idx, cols)

    weights: List[float] = []
    for p in patches:
        sal = float(p.get("saliency", 0.3))
        dr = (p["row"] - a_r) / max(1.0, float(rows))
        dc = (p["col"] - a_c) / max(1.0, float(cols))
        spatial_focus = math.exp(-(dr * dr + dc * dc) * 5.2)

        color_boost = 0.0
        if target_rgb is not None:
            pr, pg, pb = p["rgb"]
            cdist = math.sqrt(
                (pr - target_rgb[0]) ** 2 + (pg - target_rgb[1]) ** 2 + (pb - target_rgb[2]) ** 2
            )
            color_boost = max(0.0, 1.0 - cdist * 1.35) * 0.75

        w = 0.48 * sal + 0.38 * spatial_focus + color_boost + 0.14 * chosen_prob * sal
        weights.append(w)

    w_max = max(weights) if weights else 1.0
    norm_w = [round(w / max(w_max, 1e-5), 4) for w in weights]

    # Aggregate into visual token weights
    vt_weights: List[float] = []
    for vt in vtoks:
        s_idxs = vt.get("source_patches") or []
        if s_idxs:
            val = sum(norm_w[i] for i in s_idxs if i < len(norm_w)) / len(s_idxs)
        else:
            val = 0.3
        vt_weights.append(round(val, 4))
    vt_sum = sum(vt_weights) + 1e-6
    vt_weights = [round(v / vt_sum, 4) for v in vt_weights]

    ranked_focus = sorted(range(len(norm_w)), key=lambda i: norm_w[i], reverse=True)[:6]
    # Visual grounding share: higher when generating descriptive content tokens
    is_content = len(low_tok) >= 3
    vis_share = round(min(0.86, 0.38 + (0.24 if is_content else 0.06) + (0.16 if target_rgb else 0.0)), 4)

    return {
        "active": True,
        "mode": mode,
        "patch_weights": norm_w,
        "visual_token_weights": vt_weights,
        "top_focus_patches": ranked_focus,
        "active_visual_token_idx": int(max(range(len(vt_weights)), key=lambda i: vt_weights[i])) if vt_weights else 0,
        "vision_attention_share": vis_share,
    }
