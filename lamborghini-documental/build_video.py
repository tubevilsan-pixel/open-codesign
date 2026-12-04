#!/usr/bin/env python3
"""
Renders the 1080x1920 (9:16), 30fps, 60.000-second Lamborghini vertical mini-documentary
and muxes it with the mastered stereo audio track into a high-bitrate MP4 deliverable.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DOC_DIR = Path(__file__).resolve().parent
IMG_DIR = DOC_DIR / "assets" / "images"
AUDIO_MIX_WAV = DOC_DIR / "assets" / "audio" / "final_mix.wav"
AUDIO_MIX_MP3 = DOC_DIR / "assets" / "audio" / "final_mix.mp3"
AUDIO_MIX = AUDIO_MIX_WAV if AUDIO_MIX_WAV.exists() else AUDIO_MIX_MP3
TIMELINE_JSON = DOC_DIR / "timeline.json"
FONT_DIR = ROOT / ".cache" / "fonts"
PREVIEW_DIR = ROOT / ".cache" / "previews"
OUTPUT_MP4 = DOC_DIR / "lamborghini_historia_9x16.mp4"

W = 1080
H = 1920
FPS = 30
TOTAL_SECONDS = 60.0
TOTAL_FRAMES = int(FPS * TOTAL_SECONDS)  # 1800 frames exact

# Main photo viewport: upper/central third, full width (1080px)
PHOTO_Y = 270
PHOTO_H = 725  # y = 270 .. 995 (centered at y=632, spanning upper/central third)

# Lamborghini palette
COLOR_BLACK = (6, 6, 9)
COLOR_WHITE = (255, 255, 255)
COLOR_AMBER = (255, 176, 0)     # Lamborghini Giallo / Arancio warm gold-orange
COLOR_GRAY = (202, 207, 216)    # Clean light gray subtitle
COLOR_MUTED = (156, 163, 175)   # Muted footer gray

SCENES_SPEC = [
    {
        "scene": 1,
        "image": "scene1.png",
        "label": "UN DOCUMENTAL CORTO",
        "title_lines": ["EL TRACTORISTA QUE", "HUMILLÓ A FERRARI"],
        "title_size": 52,
        "subtitle": "La historia de Lamborghini",
        "kb": {"z0": 1.005, "z1": 1.090, "cx0": 0.49, "cy0": 0.49, "cx1": 0.54, "cy1": 0.46},
        "bg_bright": 0.42,
    },
    {
        "scene": 2,
        "image": "scene2.png",
        "label": "1963 · SANT'AGATA BOLOGNESE",
        "title_lines": ["NACE UN RIVAL"],
        "title_size": 64,
        "subtitle": "Del tractor al superdeportivo",
        "kb": {"z0": 1.090, "z1": 1.005, "cx0": 0.46, "cy0": 0.53, "cx1": 0.53, "cy1": 0.49},
        "bg_bright": 0.40,
    },
    {
        "scene": 3,
        "image": "scene3.png",
        "label": "1966",
        "title_lines": ["MIURA"],
        "title_size": 82,
        "subtitle": "V12 central: nace el superdeportivo moderno",
        "kb": {"z0": 1.005, "z1": 1.095, "cx0": 0.50, "cy0": 0.51, "cx1": 0.53, "cy1": 0.54},
        "bg_bright": 0.38,
    },
    {
        "scene": 4,
        "image": "scene4.png",
        "label": "1974",
        "title_lines": ["COUNTACH"],
        "title_size": 78,
        "subtitle": "El póster de toda una generación",
        "kb": {"z0": 1.005, "z1": 1.078, "cx0": 0.49, "cy0": 0.50, "cx1": 0.51, "cy1": 0.48},
        "bg_bright": 0.40,
    },
    {
        "scene": 5,
        "image": "scene5.png",
        "label": "DÉCADAS DE CAMBIOS",
        "title_lines": ["EL TORO NO SE RINDE"],
        "title_size": 58,
        "subtitle": "Crisis, nuevos dueños y renacimiento",
        "kb": {"z0": 1.080, "z1": 1.005, "cx0": 0.52, "cy0": 0.52, "cx1": 0.49, "cy1": 0.50},
        "bg_bright": 0.42,
    },
    {
        "scene": 6,
        "image": "scene6.png",
        "label": "HOY",
        "title_lines": ["REVUELTO"],
        "title_size": 80,
        "subtitle": "V12 híbrido · más de 1,000 CV",
        "kb": {"z0": 1.005, "z1": 1.095, "cx0": 0.51, "cy0": 0.51, "cx1": 0.54, "cy1": 0.55},
        "bg_bright": 0.38,
    },
    {
        "scene": 7,
        "image": "scene6.png",
        "alt_bg_image": "scene7.png",
        "end_screen": True,
        "headline_lines": ["¿MIURA, COUNTACH", "O REVUELTO?"],
        "cta": "Cuéntamelo en los comentarios",
        "footer": ("Tube9", " · ", "@tube9-99"),
        "kb": {"z0": 1.005, "z1": 1.080, "cx0": 0.50, "cy0": 0.52, "cx1": 0.50, "cy1": 0.50},
        "bg_bright": 0.44,
    },
]


def load_font(weight: str, size: int) -> ImageFont.FreeTypeFont:
    font_path = FONT_DIR / f"Montserrat-{weight}.ttf"
    return ImageFont.truetype(str(font_path), size)


def measure_tracked_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    tracking: float = 0.0,
) -> tuple[float, float]:
    if not text:
        return 0.0, 0.0
    total_w = 0.0
    max_h = 0.0
    for i, ch in enumerate(text):
        bbox = draw.textbbox((0, 0), ch, font=font)
        adv = draw.textlength(ch, font=font)
        total_w += adv + (tracking if i < len(text) - 1 else 0.0)
        max_h = max(max_h, float(bbox[3] - bbox[1]))
    return total_w, max_h


def draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int, int],
    tracking: float = 0.0,
    shadow_alpha: int = 150,
) -> None:
    total_w, _ = measure_tracked_text(draw, text, font, tracking)
    x = center_x - total_w * 0.5

    if shadow_alpha > 0:
        sh_fill = (0, 0, 0, shadow_alpha)
        sx = x
        for ch in text:
            draw.text((sx, y + 3), ch, font=font, fill=sh_fill)
            sx += draw.textlength(ch, font=font) + tracking

    cx = x
    for ch in text:
        draw.text((cx, y), ch, font=font, fill=fill)
        cx += draw.textlength(ch, font=font) + tracking


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def build_static_masks() -> dict[str, Image.Image]:
    """Precompute reusable alpha masks and dark gradient overlays for fast rendering."""
    # 1. Main photo vertical edge mask (feathers top 14px and bottom 42px for seamless cinema integration)
    y_arr = np.ones((PHOTO_H, W), dtype=np.float32)
    top_f = 14
    bot_f = 44
    y_arr[:top_f, :] = np.linspace(0.0, 1.0, top_f, dtype=np.float32)[:, None]
    y_arr[-bot_f:, :] = np.linspace(1.0, 0.0, bot_f, dtype=np.float32)[:, None]
    photo_mask = Image.fromarray((y_arr * 255.0).astype(np.uint8), mode="L")

    # 2. Full-frame cinema vignette + lower dark gradient overlay (1080x1920 RGBA)
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]

    # Top atmospheric darkening (y = 0 .. 270) so blurred header is clearly visible yet moody
    top_grad = np.clip((260.0 - yy) / 260.0, 0.0, 1.0) ** 1.5 * 0.32

    # Lower dark gradient band ("Franja oscura degradada abajo"):
    # Starts gently at y=920, reaches rich cinema black across the text block (y=1280..1920)
    t_low = np.clip((yy - 920.0) / (1310.0 - 920.0), 0.0, 1.0)
    low_smooth = t_low * t_low * (3.0 - 2.0 * t_low)
    tail_extra = np.clip((yy - 1310.0) / (1920.0 - 1310.0), 0.0, 1.0) * 0.11
    low_grad = np.clip(low_smooth * 0.84 + tail_extra, 0.0, 0.95)

    # Subtle horizontal side vignette outside main photo area
    nx = (xx - W * 0.5) / (W * 0.5)
    ny = (yy - H * 0.5) / (H * 0.5)
    rad = np.clip((nx * nx * 0.45 + ny * ny * 0.35) - 0.22, 0.0, 1.0) * 0.16
    in_photo = ((yy >= PHOTO_Y + 14) & (yy <= PHOTO_Y + PHOTO_H - 44)).astype(np.float32)
    combined_alpha = np.maximum(top_grad * (1.0 - in_photo), low_grad)
    combined_alpha = np.clip(combined_alpha + rad * (1.0 - 0.85 * in_photo), 0.0, 0.96)

    grad_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    grad_rgba[..., 0] = COLOR_BLACK[0]
    grad_rgba[..., 1] = COLOR_BLACK[1]
    grad_rgba[..., 2] = COLOR_BLACK[2]
    grad_rgba[..., 3] = (combined_alpha * 255.0).astype(np.uint8)
    lower_overlay = Image.fromarray(grad_rgba, mode="RGBA")

    # 3. End-screen radial dark vignette (black screen with visible warm blurred supercar background)
    rad_end = np.clip(0.56 + 0.36 * (nx * nx * 0.65 + ny * ny * 0.80), 0.56, 0.93)
    end_rgba = np.zeros((H, W, 4), dtype=np.uint8)
    end_rgba[..., 0] = 4
    end_rgba[..., 1] = 4
    end_rgba[..., 2] = 6
    end_rgba[..., 3] = (rad_end * 255.0).astype(np.uint8)
    end_overlay = Image.fromarray(end_rgba, mode="RGBA")

    return {
        "photo_mask": photo_mask,
        "lower_overlay": lower_overlay,
        "end_overlay": end_overlay,
    }


class SceneAssets:
    """Preloaded high-res image + pre-blurred darkened background per scene."""

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        src = Image.open(IMG_DIR / spec["image"]).convert("RGB")
        # Upscale 1.5x once with Lanczos so sub-pixel BICUBIC Ken Burns stays ultra-sharp
        self.src = src.resize((int(src.width * 1.5), int(src.height * 1.5)), Image.Resampling.LANCZOS)

        # Build oversized blurred & darkened background (1240 x 2160) so background also drifts gently!
        bg_w, bg_h = 1240, 2160
        src_aspect = src.width / src.height
        bg_aspect = bg_w / bg_h
        if src_aspect > bg_aspect:
            tmp_h = bg_h
            tmp_w = int(round(bg_h * src_aspect))
        else:
            tmp_w = bg_w
            tmp_h = int(round(bg_w / src_aspect))
        bg_cov = src.resize((tmp_w, tmp_h), Image.Resampling.BILINEAR)
        x_off = (tmp_w - bg_w) // 2
        y_off = (tmp_h - bg_h) // 2
        bg_crop = bg_cov.crop((x_off, y_off, x_off + bg_w, y_off + bg_h))

        blur_r = 46 if spec.get("end_screen") else 40
        bg_blur = bg_crop.filter(ImageFilter.GaussianBlur(radius=blur_r))
        bg_dark = ImageEnhance.Brightness(bg_blur).enhance(spec["bg_bright"])
        if spec.get("end_screen") and spec.get("alt_bg_image"):
            alt = Image.open(IMG_DIR / spec["alt_bg_image"]).convert("RGB").resize((bg_w, bg_h), Image.Resampling.BILINEAR)
            alt_blur = alt.filter(ImageFilter.GaussianBlur(radius=30))
            bg_dark = Image.blend(bg_dark, alt_blur, 0.35)
        elif not spec.get("end_screen") and spec["scene"] != 1:
            bg_dark = ImageEnhance.Color(bg_dark).enhance(0.94)
        self.bg_large = bg_dark


def crop_ken_burns(src: Image.Image, out_w: int, out_h: int, kb: dict, u: float) -> Image.Image:
    """Smooth sub-pixel floating-point Ken Burns zoom and pan."""
    s = smoothstep(u)
    zoom = kb["z0"] + (kb["z1"] - kb["z0"]) * s
    cx = kb["cx0"] + (kb["cx1"] - kb["cx0"]) * s
    cy = kb["cy0"] + (kb["cy1"] - kb["cy0"]) * s

    sw, sh = float(src.width), float(src.height)
    target_aspect = out_w / out_h
    src_aspect = sw / sh

    if src_aspect > target_aspect:
        base_h = sh
        base_w = sh * target_aspect
    else:
        base_w = sw
        base_h = sw / target_aspect

    win_w = base_w / zoom
    win_h = base_h / zoom

    # Clamp center so window never leaves image bounds
    min_cx = (win_w * 0.5) / sw
    max_cx = 1.0 - min_cx
    min_cy = (win_h * 0.5) / sh
    max_cy = 1.0 - min_cy
    cx_c = max(min_cx, min(max_cx, cx))
    cy_c = max(min_cy, min(max_cy, cy))

    x0 = cx_c * sw - win_w * 0.5
    y0 = cy_c * sh - win_h * 0.5
    x1 = x0 + win_w
    y1 = y0 + win_h

    return src.transform(
        (out_w, out_h),
        Image.Transform.EXTENT,
        data=(x0, y0, x1, y1),
        resample=Image.Resampling.BICUBIC,
    )


def render_scene_frame(
    assets: SceneAssets,
    masks: dict[str, Image.Image],
    fonts: dict[tuple[str, int], ImageFont.FreeTypeFont],
    u_motion: float,
    t_in_scene: float,
) -> Image.Image:
    """Render a single 1080x1920 RGB frame for a given scene."""
    spec = assets.spec

    # 1. Background layer (subtle ambient drift from bg_large 1240x2160 -> 1080x1920)
    s_bg = smoothstep(u_motion)
    bx0 = (assets.bg_large.width - W) * (0.35 + 0.30 * s_bg)
    by0 = (assets.bg_large.height - H) * (0.40 + 0.20 * s_bg)
    bg_frame = assets.bg_large.transform(
        (W, H),
        Image.Transform.EXTENT,
        data=(bx0, by0, bx0 + W, by0 + H),
        resample=Image.Resampling.BILINEAR,
    ).convert("RGBA")

    # Gentle kinetic text entrance over first 0.55s of scene
    enter_p = ease_out_cubic(min(1.0, max(0.0, t_in_scene / 0.55)))
    txt_alpha = int(round(255 * enter_p))
    y_slide = (1.0 - enter_p) * 14.0

    if spec.get("end_screen"):
        # Scene 7: Black final screen with blurred photo in background
        canvas = Image.alpha_composite(bg_frame, masks["end_overlay"])
        txt_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(txt_layer)

        # Accent bar in Lamborghini gold-amber
        bar_y = int(round(760 + y_slide))
        draw.rounded_rectangle(
            (W // 2 - 30, bar_y, W // 2 + 30, bar_y + 4),
            radius=2,
            fill=(*COLOR_AMBER, txt_alpha),
        )

        # Big headline: "¿MIURA, COUNTACH / O REVUELTO?"
        f_head = fonts[("ExtraBold", 66)]
        hy = 805.0 + y_slide
        for line in spec["headline_lines"]:
            draw_tracked_centered(
                draw,
                W * 0.5,
                hy,
                line,
                f_head,
                (*COLOR_WHITE, txt_alpha),
                tracking=2.0,
                shadow_alpha=int(180 * enter_p),
            )
            hy += 84.0

        # Subtitle CTA: "Cuéntamelo en los comentarios"
        f_cta = fonts[("Medium", 36)]
        draw_tracked_centered(
            draw,
            W * 0.5,
            hy + 28.0,
            spec["cta"],
            f_cta,
            (*COLOR_GRAY, txt_alpha),
            tracking=0.5,
            shadow_alpha=int(150 * enter_p),
        )

        # Small footer: "Tube9 · @tube9-99"
        f_foot_b = fonts[("SemiBold", 27)]
        f_foot_m = fonts[("Medium", 27)]
        p1, p2, p3 = spec["footer"]
        w1 = draw.textlength(p1, font=f_foot_b)
        w2 = draw.textlength(p2, font=f_foot_b)
        w3 = draw.textlength(p3, font=f_foot_m)
        tot_fw = w1 + w2 + w3
        fx = (W - tot_fw) * 0.5
        fy = 1690.0
        draw.text((fx, fy), p1, font=f_foot_b, fill=(*COLOR_WHITE, txt_alpha))
        draw.text((fx + w1, fy), p2, font=f_foot_b, fill=(*COLOR_AMBER, txt_alpha))
        draw.text((fx + w1 + w2, fy), p3, font=f_foot_m, fill=(*COLOR_MUTED, txt_alpha))

        canvas = Image.alpha_composite(canvas, txt_layer)
        return canvas.convert("RGB")

    # Scenes 1-6: Crisp full-width Ken Burns main photo in upper/central third
    main_photo = crop_ken_burns(assets.src, W, PHOTO_H, spec["kb"], u_motion)
    bg_frame.paste(main_photo.convert("RGBA"), (0, PHOTO_Y), masks["photo_mask"])

    # Apply lower dark gradient band & subtle top vignette
    canvas = Image.alpha_composite(bg_frame, masks["lower_overlay"])

    # Typography layer
    txt_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(txt_layer)

    # Subtle top edge hairline for editorial definition
    draw.line([(0, PHOTO_Y + 12), (W, PHOTO_Y + 12)], fill=(255, 255, 255, 22), width=1)

    f_label = fonts[("Bold", 27)]
    f_title = fonts[("ExtraBold", spec["title_size"])]
    f_sub = fonts[("Medium", 32)]

    n_tlines = len(spec["title_lines"])
    title_line_h = spec["title_size"] * 1.18
    title_block_h = n_tlines * title_line_h

    # Vertically anchor the 3-line centered typography stack cleanly in the lower dark band
    stack_center_y = 1385.0
    total_stack_h = 54.0 + title_block_h + 20.0 + 36.0
    cur_y = stack_center_y - total_stack_h * 0.5 + y_slide

    # Small Lamborghini amber accent bar above label
    bar_y = int(round(cur_y - 26.0))
    draw.rounded_rectangle(
        (W // 2 - 24, bar_y, W // 2 + 24, bar_y + 3),
        radius=1,
        fill=(*COLOR_AMBER, txt_alpha),
    )

    # (1) Small label in Lamborghini yellow/orange (year or place)
    draw_tracked_centered(
        draw,
        W * 0.5,
        cur_y,
        spec["label"],
        f_label,
        (*COLOR_AMBER, txt_alpha),
        tracking=3.8,
        shadow_alpha=int(150 * enter_p),
    )
    cur_y += 54.0

    # (2) Bold uppercase white title (1 or 2 balanced lines)
    title_tracking = 2.5 if spec["title_size"] >= 70 else 1.5
    for tline in spec["title_lines"]:
        draw_tracked_centered(
            draw,
            W * 0.5,
            cur_y,
            tline,
            f_title,
            (*COLOR_WHITE, txt_alpha),
            tracking=title_tracking,
            shadow_alpha=int(180 * enter_p),
        )
        cur_y += title_line_h

    cur_y += 20.0

    # (3) Small light-gray subtitle
    draw_tracked_centered(
        draw,
        W * 0.5,
        cur_y,
        spec["subtitle"],
        f_sub,
        (*COLOR_GRAY, txt_alpha),
        tracking=0.4,
        shadow_alpha=int(150 * enter_p),
    )

    canvas = Image.alpha_composite(canvas, txt_layer)
    return canvas.convert("RGB")


def prepare_resources() -> tuple[list[dict], list[SceneAssets], dict, dict]:
    timeline = json.loads(TIMELINE_JSON.read_text(encoding="utf-8"))
    assets_list = [SceneAssets(spec) for spec in SCENES_SPEC]
    masks = build_static_masks()

    needed_fonts = {
        ("Bold", 27),
        ("Medium", 32),
        ("Medium", 36),
        ("Medium", 27),
        ("SemiBold", 27),
        ("ExtraBold", 66),
    }
    for s in SCENES_SPEC:
        if "title_size" in s:
            needed_fonts.add(("ExtraBold", s["title_size"]))
    fonts = {k: load_font(k[0], k[1]) for k in needed_fonts}
    return timeline, assets_list, masks, fonts


def render_frame_at_time(
    t: float,
    timeline: list[dict],
    assets_list: list[SceneAssets],
    masks: dict,
    fonts: dict,
    fade_half: float = 0.30,
) -> Image.Image:
    """
    Compute the exact composited 1080x1920 RGB frame at timestamp `t` (seconds),
    including continuous Ken Burns motion through smooth cross-dissolve transitions
    plus global fade-in from black and fade-out to black.
    """
    # Find active scene index
    sc_idx = len(timeline) - 1
    for i, item in enumerate(timeline):
        if t < item["end"] or i == len(timeline) - 1:
            sc_idx = i
            break

    def eval_scene(idx: int, time_s: float) -> Image.Image:
        item = timeline[idx]
        # Extend motion window across crossfade half-widths so zoom never freezes during dissolve
        m_start = item["start"] - (fade_half if idx > 0 else 0.0)
        m_end = item["end"] + (fade_half if idx < len(timeline) - 1 else 0.0)
        u = (time_s - m_start) / max(0.01, (m_end - m_start))
        t_rel = max(0.0, time_s - (item["start"] - (fade_half if idx > 0 else 0.0)))
        return render_scene_frame(assets_list[idx], masks, fonts, u, t_rel)

    cur_item = timeline[sc_idx]

    # Check if inside crossfade from previous scene [start - fade_half, start + fade_half]
    if sc_idx > 0 and (t - cur_item["start"]) < fade_half:
        alpha = smoothstep((t - (cur_item["start"] - fade_half)) / (2.0 * fade_half))
        img_prev = eval_scene(sc_idx - 1, t)
        img_curr = eval_scene(sc_idx, t)
        frame = Image.blend(img_prev, img_curr, alpha)
    elif sc_idx < len(timeline) - 1 and (cur_item["end"] - t) < fade_half:
        alpha = smoothstep((t - (cur_item["end"] - fade_half)) / (2.0 * fade_half))
        img_curr = eval_scene(sc_idx, t)
        img_next = eval_scene(sc_idx + 1, t)
        frame = Image.blend(img_curr, img_next, alpha)
    else:
        frame = eval_scene(sc_idx, t)

    # Smooth global fade-in (0.0 -> 0.60s) and fade-out (59.40 -> 60.00s)
    if t < 0.60:
        g_alpha = smoothstep(t / 0.60)
        black = Image.new("RGB", (W, H), (0, 0, 0))
        frame = Image.blend(black, frame, g_alpha)
    elif t > (TOTAL_SECONDS - 0.60):
        g_alpha = smoothstep((TOTAL_SECONDS - t) / 0.60)
        black = Image.new("RGB", (W, H), (0, 0, 0))
        frame = Image.blend(black, frame, g_alpha)

    return frame


def run_preview() -> None:
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    timeline, assets_list, masks, fonts = prepare_resources()
    for item in timeline:
        sc = item["scene"]
        mid_t = 0.5 * (item["start"] + item["end"])
        img = render_frame_at_time(mid_t, timeline, assets_list, masks, fonts)
        out_p = PREVIEW_DIR / f"preview_scene{sc}.png"
        img.save(out_p, format="PNG")
        print(f"Saved {out_p} (t={mid_t:.2f}s)")


def run_full_encode() -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    timeline, assets_list, masks, fonts = prepare_resources()

    cmd = [
        ffmpeg,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}",
        "-r", str(FPS),
        "-i", "-",
        "-i", str(AUDIO_MIX),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-profile:v", "high",
        "-level", "4.2",
        "-c:a", "aac",
        "-b:a", "192k",
        "-ar", "48000",
        "-ac", "2",
        "-movflags", "+faststart",
        "-t", f"{TOTAL_SECONDS:.3f}",
        str(OUTPUT_MP4),
    ]

    print(f"Encoding {TOTAL_FRAMES} frames ({W}x{H} @ {FPS}fps) -> {OUTPUT_MP4} ...")
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    for f_idx in range(TOTAL_FRAMES):
        t = (f_idx + 0.5) / FPS
        frame = render_frame_at_time(t, timeline, assets_list, masks, fonts)
        proc.stdin.write(frame.tobytes())
        if (f_idx + 1) % 300 == 0 or f_idx == TOTAL_FRAMES - 1:
            pct = 100.0 * (f_idx + 1) / TOTAL_FRAMES
            print(f"  Rendered {f_idx + 1}/{TOTAL_FRAMES} frames ({pct:.0f}%)", flush=True)

    proc.stdin.close()
    stderr_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        print(stderr_out, file=sys.stderr)
        raise RuntimeError(f"FFmpeg exited with code {rc}")
    print("Done! Saved:", OUTPUT_MP4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true", help="Render 1 preview PNG per scene")
    args = parser.parse_args()
    if args.preview:
        run_preview()
    else:
        run_full_encode()


if __name__ == "__main__":
    main()
