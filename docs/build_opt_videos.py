"""Build crisp, publication-grade Optimization Process MP4 loops from real training checkpoints."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def build_opt_video(
    run_dir: Path,
    out_mp4: Path,
    label_a: str,
    label_b: str,
    fps: int = 30,
) -> None:
    frames_dir = run_dir / "frames"
    pngs = sorted(frames_dir.glob("*.png"))
    if not pngs:
        raise FileNotFoundError(f"No frames in {frames_dir}")

    steps = [int(p.stem) for p in pngs]
    max_step = steps[-1]
    raw_imgs = [Image.open(p).convert("RGB") for p in pngs]

    # Output frame geometry: 1040 x 600 (crisp 16:9-ish 2-panel card on pure white)
    W, H = 1040, 600
    top_bar = 54
    bot_bar = 44
    panel_h = H - top_bar - bot_bar  # 502
    panel_w = 1004  # fits 2x 500px squares cleanly

    font_title = load_font(19, bold=True)
    font_sub = load_font(16, bold=False)
    font_step = load_font(16, bold=True)

    # Pre-resize all checkpoint PNGs cleanly to (panel_w, panel_h)
    resized = [im.resize((panel_w, panel_h), Image.Resampling.LANCZOS) for im in raw_imgs]
    arrays = [np.asarray(im, dtype=np.float32) for im in resized]

    def render_frame(arr: np.ndarray, step_val: int) -> Image.Image:
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        # Paste 2-panel checkpoint image centered
        x0 = (W - panel_w) // 2
        y0 = top_bar
        img_cur = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        canvas.paste(img_cur, (x0, y0))

        # Top labels aligned over left (Thin A) and right (Bold B) panels
        left_cx = x0 + panel_w // 4
        right_cx = x0 + (3 * panel_w) // 4
        draw.text((left_cx, 18), f"Thin · {label_a}", fill=(30, 95, 168), font=font_title, anchor="mt")
        draw.text((right_cx, 18), f"Bold · {label_b}", fill=(27, 122, 90), font=font_title, anchor="mt")

        # Bottom progress bar + step counter
        bar_x0, bar_x1 = x0 + 4, x0 + panel_w - 175
        bar_y = H - 22
        frac = min(1.0, max(0.0, step_val / max(max_step, 1)))
        draw.rounded_rectangle([bar_x0, bar_y - 3, bar_x1, bar_y + 3], radius=3, fill=(230, 228, 221))
        fill_x = int(bar_x0 + frac * (bar_x1 - bar_x0))
        if fill_x > bar_x0 + 2:
            draw.rounded_rectangle([bar_x0, bar_y - 3, fill_x, bar_y + 3], radius=3, fill=(20, 20, 19))
        draw.text(
            (x0 + panel_w - 4, bar_y),
            f"Step {step_val:4d} / {max_step}",
            fill=(82, 82, 78),
            font=font_step,
            anchor="rm",
        )
        return canvas

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        idx = 0
        # Hold initial frame (Step 0) for 0.6s
        f0 = render_frame(arrays[0], steps[0])
        for _ in range(int(fps * 0.6)):
            f0.save(td_path / f"f_{idx:04d}.png")
            idx += 1

        # Smooth crossfade between consecutive 100-step checkpoints (0.35s each)
        trans_frames = max(6, int(fps * 0.35))
        for i in range(len(arrays) - 1):
            a0, a1 = arrays[i], arrays[i + 1]
            s0, s1 = steps[i], steps[i + 1]
            for k in range(trans_frames):
                t = (k + 1) / trans_frames
                # Smoothstep easing
                e = t * t * (3.0 - 2.0 * t)
                blend = (1.0 - e) * a0 + e * a1
                st = int(round(s0 + t * (s1 - s0)))
                render_frame(blend, st).save(td_path / f"f_{idx:04d}.png")
                idx += 1

        # Hold final converged frame for 1.8s so viewers can appreciate the illusion
        flast = render_frame(arrays[-1], steps[-1])
        for _ in range(int(fps * 1.8)):
            flast.save(td_path / f"f_{idx:04d}.png")
            idx += 1

        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(td_path / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "18", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size:,} bytes, {idx / fps:.1f}s)")


def main() -> None:
    build_opt_video(
        ROOT / "runs/gputw_batch5_v7/v7_lotus_cat",
        PAGE / "opt_lotus_cat.mp4",
        "a blooming lotus flower",
        "a sitting cat",
    )
    build_opt_video(
        ROOT / "runs/gputw_batch7_v7/v7_rose_rabbit",
        PAGE / "opt_rose_rabbit.mp4",
        "a blooming rose",
        "a sitting rabbit",
    )


if __name__ == "__main__":
    main()
