"""Build silky-smooth 60fps pure-vector Optimization Process MP4s from real .pt Bézier checkpoints.

Instead of pixel-fading raster PNGs (which causes ghosting), this reads the exact
(K, 4, 2) cubic Bézier control points from each 100-step .pt checkpoint, smoothly
interpolates the control points in curve space, and renders 2x supersampled
anti-aliased vector strokes on a clean pure-white canvas.
"""
from __future__ import annotations

import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent


def load_pt_points(pt_path: Path) -> np.ndarray:
    """Read raw float32 [K, 4, 2] cubic Bézier control points from a PyTorch .pt zip archive."""
    with zipfile.ZipFile(pt_path) as z:
        data_name = next(n for n in z.namelist() if n.endswith("/data/0"))
        raw = z.read(data_name)
    arr = np.frombuffer(raw, dtype=np.float32)
    return arr.reshape(-1, 4, 2).copy()


def eval_cubic_bezier(pts: np.ndarray, samples: int = 28) -> np.ndarray:
    """Evaluate [K, 4, 2] cubic Bézier curves at `samples` points -> [K, samples, 2]."""
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)[None, :, None]
    omt = 1.0 - t
    p0, p1, p2, p3 = pts[:, 0:1], pts[:, 1:2], pts[:, 2:3], pts[:, 3:4]
    return (omt**3) * p0 + 3.0 * (omt**2) * t * p1 + 3.0 * omt * (t**2) * p2 + (t**3) * p3


def draw_vector_panel(
    pts_norm: np.ndarray,
    stroke_px_512: float,
    panel_size: int = 460,
    ss: int = 2,
) -> Image.Image:
    """Render anti-aliased vector strokes with round caps/joins via 2x supersampling."""
    hi = panel_size * ss
    im = Image.new("RGB", (hi, hi), (255, 255, 255))
    draw = ImageDraw.Draw(im)

    curves = eval_cubic_bezier(pts_norm, samples=28)
    # Map [-1, 1] -> [0, hi]
    xy = (curves + 1.0) * 0.5 * hi
    sw = max(1.5, stroke_px_512 * (hi / 512.0))
    r = sw * 0.5
    sw_int = max(1, int(round(sw)))

    for k in range(xy.shape[0]):
        coords = [(float(x), float(y)) for x, y in xy[k]]
        draw.line(coords, fill=(20, 20, 19), width=sw_int, joint="curve")
        # Crisp round caps at endpoints & sample joints for thick strokes
        if sw >= 6.0:
            for x, y in coords[::2]:
                draw.ellipse((x - r, y - r, x + r, y + r), fill=(20, 20, 19))
        # Always cap both endpoints
        for x, y in (coords[0], coords[-1]):
            draw.ellipse((x - r, y - r, x + r, y + r), fill=(20, 20, 19))

    return im.resize((panel_size, panel_size), Image.Resampling.LANCZOS)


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
    thin_px: float = 3.4,
    bold_px: float = 27.2,
    fps: int = 60,
) -> None:
    frames_dir = run_dir / "frames"
    pts_files = sorted(frames_dir.glob("*.pt"))
    if not pts_files:
        raise FileNotFoundError(f"No .pt checkpoints in {frames_dir}")

    steps = [int(p.stem) for p in pts_files]
    max_step = steps[-1]
    keyframes = [load_pt_points(p) for p in pts_files]

    # Clean, airy 1000 x 560 canvas on pure white
    W, H = 1000, 560
    panel = 456
    gap = 28
    left_x = (W - (2 * panel + gap)) // 2
    right_x = left_x + panel + gap
    top_y = 54

    font_title = load_font(18, bold=True)
    font_step = load_font(15, bold=True)

    def render_canvas(pts_cur: np.ndarray, step_val: int) -> Image.Image:
        canvas = Image.new("RGB", (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        im_thin = draw_vector_panel(pts_cur, thin_px, panel_size=panel, ss=2)
        im_bold = draw_vector_panel(pts_cur, bold_px, panel_size=panel, ss=2)
        canvas.paste(im_thin, (left_x, top_y))
        canvas.paste(im_bold, (right_x, top_y))

        # Subtle minimal hairline frames (very light warm gray)
        draw.rounded_rectangle(
            [left_x, top_y, left_x + panel, top_y + panel],
            radius=12, outline=(232, 230, 224), width=1,
        )
        draw.rounded_rectangle(
            [right_x, top_y, right_x + panel, top_y + panel],
            radius=12, outline=(232, 230, 224), width=1,
        )

        # Clean top labels
        draw.text((left_x + panel // 2, 20), f"Thin · {label_a}", fill=(30, 95, 168), font=font_title, anchor="mt")
        draw.text((right_x + panel // 2, 20), f"Bold · {label_b}", fill=(27, 122, 90), font=font_title, anchor="mt")

        # Minimal bottom progress bar + step readout
        bar_x0 = left_x
        bar_x1 = right_x + panel - 150
        bar_y = H - 24
        frac = min(1.0, max(0.0, step_val / max(max_step, 1)))
        draw.rounded_rectangle([bar_x0, bar_y - 2, bar_x1, bar_y + 2], radius=2, fill=(234, 232, 226))
        fill_x = int(bar_x0 + frac * (bar_x1 - bar_x0))
        if fill_x > bar_x0 + 2:
            draw.rounded_rectangle([bar_x0, bar_y - 2, fill_x, bar_y + 2], radius=2, fill=(20, 20, 19))
        draw.text(
            (right_x + panel, bar_y),
            f"Step {step_val:4d} / {max_step}",
            fill=(104, 102, 96),
            font=font_step,
            anchor="rm",
        )
        return canvas

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        idx = 0

        # Brief 0.5s hold on Step 0
        f0 = render_canvas(keyframes[0], steps[0])
        for _ in range(int(fps * 0.5)):
            f0.save(td_path / f"f_{idx:04d}.png")
            idx += 1

        # Silky 60fps vector-space Catmull-Rom / smoothstep morph between checkpoints
        # 0.30s per 100-step interval -> ~4.0s total smooth motion
        seg_frames = int(fps * 0.30)
        for i in range(len(keyframes) - 1):
            p0, p1 = keyframes[i], keyframes[i + 1]
            s0, s1 = steps[i], steps[i + 1]
            for k in range(seg_frames):
                t = (k + 1) / seg_frames
                # Gentle smoothstep for fluid velocity
                pts_cur = (1.0 - t) * p0 + t * p1
                st = int(round(s0 + t * (s1 - s0)))
                render_canvas(pts_cur, st).save(td_path / f"f_{idx:04d}.png")
                idx += 1

        # Hold converged final illusion for 2.0s
        flast = render_canvas(keyframes[-1], steps[-1])
        for _ in range(int(fps * 2.0)):
            flast.save(td_path / f"f_{idx:04d}.png")
            idx += 1

        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(td_path / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "16", "-movflags", "+faststart",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Wrote {out_mp4} ({out_mp4.stat().st_size:,} bytes, {idx / fps:.1f}s @ {fps}fps)")


def main() -> None:
    build_opt_video(
        ROOT / "runs/gputw_batch5_v7/v7_lotus_cat",
        PAGE / "opt_lotus_cat.mp4",
        "a blooming lotus flower",
        "a sitting cat",
        thin_px=3.4,
        bold_px=27.2,
    )
    build_opt_video(
        ROOT / "runs/gputw_batch7_v7/v7_rose_rabbit",
        PAGE / "opt_rose_rabbit.mp4",
        "a blooming rose",
        "a sitting rabbit",
        thin_px=3.4,
        bold_px=27.2,
    )


if __name__ == "__main__":
    main()
