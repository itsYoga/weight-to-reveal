"""Generate an original editorial architecture diagram for Weight to Reveal (method_pipeline.svg).

Features:
- 100% original 4-stage visual identity (warm paper, crisp white cards, cobalt/amber/viridian palette).
- Real computed unsigned distance-field d_Gamma(x) contour map of the actual Lotus->Cat skeleton.
- 100% factually faithful to wtr/train.py + wtr/sdf_renderer.py (including the true G_sigma -> CLIP
  anti-leak fork from the thin view, separate from Frozen SD 1.5 SDS).
"""
from __future__ import annotations

import base64
import io
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PAGE_DIR = Path(__file__).resolve().parent


def parse_svg_paths(paths: list[str], samples: int = 20) -> list[list[tuple[float, float]]]:
    polylines = []
    for d in paths:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", d)]
        if "C" in d and len(nums) >= 8:
            x0, y0, x1, y1, x2, y2, x3, y3 = nums[:8]
            pts = []
            for i in range(samples + 1):
                t = i / float(samples)
                mt = 1.0 - t
                x = mt**3 * x0 + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x3
                y = mt**3 * y0 + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y3
                pts.append((x, y))
            polylines.append(pts)
        else:
            pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
            if len(pts) >= 2:
                polylines.append(pts)
    return polylines


def render_poly_img(polylines, width_px: float, color=(20, 20, 19), size=256) -> Image.Image:
    scale = size / 512.0
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    w = max(1, int(round(width_px * scale)))
    r = w / 2.0
    for pts in polylines:
        spts = [(x * scale, y * scale) for x, y in pts]
        draw.line(spts, fill=color, width=w, joint="curve")
        for x, y in spts[::2]:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    return img


def render_distance_field_img(polylines, r_thin: float, r_bold: float, size: int = 220) -> Image.Image:
    """Compute the true unsigned distance field d_Gamma(x) of the skeleton and render editorial isolines."""
    scale = size / 512.0
    segs_a, segs_b = [], []
    for pts in polylines:
        for i in range(len(pts) - 1):
            segs_a.append((pts[i][0] * scale, pts[i][1] * scale))
            segs_b.append((pts[i + 1][0] * scale, pts[i + 1][1] * scale))
    a = np.asarray(segs_a, dtype=np.float32)  # [S, 2]
    b = np.asarray(segs_b, dtype=np.float32)  # [S, 2]
    ab = b - a
    ab_len2 = np.maximum(np.sum(ab * ab, axis=-1), 1e-6)

    grid = np.arange(size, dtype=np.float32) + 0.5
    gy, gx = np.meshgrid(grid, grid, indexing="ij")
    pix = np.stack([gx.reshape(-1), gy.reshape(-1)], axis=-1)  # [N, 2]

    dmin = np.full(len(pix), 1e9, dtype=np.float32)
    chunk = 4096
    for s in range(0, len(pix), chunk):
        p = pix[s:s + chunk]
        pa = p[:, None, :] - a[None, :, :]
        u = np.clip(np.sum(pa * ab[None, :, :], axis=-1) / ab_len2[None, :], 0.0, 1.0)
        diff = pa - u[..., None] * ab[None, :, :]
        dist = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 1e-8))
        dmin[s:s + chunk] = np.min(dist, axis=-1)

    d = dmin.reshape(size, size)  # in pixels of `size`
    rt = r_thin * scale
    rb = r_bold * scale

    # Soft warm-paper-to-slate distance field background
    t = np.clip(d / (size * 0.36), 0.0, 1.0)
    # Blend from soft mint-cobalt near skeleton to warm off-white far away
    bg = np.zeros((size, size, 3), dtype=np.float32)
    bg[..., 0] = 226 + (252 - 226) * (t ** 0.7)
    bg[..., 1] = 238 + (251 - 238) * (t ** 0.7)
    bg[..., 2] = 247 + (248 - 247) * (t ** 0.7)

    # Subtle topographic contour rings every 10px
    contour = np.abs(((d - rb) % 11.0) - 5.5) < 0.55
    contour &= d > rb + 1.0
    bg[contour] = bg[contour] * 0.88 + np.array([180, 192, 205]) * 0.12

    # Highlight bold level-set interior (d <= r_B) in soft viridian tint
    inside_b = d <= rb
    bg[inside_b] = np.array([224, 244, 236], dtype=np.float32)

    # Crisp viridian boundary curve at d ≈ r_B
    edge_b = np.abs(d - rb) < 1.15
    bg[edge_b] = np.array([27, 122, 90], dtype=np.float32)

    # Crisp cobalt skeleton core at d <= r_A
    edge_a = d <= max(rt, 1.35)
    bg[edge_a] = np.array([30, 95, 168], dtype=np.float32)

    return Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    txt = (PAGE_DIR / "data.js").read_text(encoding="utf-8")
    items = json.loads(txt.split("=", 1)[1].strip().rstrip(";"))
    item = items[0]  # v7_lotus_cat
    polys = parse_svg_paths(item["paths"], samples=20)

    skel_uri = to_data_uri(render_poly_img(polys, 2.2, color=(30, 95, 168), size=220))
    sdf_uri = to_data_uri(render_distance_field_img(polys, item["thin"] * 0.5, item["bold"] * 0.5, size=220))
    thin_uri = to_data_uri(render_poly_img(polys, item["thin"], color=(20, 20, 19), size=220))
    bold_uri = to_data_uri(render_poly_img(polys, item["bold"], color=(20, 20, 19), size=220))

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 480" width="1280" height="480">
  <defs>
    <marker id="arr-k" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#2c2c29"/>
    </marker>
    <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1e5fa8"/>
    </marker>
    <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#1b7a5a"/>
    </marker>
    <marker id="arr-a" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#c85a17"/>
    </marker>
    <filter id="cardShadow" x="-6%" y="-6%" width="112%" height="116%">
      <feDropShadow dx="0" dy="2" stdDeviation="4" flood-color="#141413" flood-opacity="0.06"/>
    </filter>
    <style>
      .stage {{ font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif; font-size: 11px; font-weight: 700; letter-spacing: 0.08em; fill: #787872; }}
      .title {{ font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif; font-size: 14px; font-weight: 700; fill: #141413; }}
      .sub {{ font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif; font-size: 11.5px; font-weight: 500; fill: #5c5c58; }}
      .math {{ font-family: "Newsreader", Georgia, "Times New Roman", serif; font-style: italic; fill: #141413; }}
      .mono {{ font-family: "JetBrains Mono", ui-monospace, Menlo, monospace; font-size: 11px; font-weight: 500; }}
    </style>
  </defs>

  <!-- Clean Warm-Paper Editorial Canvas -->
  <rect width="1280" height="480" rx="16" fill="#fafaf8"/>

  <!-- STAGE 1: Shared Vector Skeleton -->
  <g filter="url(#cardShadow)">
    <rect x="24" y="28" width="214" height="318" rx="14" fill="#ffffff" stroke="#e6e4dd" stroke-width="1.4"/>
  </g>
  <text x="42" y="54" class="stage">1 · SHARED SKELETON</text>
  <text x="42" y="76" class="title">Cubic Béziers <tspan class="math" font-size="16" font-weight="600">Γ</tspan></text>
  <rect x="40" y="92" width="182" height="182" rx="10" fill="#ffffff" stroke="#e6e4dd" stroke-width="1.2"/>
  <image href="{skel_uri}" x="43" y="95" width="176" height="176"/>
  <rect x="40" y="286" width="182" height="24" rx="12" fill="#eef4fb"/>
  <text x="131" y="302" text-anchor="middle" class="mono" fill="#1e5fa8">K = 36 · 4-pt Bézier</text>
  <text x="131" y="332" text-anchor="middle" class="sub">Neutral gathered-arc init</text>

  <!-- Arrow 1 -> 2 -->
  <line x1="238" y1="186" x2="274" y2="186" stroke="#2c2c29" stroke-width="2" marker-end="url(#arr-k)"/>

  <!-- STAGE 2: Unified Distance Field (Signature Hero Node) -->
  <g filter="url(#cardShadow)">
    <rect x="282" y="28" width="240" height="318" rx="14" fill="#ffffff" stroke="#d4d1c8" stroke-width="1.6"/>
  </g>
  <text x="300" y="54" class="stage">2 · UNIFIED FIELD</text>
  <text x="300" y="76" class="title">Distance Field <tspan class="math" font-size="15.5">d<tspan dy="3" font-size="10.5">Γ</tspan><tspan dy="-3">(x)</tspan></tspan></text>
  <rect x="300" y="92" width="204" height="182" rx="10" fill="#ffffff" stroke="#d4d1c8" stroke-width="1.2"/>
  <image href="{sdf_uri}" x="311" y="95" width="182" height="176"/>
  <!-- Legend pills inside Stage 2 -->
  <circle cx="318" cy="296" r="5" fill="#1e5fa8"/>
  <text x="329" y="300" class="sub">Thin <tspan class="math" font-size="13" fill="#1e5fa8">r<tspan dy="2.5" font-size="9" font-style="normal">A</tspan></tspan></text>
  <circle cx="408" cy="296" r="5" fill="#1b7a5a"/>
  <text x="419" y="300" class="sub">Bold <tspan class="math" font-size="13" fill="#1b7a5a">r<tspan dy="2.5" font-size="9" font-style="normal">B</tspan></tspan></text>
  <text x="402" y="328" text-anchor="middle" class="math" font-size="13.5" fill="#52524e">
    I<tspan dy="3" font-size="9.5">r</tspan><tspan dy="-3">(x) = σ((r − d</tspan><tspan dy="3" font-size="9.5">Γ</tspan><tspan dy="-3">(x)) / τ)</tspan>
  </text>

  <!-- Split Arrows 2 -> 3 (Thin Top, Bold Bottom) -->
  <path d="M 522 186 L 550 186 L 550 112 L 584 112" fill="none" stroke="#1e5fa8" stroke-width="2.2" marker-end="url(#arr-b)"/>
  <path d="M 522 186 L 550 186 L 550 274 L 584 274" fill="none" stroke="#1b7a5a" stroke-width="2.2" marker-end="url(#arr-g)"/>
  <rect x="528" y="84" width="44" height="20" rx="10" fill="#eef4fb"/>
  <text x="550" y="98" text-anchor="middle" class="math" font-size="13" fill="#1e5fa8">r<tspan dy="2.5" font-size="9" font-style="normal">A</tspan></text>
  <rect x="528" y="286" width="44" height="20" rx="10" fill="#ecf7f2"/>
  <text x="550" y="300" text-anchor="middle" class="math" font-size="13" fill="#1b7a5a">r<tspan dy="2.5" font-size="9" font-style="normal">B</tspan></text>

  <!-- STAGE 3: Dual Soft-Thresholded Views -->
  <!-- Top View A Card -->
  <g filter="url(#cardShadow)">
    <rect x="592" y="28" width="154" height="164" rx="12" fill="#ffffff" stroke="#1e5fa8" stroke-width="1.8"/>
  </g>
  <image href="{thin_uri}" x="608" y="36" width="122" height="122"/>
  <text x="669" y="178" text-anchor="middle" class="title" font-size="12.5" fill="#1e5fa8">Thin View <tspan class="math" fill="#1e5fa8">I<tspan dy="2.5" font-size="9" font-style="normal">rA</tspan></tspan></text>

  <!-- Bottom View B Card -->
  <g filter="url(#cardShadow)">
    <rect x="592" y="200" width="154" height="156" rx="12" fill="#ffffff" stroke="#1b7a5a" stroke-width="1.8"/>
  </g>
  <image href="{bold_uri}" x="611" y="207" width="116" height="116"/>
  <text x="669" y="344" text-anchor="middle" class="title" font-size="12.5" fill="#1b7a5a">Bold View <tspan class="math" fill="#1b7a5a">I<tspan dy="2.5" font-size="9" font-style="normal">rB</tspan></tspan></text>

  <!-- STAGE 4: Dual Guidance & True CLIP Anti-Leak Fork -->
  <!-- Thin -> Frozen SD 1.5 -->
  <line x1="746" y1="84" x2="796" y2="84" stroke="#1e5fa8" stroke-width="2" marker-end="url(#arr-b)"/>
  <g filter="url(#cardShadow)">
    <rect x="804" y="28" width="234" height="92" rx="12" fill="#ffffff" stroke="#1e5fa8" stroke-width="1.5"/>
  </g>
  <text x="820" y="52" class="stage" fill="#1e5fa8">THIN GUIDANCE · SDS</text>
  <text x="820" y="74" class="title">Frozen SD 1.5</text>
  <text x="820" y="94" class="sub">Prompt A: <tspan font-weight="700" fill="#141413">"a lotus flower"</tspan></text>
  <text x="820" y="110" class="mono" fill="#787872">t<tspan dy="2.5" font-size="8.5">max</tspan><tspan dy="-2.5">: 0.95 → 0.55</tspan></text>

  <!-- Thin -> Low-Pass Blur -> Frozen CLIP Anti-Leak (100% factually true fork!) -->
  <path d="M 746 146 L 772 146 L 772 174 L 796 174" fill="none" stroke="#c85a17" stroke-width="2" marker-end="url(#arr-a)"/>
  <g filter="url(#cardShadow)">
    <rect x="804" y="134" width="234" height="80" rx="12" fill="#fffaf6" stroke="#c85a17" stroke-width="1.5"/>
  </g>
  <text x="820" y="158" class="stage" fill="#c85a17">LOW-PASS ANTI-LEAK</text>
  <text x="820" y="180" class="title">Blur <tspan class="math" font-size="14">G<tspan dy="2.5" font-size="9.5">σ</tspan></tspan><tspan dy="-2.5"> → Frozen CLIP</tspan></text>
  <text x="820" y="200" class="sub">Repels bold prompt <tspan font-weight="700" fill="#c85a17">"a sitting cat"</tspan></text>

  <!-- Bold -> Frozen SD 1.5 -->
  <line x1="746" y1="288" x2="796" y2="288" stroke="#1b7a5a" stroke-width="2" marker-end="url(#arr-g)"/>
  <g filter="url(#cardShadow)">
    <rect x="804" y="232" width="234" height="114" rx="12" fill="#ffffff" stroke="#1b7a5a" stroke-width="1.5"/>
  </g>
  <text x="820" y="256" class="stage" fill="#1b7a5a">BOLD GUIDANCE · SDS</text>
  <text x="820" y="278" class="title">Frozen SD 1.5</text>
  <text x="820" y="298" class="sub">Prompt B: <tspan font-weight="700" fill="#141413">"a sitting cat"</tspan></text>
  <rect x="820" y="310" width="128" height="22" rx="11" fill="#ecf7f2"/>
  <text x="884" y="325" text-anchor="middle" class="mono" fill="#1b7a5a">weight w<tspan dy="2.5" font-size="8.5">B</tspan><tspan dy="-2.5"> = 0.85</tspan></text>

  <!-- Loss Terms Collecting Column (Right) -->
  <line x1="1038" y1="74" x2="1086" y2="74" stroke="#1e5fa8" stroke-width="1.8" marker-end="url(#arr-b)"/>
  <rect x="1094" y="54" width="156" height="40" rx="10" fill="#eef4fb" stroke="#1e5fa8" stroke-width="1.2"/>
  <text x="1172" y="79" text-anchor="middle" class="math" font-size="15.5" fill="#1e5fa8">
    L<tspan dy="-5" font-size="9.5" font-style="normal">thin</tspan><tspan dx="-17" dy="8.5" font-size="8.5" font-style="normal">SDS</tspan>
  </text>

  <line x1="1038" y1="174" x2="1086" y2="174" stroke="#c85a17" stroke-width="1.8" marker-end="url(#arr-a)"/>
  <rect x="1094" y="154" width="156" height="40" rx="10" fill="#fdf2ea" stroke="#c85a17" stroke-width="1.2"/>
  <text x="1172" y="179" text-anchor="middle" class="math" font-size="15.5" fill="#c85a17">
    λ<tspan dy="3" font-size="9.5" font-style="normal">leak</tspan><tspan dy="-3"> L</tspan><tspan dy="3" font-size="9.5" font-style="normal">leak</tspan>
  </text>

  <line x1="1038" y1="288" x2="1086" y2="288" stroke="#1b7a5a" stroke-width="1.8" marker-end="url(#arr-g)"/>
  <rect x="1094" y="268" width="156" height="40" rx="10" fill="#ecf7f2" stroke="#1b7a5a" stroke-width="1.2"/>
  <text x="1172" y="293" text-anchor="middle" class="math" font-size="15.5" fill="#1b7a5a">
    0.85 L<tspan dy="-5" font-size="9.5" font-style="normal">bold</tspan><tspan dx="-19" dy="8.5" font-size="8.5" font-style="normal">SDS</tspan>
  </text>

  <!-- Direct Geometry/Topology Regularizer Tap from Skeleton Gamma -->
  <path d="M 192 346 L 192 384 L 320 384" fill="none" stroke="#c85a17" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#arr-a)"/>
  <rect x="328" y="366" width="234" height="36" rx="10" fill="#fdf2ea" stroke="#c85a17" stroke-width="1.2"/>
  <text x="445" y="389" text-anchor="middle" class="sub" fill="#9c420e">
    Topology &amp; Geo: <tspan class="math" font-size="14" fill="#c85a17">λ<tspan dy="2.5" font-size="9" font-style="normal">g</tspan><tspan dy="-2.5">L</tspan><tspan dy="2.5" font-size="9" font-style="normal">gap</tspan><tspan dy="-2.5"> + L</tspan><tspan dy="2.5" font-size="9" font-style="normal">geo</tspan></tspan>
  </text>
  <line x1="562" y1="384" x2="626" y2="384" stroke="#c85a17" stroke-width="1.8" stroke-dasharray="5 4" marker-end="url(#arr-a)"/>

  <!-- Bottom Total Objective Bar + Gradient Backprop Return to Stage 1 -->
  <path d="M 1172 94 L 1172 154" fill="none" stroke="#d4d1c8" stroke-width="1.4"/>
  <path d="M 1172 194 L 1172 268" fill="none" stroke="#d4d1c8" stroke-width="1.4"/>
  <path d="M 1172 308 L 1172 426 L 1068 426" fill="none" stroke="#2c2c29" stroke-width="2" marker-end="url(#arr-k)"/>

  <g filter="url(#cardShadow)">
    <rect x="634" y="366" width="426" height="84" rx="14" fill="#ffffff" stroke="#141413" stroke-width="1.6"/>
  </g>
  <text x="847" y="391" text-anchor="middle" class="stage" fill="#141413">JOINT OBJECTIVE</text>
  <text x="847" y="424" text-anchor="middle" class="math" font-size="17">
    L = <tspan fill="#1e5fa8">L<tspan dy="-5" font-size="10" font-style="normal">thin</tspan><tspan dx="-17" dy="9" font-size="9" font-style="normal">SDS</tspan></tspan><tspan dy="-4"> + </tspan><tspan fill="#1b7a5a">w<tspan dy="3" font-size="10" font-style="normal">B</tspan><tspan dy="-3">L</tspan><tspan dy="-5" font-size="10" font-style="normal">bold</tspan><tspan dx="-19" dy="9" font-size="9" font-style="normal">SDS</tspan></tspan><tspan dy="-4"> + </tspan><tspan fill="#c85a17">λ<tspan dy="3" font-size="10" font-style="normal">l</tspan><tspan dy="-3">L</tspan><tspan dy="3" font-size="10" font-style="normal">leak</tspan><tspan dy="-3"> + λ</tspan><tspan dy="3" font-size="10" font-style="normal">g</tspan><tspan dy="-3">L</tspan><tspan dy="3" font-size="10" font-style="normal">gap</tspan><tspan dy="-3"> + L</tspan><tspan dy="3" font-size="10" font-style="normal">geo</tspan></tspan>
  </text>

  <!-- Clean Gradient Return Arrow back to Shared Skeleton Gamma -->
  <path d="M 634 428 L 112 428 L 112 354" fill="none" stroke="#141413" stroke-width="2.2" stroke-dasharray="7 5" marker-end="url(#arr-k)"/>
  <rect x="248" y="413" width="234" height="30" rx="15" fill="#141413"/>
  <text x="365" y="432" text-anchor="middle" class="mono" fill="#ffffff">∇<tspan dy="2.5" font-size="8.5">Γ</tspan><tspan dy="-2.5"> L  →  Update Γ (Adam)</tspan></text>
</svg>
'''
    ET.fromstring(svg)  # Fail fast if any invalid XML entity exists
    out = PAGE_DIR / "method_pipeline.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Wrote original editorial {out} ({len(svg) // 1024} KB)")


if __name__ == "__main__":
    main()
