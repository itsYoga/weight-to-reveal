"""Generate a SIGGRAPH-style Method Pipeline SVG figure (matching Stroke of Surprise's visual layout)
using real thumbnails rendered from our actual Weight to Reveal vector skeleton.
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


def parse_svg_paths(paths: list[str]) -> list[list[tuple[float, float]]]:
    polylines = []
    for d in paths:
        nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", d)]
        if "C" in d and len(nums) >= 8:
            x0, y0, x1, y1, x2, y2, x3, y3 = nums[:8]
            pts = []
            for i in range(21):
                t = i / 20.0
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


def render_poly_img(polylines, width_px: float, color=(35, 95, 165), size=256) -> Image.Image:
    scale = size / 512.0
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    w = max(1, int(round(width_px * scale)))
    r = w / 2.0
    for pts in polylines:
        spts = [(x * scale, y * scale) for x, y in pts]
        draw.line(spts, fill=color, width=w, joint="curve")
        for x, y in spts[::3]:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    return img


def render_init_img(size=256) -> Image.Image:
    """Match wtr/strokes.py gathered_init: K=36 smooth short cubic Bézier arcs clustered centrally."""
    rng = np.random.default_rng(7)
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    colors = [(74, 144, 217), (224, 123, 57), (93, 174, 139)]
    for i in range(36):
        cx = size * (0.5 + 0.16 * rng.normal())
        cy = size * (0.5 + 0.16 * rng.normal())
        ang = rng.uniform(0, 2 * np.pi)
        length = size * rng.uniform(0.08, 0.16)
        bend = size * rng.uniform(-0.04, 0.04)
        dx, dy = np.cos(ang), np.sin(ang)
        nx, ny = -dy, dx
        p0 = (cx - 0.5 * length * dx, cy - 0.5 * length * dy)
        p3 = (cx + 0.5 * length * dx, cy + 0.5 * length * dy)
        p1 = (cx - 0.18 * length * dx + bend * nx, cy - 0.18 * length * dy + bend * ny)
        p2 = (cx + 0.18 * length * dx + bend * nx, cy + 0.18 * length * dy + bend * ny)
        pts = []
        for s in range(13):
            t = s / 12.0
            mt = 1.0 - t
            x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
            y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
            pts.append((float(x), float(y)))
        draw.line(pts, fill=colors[i % 3], width=3, joint="curve")
    return img


def add_noise_img(img: Image.Image, alpha: float = 0.48, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    arr = np.asarray(img, dtype=np.float32)
    noise = rng.integers(0, 256, size=arr.shape, dtype=np.uint8).astype(np.float32)
    mixed = np.clip((1.0 - alpha) * arr + alpha * noise, 0, 255).astype(np.uint8)
    return Image.fromarray(mixed)


def pure_noise_img(size=256, seed: int = 42) -> Image.Image:
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(35, 230, size=(size, size, 3), dtype=np.uint8))


def to_data_uri(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    txt = (PAGE_DIR / "data.js").read_text(encoding="utf-8")
    items = json.loads(txt.split("=", 1)[1].strip().rstrip(";"))
    item = items[0]  # demo_web_owl_s20
    polys = parse_svg_paths(item["paths"])

    init_uri = to_data_uri(render_init_img(256))
    thin_img = render_poly_img(polys, item["thin"], color=(52, 108, 176), size=256)
    bold_img = render_poly_img(polys, item["bold"], color=(55, 130, 96), size=256)
    thin_uri = to_data_uri(thin_img)
    bold_uri = to_data_uri(bold_img)
    noisy_a_uri = to_data_uri(add_noise_img(thin_img, alpha=0.52, seed=1))
    noisy_b_uri = to_data_uri(add_noise_img(bold_img, alpha=0.52, seed=2))
    pred_a_uri = to_data_uri(pure_noise_img(256, seed=11))
    pred_b_uri = to_data_uri(pure_noise_img(256, seed=22))

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 430" width="1240" height="430">
  <defs>
    <marker id="arr-k" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#222222"/>
    </marker>
    <marker id="arr-r" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#d9534f"/>
    </marker>
    <marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#4A90D9"/>
    </marker>
    <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
      <path d="M 0 1 L 9 5 L 0 9 z" fill="#5DAE8B"/>
    </marker>
    <style>
      .lbl {{ font-family: "Google Sans", "Noto Sans", -apple-system, sans-serif; fill: #222; }}
      .math {{ font-family: "Castoro", Georgia, "Times New Roman", serif; font-style: italic; fill: #222; }}
      .prompt {{ font-family: "Castoro", Georgia, serif; font-weight: 700; font-size: 15px; fill: #222; }}
    </style>
  </defs>

  <rect width="1240" height="430" fill="#f5f5f5" rx="10"/>

  <!-- 1. Left: Gathered Strokes Initialization -->
  <rect x="18" y="42" width="212" height="270" fill="#ffffff" stroke="#5DAE8B" stroke-width="2.2" rx="4"/>
  <image href="{init_uri}" x="24" y="64" width="200" height="200"/>
  <text x="124" y="336" text-anchor="middle" class="lbl" font-size="14" font-weight="600">Gathered Arcs Init (K=36)</text>
  <line x1="250" y1="36" x2="250" y2="338" stroke="#c8c8c8" stroke-width="2"/>

  <!-- 2. Shared Skeleton Parameter Stack -->
  <rect x="270" y="76" width="84" height="202" rx="10" fill="#eef5fc" stroke="#9ec5ea" stroke-width="1.8"/>
  <text x="287" y="177" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600" fill="#3b78b8" transform="rotate(-90 287 177)">Shared Skeleton Γ</text>
  <rect x="303" y="88" width="40" height="30" rx="5" fill="#d9ebfa" stroke="#4A90D9" stroke-width="1.3"/>
  <text x="323" y="108" text-anchor="middle" class="math" font-size="14.5">s<tspan dy="3.5" font-size="10" font-style="normal">1</tspan></text>
  <rect x="303" y="126" width="40" height="30" rx="5" fill="#d9ebfa" stroke="#4A90D9" stroke-width="1.3"/>
  <text x="323" y="146" text-anchor="middle" class="math" font-size="14.5">s<tspan dy="3.5" font-size="10" font-style="normal">2</tspan></text>
  <text x="323" y="182" text-anchor="middle" class="lbl" font-size="16" font-weight="700" fill="#4A90D9">⋮</text>
  <rect x="303" y="198" width="40" height="30" rx="5" fill="#d9ebfa" stroke="#4A90D9" stroke-width="1.3"/>
  <text x="323" y="218" text-anchor="middle" class="math" font-size="14.5">s<tspan dy="3.5" font-size="10">K</tspan></text>
  <text x="323" y="264" text-anchor="middle" class="lbl" font-size="10.5" fill="#5a5a5a">4-pt Béziers</text>

  <!-- Dashed arrows from Init to Stack -->
  <path d="M 162 150 C 205 145, 222 108, 265 104" fill="none" stroke="#4A90D9" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr-b)"/>
  <path d="M 162 195 C 205 200, 222 214, 265 214" fill="none" stroke="#5DAE8B" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arr-g)"/>

  <!-- 3. Unified Distance Field -> Two Parallel Branches -->
  <line x1="354" y1="177" x2="386" y2="177" stroke="#222" stroke-width="1.8"/>
  <path d="M 386 177 L 386 112 L 424 112" fill="none" stroke="#4A90D9" stroke-width="2" marker-end="url(#arr-b)"/>
  <path d="M 386 177 L 386 266 L 424 266" fill="none" stroke="#5DAE8B" stroke-width="2" marker-end="url(#arr-g)"/>
  <text x="404" y="102" text-anchor="middle" class="math" font-size="14.5" fill="#4A90D9">r<tspan dy="3.5" font-size="10">A</tspan></text>
  <text x="404" y="256" text-anchor="middle" class="math" font-size="14.5" fill="#5DAE8B">r<tspan dy="3.5" font-size="10">B</tspan></text>

  <!-- Top Rasterizer Box (Thin) -->
  <rect x="430" y="76" width="118" height="72" rx="12" fill="#efefef" stroke="#8a8a8a" stroke-width="1.6"/>
  <text x="489" y="102" text-anchor="middle" class="lbl" font-size="12.5" font-weight="700">Unified SDF</text>
  <text x="489" y="120" text-anchor="middle" class="lbl" font-size="11.5">Soft Rasterizer</text>
  <text x="489" y="138" text-anchor="middle" class="math" font-size="12.5" fill="#4A90D9">σ((r<tspan dy="3" font-size="8.5">A</tspan><tspan dy="-3"> − d)/τ)</tspan></text>

  <!-- Bottom Rasterizer Box (Bold) -->
  <rect x="430" y="230" width="118" height="72" rx="12" fill="#efefef" stroke="#8a8a8a" stroke-width="1.6"/>
  <text x="489" y="256" text-anchor="middle" class="lbl" font-size="12.5" font-weight="700">Unified SDF</text>
  <text x="489" y="274" text-anchor="middle" class="lbl" font-size="11.5">Soft Rasterizer</text>
  <text x="489" y="292" text-anchor="middle" class="math" font-size="12.5" fill="#5DAE8B">σ((r<tspan dy="3" font-size="8.5">B</tspan><tspan dy="-3"> − d)/τ)</tspan></text>

  <!-- Thin Rendered Image A -->
  <line x1="548" y1="112" x2="574" y2="112" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="580" y="54" width="116" height="116" fill="#fff" stroke="#4A90D9" stroke-width="2.2"/>
  <image href="{thin_uri}" x="582" y="56" width="112" height="112"/>

  <!-- Bold Rendered Image B -->
  <line x1="548" y1="266" x2="574" y2="266" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="580" y="208" width="116" height="116" fill="#fff" stroke="#5DAE8B" stroke-width="2.2"/>
  <image href="{bold_uri}" x="582" y="210" width="112" height="112"/>

  <!-- Noise Injection A -->
  <line x1="696" y1="112" x2="722" y2="112" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <circle cx="736" cy="112" r="11" fill="#fff" stroke="#222" stroke-width="1.8"/>
  <line x1="725" y1="112" x2="747" y2="112" stroke="#222" stroke-width="1.6"/>
  <line x1="736" y1="101" x2="736" y2="123" stroke="#222" stroke-width="1.6"/>
  <text x="736" y="70" text-anchor="middle" class="math" font-size="11.5">ε ~ N(<tspan font-style="normal">0</tspan>, I)</text>
  <text x="736" y="84" text-anchor="middle" class="math" font-size="11.5">t ~ U(t<tspan dy="2.5" font-size="8" font-style="normal">0</tspan><tspan dy="-2.5">, t</tspan><tspan dy="2.5" font-size="8" font-style="normal">max</tspan><tspan dy="-2.5">)</tspan></text>
  <line x1="736" y1="88" x2="736" y2="99" stroke="#222" stroke-width="1.3" marker-end="url(#arr-k)"/>
  <line x1="747" y1="112" x2="764" y2="112" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="770" y="54" width="116" height="116" fill="#fff" stroke="#4A90D9" stroke-width="2.2"/>
  <image href="{noisy_a_uri}" x="772" y="56" width="112" height="112"/>

  <!-- Noise Injection B -->
  <line x1="696" y1="266" x2="722" y2="266" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <circle cx="736" cy="266" r="11" fill="#fff" stroke="#222" stroke-width="1.8"/>
  <line x1="725" y1="266" x2="747" y2="266" stroke="#222" stroke-width="1.6"/>
  <line x1="736" y1="255" x2="736" y2="277" stroke="#222" stroke-width="1.6"/>
  <line x1="736" y1="292" x2="736" y2="279" stroke="#222" stroke-width="1.3" marker-end="url(#arr-k)"/>
  <text x="736" y="305" text-anchor="middle" class="math" font-size="11.5">ε ~ N(<tspan font-style="normal">0</tspan>, I)</text>
  <text x="736" y="319" text-anchor="middle" class="math" font-size="11.5">t ~ U(t<tspan dy="2.5" font-size="8" font-style="normal">0</tspan><tspan dy="-2.5">, t</tspan><tspan dy="2.5" font-size="8" font-style="normal">max</tspan><tspan dy="-2.5">)</tspan></text>
  <line x1="747" y1="266" x2="764" y2="266" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="770" y="208" width="116" height="116" fill="#fff" stroke="#5DAE8B" stroke-width="2.2"/>
  <image href="{noisy_b_uri}" x="772" y="210" width="112" height="112"/>

  <!-- Frozen Diffusion Hourglass A -->
  <line x1="886" y1="112" x2="914" y2="112" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <polygon points="920,74 965,86 1010,74 1010,150 965,138 920,150" fill="#efefef" stroke="#8a8a8a" stroke-width="1.6"/>
  <text x="965" y="108" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600">Frozen</text>
  <text x="965" y="124" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600">Diffusion</text>
  <text x="965" y="54" text-anchor="middle" class="prompt">"a lotus flower"</text>
  <line x1="965" y1="60" x2="965" y2="81" stroke="#222" stroke-width="1.5" marker-end="url(#arr-k)"/>
  <line x1="1010" y1="112" x2="1038" y2="112" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="1044" y="54" width="116" height="116" fill="#fff" stroke="#4A90D9" stroke-width="2.2"/>
  <image href="{pred_a_uri}" x="1046" y="56" width="112" height="112"/>

  <!-- Frozen Diffusion Hourglass B -->
  <line x1="886" y1="266" x2="914" y2="266" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <polygon points="920,228 965,240 1010,228 1010,304 965,292 920,304" fill="#efefef" stroke="#8a8a8a" stroke-width="1.6"/>
  <text x="965" y="262" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600">Frozen</text>
  <text x="965" y="278" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600">Diffusion</text>
  <text x="965" y="208" text-anchor="middle" class="prompt">"a sitting cat"</text>
  <line x1="965" y1="214" x2="965" y2="235" stroke="#222" stroke-width="1.5" marker-end="url(#arr-k)"/>
  <line x1="1010" y1="266" x2="1038" y2="266" stroke="#222" stroke-width="1.8" marker-end="url(#arr-k)"/>
  <rect x="1044" y="208" width="116" height="116" fill="#fff" stroke="#5DAE8B" stroke-width="2.2"/>
  <image href="{pred_b_uri}" x="1046" y="210" width="112" height="112"/>

  <!-- Red Dashed SDS Loss Feedback Arrows -->
  <path d="M 1102 54 L 1102 28 L 736 28 L 736 52" fill="none" stroke="#d9534f" stroke-width="2.2" stroke-dasharray="8,5" marker-end="url(#arr-r)"/>
  <rect x="880" y="12" width="96" height="26" rx="4" fill="#f5f5f5"/>
  <text x="928" y="31" text-anchor="middle" class="math" font-size="14.5" fill="#c9302c">
    L<tspan dy="-5" font-size="9.5" font-style="normal">thin</tspan><tspan dx="-17" dy="8.5" font-size="8.5" font-style="normal">SDS</tspan>
  </text>

  <path d="M 1102 324 L 1102 350 L 736 350 L 736 326" fill="none" stroke="#d9534f" stroke-width="2.2" stroke-dasharray="8,5" marker-end="url(#arr-r)"/>
  <rect x="866" y="336" width="120" height="26" rx="4" fill="#f5f5f5"/>
  <text x="926" y="355" text-anchor="middle" class="math" font-size="14.5" fill="#c9302c">
    w<tspan dy="3.5" font-size="9" font-style="normal">B</tspan><tspan dy="-3.5"> L</tspan><tspan dy="-5" font-size="9.5" font-style="normal">bold</tspan><tspan dx="-19" dy="8.5" font-size="8.5" font-style="normal">SDS</tspan>
  </text>

  <!-- Bottom Gradient & Topology Regularizer Return Path -->
  <path d="M 885 390 L 312 390 L 312 282" fill="none" stroke="#222" stroke-width="2.2" stroke-dasharray="8,5" marker-end="url(#arr-k)"/>
  <rect x="616" y="375" width="196" height="30" rx="7" fill="#fff" stroke="#222" stroke-width="1.8"/>
  <text x="714" y="395" text-anchor="middle" class="lbl" font-size="11.5" font-weight="700">Annealed SDS (t<tspan dy="3" font-size="8.5">max</tspan><tspan dy="-3">: 0.95→0.55)</tspan></text>

  <text x="464" y="382" text-anchor="middle" class="lbl" font-size="12.5" font-weight="600">Update Γ (Adam)</text>
  <rect x="892" y="376" width="328" height="28" rx="4" fill="#f5f5f5"/>
  <text x="1056" y="396" text-anchor="middle" class="math" font-size="13.5" fill="#c9302c">
    L = L<tspan dy="-4.5" font-size="9" font-style="normal">thin</tspan><tspan dy="4.5"> + w</tspan><tspan dy="3.5" font-size="9" font-style="normal">B</tspan><tspan dy="-3.5">L</tspan><tspan dy="-4.5" font-size="9" font-style="normal">bold</tspan><tspan dy="4.5" fill="#E07B39"> + λ</tspan><tspan dy="3.5" font-size="9" font-style="normal" fill="#E07B39">l</tspan><tspan dy="-3.5" fill="#E07B39">L</tspan><tspan dy="3.5" font-size="9" font-style="normal" fill="#E07B39">leak</tspan><tspan dy="-3.5" fill="#E07B39"> + λ</tspan><tspan dy="3.5" font-size="9" font-style="normal" fill="#E07B39">g</tspan><tspan dy="-3.5" fill="#E07B39">L</tspan><tspan dy="3.5" font-size="9" font-style="normal" fill="#E07B39">gap</tspan><tspan dy="-3.5" fill="#E07B39"> + L</tspan><tspan dy="3.5" font-size="9" font-style="normal" fill="#E07B39">geo</tspan>
  </text>
</svg>
'''
    ET.fromstring(svg)  # Fail fast if any invalid XML entity exists
    out = PAGE_DIR / "method_pipeline.svg"
    out.write_text(svg, encoding="utf-8")
    print(f"Wrote valid XML {out} ({len(svg) // 1024} KB)")


if __name__ == "__main__":
    main()
