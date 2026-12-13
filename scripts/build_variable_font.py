#!/usr/bin/env python3
"""Compile Weight-to-Reveal SVG cubic Bézier skeletons into a real OpenType Variable Font (wght 100..900).

Each cubic Bézier stroke is expanded into a fixed-topology smooth rounded-cap capsule contour at
both wght=100 (r = thin/2) and wght=900 (r = bold/2). Because vertex count and winding order are
identical across masters, OpenType gvar interpolates every vertex linearly along its exact stroke
normal — giving hardware-accelerated Minkowski stroke-weight dilation natively via CSS font-weight!
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

from fontTools.designspaceLib import AxisDescriptor, DesignSpaceDocument, SourceDescriptor
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont
from fontTools.varLib import build as varlib_build

ROOT = Path(__file__).resolve().parent.parent
DATA_JS = ROOT / "docs" / "data.js"
OUT_TTF = ROOT / "docs" / "WeightToReveal-VF.ttf"
OUT_WOFF2 = ROOT / "docs" / "WeightToReveal-VF.woff2"

UPM = 1000
SCALE = UPM / 512.0  # Map 512x512 SVG canvas into 1000 UPM em-square (y flipped, baseline at 100)
Y_BASELINE_OFFSET = 900.0


def parse_cubic_path(d: str) -> list[tuple[float, float]]:
    """Parse 'M x0,y0 C x1,y1 x2,y2 x3,y3' (or polyline fallback) into sampled centerline points."""
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", d)]
    if "C" in d and len(nums) >= 8:
        x0, y0, x1, y1, x2, y2, x3, y3 = nums[:8]
        pts = []
        n = 14
        for i in range(n + 1):
            t = i / n
            mt = 1.0 - t
            x = mt**3 * x0 + 3 * mt**2 * t * x1 + 3 * mt * t**2 * x2 + t**3 * x3
            y = mt**3 * y0 + 3 * mt**2 * t * y1 + 3 * mt * t**2 * y2 + t**3 * y3
            pts.append((x, y))
        return pts
    # Fallback polyline
    pts = [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
    return pts


def stroke_capsule_contour(pts: list[tuple[float, float]], radius: float, cap_steps: int = 4) -> list[tuple[int, int]]:
    """Expand a centerline polyline into a clockwise TrueType contour of fixed vertex count."""
    n = len(pts)
    if n < 2:
        return []
    # Compute smooth tangents & unit normals in SVG coords
    tangents: list[tuple[float, float]] = []
    for i in range(n):
        if i == 0:
            dx, dy = pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]
        elif i == n - 1:
            dx, dy = pts[-1][0] - pts[-2][0], pts[-1][1] - pts[-2][1]
        else:
            dx, dy = pts[i + 1][0] - pts[i - 1][0], pts[i + 1][1] - pts[i - 1][1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            dx, dy, L = 1.0, 0.0, 1.0
        tangents.append((dx / L, dy / L))

    normals = [(-ty, tx) for (tx, ty) in tangents]

    outline_svg: list[tuple[float, float]] = []
    # Forward side (+n)
    for (x, y), (nx, ny) in zip(pts, normals):
        outline_svg.append((x + nx * radius, y + ny * radius))

    # End semicircular cap around pts[-1]
    ex, ey = pts[-1]
    ang_end = math.atan2(normals[-1][1], normals[-1][0])
    for k in range(1, cap_steps):
        a = ang_end - math.pi * (k / cap_steps)
        outline_svg.append((ex + math.cos(a) * radius, ey + math.sin(a) * radius))

    # Backward side (-n)
    for (x, y), (nx, ny) in zip(reversed(pts), reversed(normals)):
        outline_svg.append((x - nx * radius, y - ny * radius))

    # Start semicircular cap around pts[0]
    sx, sy = pts[0]
    ang_start = math.atan2(-normals[0][1], -normals[0][0])
    for k in range(1, cap_steps):
        a = ang_start - math.pi * (k / cap_steps)
        outline_svg.append((sx + math.cos(a) * radius, sy + math.sin(a) * radius))

    # Convert to TrueType integer font coordinates (y-up)
    tt_pts = [(int(round(x * SCALE)), int(round(Y_BASELINE_OFFSET - y * SCALE))) for (x, y) in outline_svg]

    # Ensure clockwise orientation (positive shoelace area in y-up -> reverse; TrueType filled = CW = negative area)
    area2 = 0
    m = len(tt_pts)
    for i in range(m):
        x1, y1 = tt_pts[i]
        x2, y2 = tt_pts[(i + 1) % m]
        area2 += (x1 * y2 - x2 * y1)
    if area2 > 0:
        tt_pts.reverse()
    return tt_pts


def build_master_ttf(items: list[dict], use_bold: bool, out_path: Path) -> None:
    glyph_order = [".notdef", "space"]
    cmap: dict[int, str] = {0x20: "space"}
    # Map items to uppercase letters A, B, C, ... (and lowercase a, b, c, ...)
    for idx, it in enumerate(items):
        gname = f"glyph_{idx}"
        glyph_order.append(gname)
        cmap[ord("A") + idx] = gname
        cmap[ord("a") + idx] = gname

    fb = FontBuilder(UPM, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)

    glyf: dict = {}
    metrics: dict[str, tuple[int, int]] = {}

    # Empty .notdef and space
    pen = TTGlyphPen(None)
    glyf[".notdef"] = pen.glyph()
    metrics[".notdef"] = (600, 0)

    pen = TTGlyphPen(None)
    glyf["space"] = pen.glyph()
    metrics["space"] = (400, 0)

    for idx, it in enumerate(items):
        gname = f"glyph_{idx}"
        radius = (it["bold"] if use_bold else it["thin"]) * 0.5
        pen = TTGlyphPen(None)
        for d in it["paths"]:
            pts = parse_cubic_path(d)
            contour = stroke_capsule_contour(pts, radius=radius, cap_steps=4)
            if len(contour) < 3:
                continue
            pen.moveTo(contour[0])
            for pt in contour[1:]:
                pen.lineTo(pt)
            pen.closePath()
        glyf[gname] = pen.glyph()
        metrics[gname] = (UPM, 0)

    fb.setupGlyf(glyf)
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=900, descent=-100)
    fb.setupNameTable({
        "familyName": "WeightToReveal",
        "styleName": "Black" if use_bold else "Thin",
    })
    fb.setupOS2(
        sTypoAscender=900,
        sTypoDescender=-100,
        usWinAscent=950,
        usWinDescent=150,
        usWeightClass=900 if use_bold else 100,
    )
    fb.setupPost()
    fb.save(str(out_path))


def main() -> None:
    txt = DATA_JS.read_text()
    m = re.search(r"const DEMO_ITEMS\s*=\s*(\[.*\]);", txt, re.S)
    if not m:
        raise RuntimeError(f"Could not parse DEMO_ITEMS from {DATA_JS}")
    items = json.loads(m.group(1))
    print(f"Building Variable Font for {len(items)} glyphs:", [it["name"] for it in items])

    tmp_dir = Path("/tmp/wtr_vf_build")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    thin_ttf = tmp_dir / "WTR-Thin.ttf"
    bold_ttf = tmp_dir / "WTR-Black.ttf"

    build_master_ttf(items, use_bold=False, out_path=thin_ttf)
    build_master_ttf(items, use_bold=True, out_path=bold_ttf)

    ds = DesignSpaceDocument()
    axis = AxisDescriptor(
        tag="wght",
        name="Weight",
        minimum=100,
        default=100,
        maximum=900,
    )
    ds.addAxis(axis)

    s_thin = SourceDescriptor(
        path=str(thin_ttf),
        familyName="WeightToReveal",
        styleName="Thin",
        location={"Weight": 100},
        copyLib=True,
        copyInfo=True,
        copyGroups=True,
        copyFeatures=True,
    )
    s_bold = SourceDescriptor(
        path=str(bold_ttf),
        familyName="WeightToReveal",
        styleName="Black",
        location={"Weight": 900},
    )
    ds.addSource(s_thin)
    ds.addSource(s_bold)

    vf, _, _ = varlib_build(ds)
    vf.save(str(OUT_TTF))
    # Also save compressed WOFF2 for instant web loading
    vf_woff = TTFont(str(OUT_TTF))
    vf_woff.flavor = "woff2"
    vf_woff.save(str(OUT_WOFF2))

    print(f"Wrote {OUT_TTF} ({OUT_TTF.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {OUT_WOFF2} ({OUT_WOFF2.stat().st_size / 1024:.1f} KB)")
    print("Character mapping:", {chr(ord('A') + i): it['name'] for i, it in enumerate(items)})


if __name__ == "__main__":
    main()
