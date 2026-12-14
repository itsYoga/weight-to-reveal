"""Build crisp vector 5-column ablation figure (ablation_v7.svg) matching page design."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = Path(__file__).resolve().parent


def extract_paths(svg_path: Path) -> tuple[str, list[str]]:
    txt = svg_path.read_text(encoding="utf-8")
    m = re.search(r'stroke-width="([^"]+)"', txt)
    sw = m.group(1) if m else "4.0"
    paths = re.findall(r'<path d="([^"]+)"', txt)
    return sw, paths


def main() -> None:
    cols = [
        (
            "Full Method (Ours)",
            "Clean lotus · solid cat",
            ROOT / "runs/gputw_batch5_v7/v7_lotus_cat",
            True,
        ),
        (
            "w/o Anti-Leak",
            "Cat ears &amp; tail leak",
            ROOT / "runs/gputw_ablation_v7/abl_no_leak",
            False,
        ),
        (
            "w/o Gap-Band",
            "Ragged back hole",
            ROOT / "runs/gputw_ablation_v7/abl_no_gapband",
            False,
        ),
        (
            'w/o <tspan font-style="italic">t</tspan><tspan dy="3" font-size="10">max</tspan><tspan dy="-3"> Anneal</tspan>',
            "Softer A &amp; B detail",
            ROOT / "runs/gputw_ablation_v7/abl_no_anneal",
            False,
        ),
        (
            "Bold-Only Baseline",
            "Cat outline when thin",
            ROOT / "runs/gputw_ablation_v7/base_single_bold",
            False,
        ),
    ]

    W, H = 1140, 496
    left_pad = 64
    top_pad = 66
    cell = 196
    gap_x = 16
    gap_y = 16
    scale = cell / 512.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        "  <defs>",
        "    <style>",
        '      .h1 { font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 14px; font-weight: 700; fill: #141413; }',
        '      .h2 { font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 11.5px; font-weight: 500; fill: #6b6963; }',
        '      .rowlbl { font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; font-size: 12px; font-weight: 700; letter-spacing: 0.04em; }',
        "    </style>",
        "  </defs>",
        f'  <rect width="{W}" height="{H}" rx="16" fill="#faf9f6"/>',
        # Row labels rotated vertically on the left
        f'  <text x="26" y="{top_pad + cell / 2}" text-anchor="middle" class="rowlbl" fill="#2c5282" transform="rotate(-90 26 {top_pad + cell / 2})">THIN VIEW · A</text>',
        f'  <text x="26" y="{top_pad + cell + gap_y + cell / 2}" text-anchor="middle" class="rowlbl" fill="#276749" transform="rotate(-90 26 {top_pad + cell + gap_y + cell / 2})">BOLD VIEW · B</text>',
    ]

    for idx, (title, subtitle, run_dir, highlight) in enumerate(cols):
        x0 = left_pad + idx * (cell + gap_x)
        cx = x0 + cell / 2

        if highlight:
            parts.append(
                f'  <rect x="{x0 - 6}" y="12" width="{cell + 12}" height="{H - 22}" rx="12" '
                f'fill="#ffffff" stroke="#141413" stroke-width="1.5"/>'
            )

        parts.append(f'  <text x="{cx:.1f}" y="34" text-anchor="middle" class="h1">{title}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="52" text-anchor="middle" class="h2">{subtitle}</text>')

        for row_idx, fname in enumerate(("thin.svg", "bold.svg")):
            y0 = top_pad + row_idx * (cell + gap_y)
            sw, path_ds = extract_paths(run_dir / fname)
            clip_id = f"clip_{idx}_{row_idx}"
            stroke_col = "#141413"
            border_col = "#d8d5cc" if not highlight else "#c9c5ba"

            parts.append(f'  <clipPath id="{clip_id}"><rect x="0" y="0" width="512" height="512" rx="18"/></clipPath>')
            parts.append(
                f'  <g transform="translate({x0:.1f},{y0:.1f}) scale({scale:.6f})">'
            )
            parts.append(
                f'    <rect x="0" y="0" width="512" height="512" rx="18" fill="#ffffff" stroke="{border_col}" stroke-width="{1.2 / scale:.2f}"/>'
            )
            parts.append(
                f'    <g clip-path="url(#{clip_id})" fill="none" stroke="{stroke_col}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">'
            )
            for d in path_ds:
                parts.append(f'      <path d="{d}"/>')
            parts.append("    </g>")
            parts.append("  </g>")

    parts.append("</svg>")
    out = PAGE / "ablation_v7.svg"
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
