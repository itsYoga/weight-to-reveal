"""Interactive SVG 'Thicken it' demo exporter for Weight to Reveal runs.

Reads completed runs (strokes.pt) and generates a crisp, self-contained HTML viewer where
every card renders real vector SVG strokes with per-card and global stroke-weight sliders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .strokes import StrokeSet


def export_demo(run_dirs: list[Path], out_dir: Path, size: int = 512) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cards = []
    for d in run_dirs:
        pt = d / "strokes.pt"
        if not pt.exists():
            continue
        state = torch.load(pt, map_location="cpu", weights_only=False)
        a_args = state["args"]
        st = StrokeSet(state["points"])
        pts = st.sample_pixels(size=size, samples_per_stroke=32).tolist()
        cards.append({
            "name": d.name,
            "a": a_args.get("a", ""),
            "b": a_args.get("b", ""),
            "w_min": float(a_args.get("width", 3.5)),
            "w_max": float(a_args.get("width", 3.5)) * float(a_args.get("thick", 6.0)),
            "strokes": [[[round(x, 1), round(y, 1)] for x, y in s] for s in pts],
        })

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Weight to Reveal — Interactive Vector Demo</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #f6f6f4; color: #1a1a1a; margin: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .controls {{ display: flex; gap: 16px; align-items: center; margin: 16px 0 24px; flex-wrap: wrap; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 20px; }}
  .card {{ background: #fff; border-radius: 12px; padding: 14px; box-shadow: 0 2px 10px rgba(0,0,0,0.06); }}
  svg {{ width: 100%; height: auto; background: #fff; border: 1px solid #eee; border-radius: 8px; display: block; }}
  .meta {{ display: flex; justify-content: space-between; font-size: 13px; margin: 8px 0 4px; color: #555; }}
  input[type=range] {{ width: 100%; }}
</style>
</head>
<body>
  <h1>Weight to Reveal — Thicken it</h1>
  <div class="controls">
    <label>Global weight: <input id="gslider" type="range" min="0" max="1" step="0.01" value="0" style="width:200px"></label>
    <button id="playBtn">Auto Thicken</button>
    <label><input id="showAns" type="checkbox" checked> Show answers</label>
  </div>
  <div class="grid" id="grid"></div>
<script>
const CARDS = {json.dumps(cards)};
const grid = document.getElementById("grid");
const sliders = [];
CARDS.forEach((c, idx) => {{
  const card = document.createElement("div");
  card.className = "card";
  const polys = c.strokes.map(s => `<polyline points="${{s.map(p => p.join(',')).join(' ')}}" />`).join("");
  card.innerHTML = `
    <svg viewBox="0 0 {size} {size}"><g id="g${{idx}}" fill="none" stroke="#000" stroke-width="${{c.w_min}}" stroke-linecap="round" stroke-linejoin="round">${{polys}}</g></svg>
    <div class="meta"><span class="ans">${{c.a}} &rarr; ${{c.b}}</span><span id="w${{idx}}">${{c.w_min.toFixed(1)}} px</span></div>
    <input id="s${{idx}}" type="range" min="0" max="1" step="0.01" value="0">
  `;
  grid.appendChild(card);
  const sl = card.querySelector(`#s${{idx}}`);
  const g = card.querySelector(`#g${{idx}}`);
  const lbl = card.querySelector(`#w${{idx}}`);
  const setT = (t) => {{
    const w = c.w_min + t * (c.w_max - c.w_min);
    g.setAttribute("stroke-width", w.toFixed(2));
    lbl.textContent = w.toFixed(1) + " px";
    sl.value = t;
  }};
  sl.addEventListener("input", () => setT(parseFloat(sl.value)));
  sliders.push(setT);
}});
document.getElementById("gslider").addEventListener("input", (e) => {{
  const t = parseFloat(e.target.value);
  sliders.forEach(fn => fn(t));
}});
document.getElementById("showAns").addEventListener("change", (e) => {{
  document.querySelectorAll(".ans").forEach(el => el.style.visibility = e.target.checked ? "visible" : "hidden");
}});
let playing = false, phase = 0;
document.getElementById("playBtn").addEventListener("click", (e) => {{
  playing = !playing;
  e.target.textContent = playing ? "Pause" : "Auto Thicken";
}});
function tick() {{
  if (playing) {{
    phase += 0.015;
    const t = 0.5 - 0.5 * Math.cos(phase);
    document.getElementById("gslider").value = t;
    sliders.forEach(fn => fn(t));
  }}
  requestAnimationFrame(tick);
}}
tick();
</script>
</body>
</html>
"""
    index = out_dir / "index.html"
    index.write_text(html, encoding="utf-8")
    return index


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory containing completed run subfolders")
    ap.add_argument("--out", required=True, help="output directory for index.html")
    args = ap.parse_args(argv)
    dirs = sorted(p for p in Path(args.runs).iterdir() if p.is_dir())
    out = export_demo(dirs, Path(args.out))
    print(f"Wrote interactive demo: {out}")


if __name__ == "__main__":
    main()
