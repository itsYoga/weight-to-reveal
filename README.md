<div align="center">

# Weight to Reveal

### Semantic Vector Illusions via Differentiable Stroke-Weight Topology

**YuJia Liang**

[![Project Page](https://img.shields.io/badge/Project_Page-Interactive_Demo-1e5fa8?style=for-the-badge)](https://itsyoga.github.io/weight-to-reveal/)
[![Variable Font](https://img.shields.io/badge/OpenType_VF-wght_100–900-1b7a5a?style=for-the-badge)](https://itsyoga.github.io/weight-to-reveal/#varfont)
[![Python](https://img.shields.io/badge/Python-3.10+-3776ab?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-555555?style=for-the-badge)](./LICENSE)

<br/>

<p>
  <img src="assets/lotus_cat.png" width="48%" alt="Lotus Flower to Sitting Cat"/>
  &nbsp;
  <img src="assets/tree_deer.png" width="48%" alt="Bare Tree to Deer"/>
</p>
<p>
  <img src="assets/feathers_swan.png" width="48%" alt="Delicate Feathers to Graceful Swan"/>
  &nbsp;
  <img src="assets/coral_octopus.png" width="48%" alt="Branching Coral to Octopus"/>
</p>

<em>One fixed 2D vector skeleton (36 cubic Bézier curves) transforms into a completely different image purely by uniformly thickening its stroke width—no strokes added, removed, or moved.</em>

</div>

---

## Highlights

- **Pure Stroke-Weight Illusion Operator**: Unlike spatial-transform illusions (*Visual Anagrams*) or sequential stroke addition (*Stroke of Surprise*), both concepts share the **exact same 2D vector skeleton** $\Gamma$, differing only by uniform stroke radius $r_A < r_B$.
- **Unified Distance-Field Soft Rasterization**: Evaluates the unsigned distance field $d_\Gamma(\mathbf{x})$ once and renders both thin and bold views via differentiable level-set thresholding $I_r(\mathbf{x}) = \sigma((r - d_\Gamma(\mathbf{x}))/\tau)$—preserving interior gradients even after thick strokes fuse.
- **Direct 4-Point Cubic Béziers + Annealed SDS + Low-Pass Anti-Leak**: Produces long, fluid, artist-grade vector curves with zero silhouette leakage into the thin sketch.
- **Native OpenType Variable Font Compiler**: Compiles optimized skeletons directly into a real `.ttf` / `.woff2` Variable Font (`wght` axis `100–900`), enabling hardware-accelerated stroke-weight illusions via standard CSS `font-weight`.

👉 **Try the live interactive SVG slider & Variable Font playground:** [**itsyoga.github.io/weight-to-reveal**](https://itsyoga.github.io/weight-to-reveal/)

---

## Method Pipeline

<p align="center">
  <img src="docs/method_pipeline.svg" width="100%" alt="Weight to Reveal Method Pipeline"/>
</p>

Given $K = 36$ direct 4-point cubic Bézier curves $\Gamma = \{s_1, \dots, s_K\}$ initialized centrally as neutral gathered arcs, we jointly optimize thin ($r_A$) and bold ($r_B$) views with frozen Stable Diffusion SDS (with second-half $t_{\max}$ annealing $0.95 \to 0.55$), balanced bold weighting ($w_B = 0.85$), a low-pass CLIP anti-leak penalty $\mathcal{L}_{\text{leak}}$, Gap-Band topology control $\mathcal{L}_{\text{gap}}$, and min-length / canvas-margin regularizers $\mathcal{L}_{\text{geo}}$:

$$\mathcal{L}(\Gamma) = \mathcal{L}_{\text{SDS}}^{\text{thin}}(I_{r_A}, y_A) + w_B\,\mathcal{L}_{\text{SDS}}^{\text{bold}}(I_{r_B}, y_B) + \lambda_{\text{leak}}\mathcal{L}_{\text{leak}}(G_\sigma * I_{r_A}, y_B) + \lambda_{\text{gap}}\mathcal{L}_{\text{gap}}(\Gamma) + \mathcal{L}_{\text{geo}}(\Gamma)$$

---

## Installation

```bash
git clone https://github.com/itsYoga/weight-to-reveal.git
cd weight-to-reveal
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

> Tested with Python 3.10+, PyTorch 2.x + CUDA (single RTX 3090 24GB uses ~12 GB VRAM; ~15 min per 1,350-step illusion).

---

## Quickstart

### 1. Optimize a Single Illusion Pair

```bash
python -m wtr.train \
  --a "a blooming lotus flower" \
  --b "a sitting cat" \
  --out runs/lotus_cat \
  --strokes 36 --stroke-points 4 --samples-per-stroke 16 \
  --init gathered --width 3.2 --thick 8.5 \
  --renderer sdf --sdf-softmin 1.0 \
  --optimizer adam --lr 0.004 \
  --sds sds --t-max 0.95 --t-max-end 0.55 \
  --template sos --template-b silhouette --negative sos \
  --bold-weight 0.85 --leak-rel 0.12 --leak-blur 6.0 \
  --band-rel 0.02 --min-len-rel 0.04 --min-len 0.16 --margin-rel 0.06 \
  --steps 1500
```

Outputs `thin.svg`, `bold.svg`, `strokes.pt`, and optimization frames under `runs/lotus_cat/`.

### 2. Run a Multi-Pair Batch

```bash
python -m wtr.batch --config configs/batch5_v7.json --out runs/batch5_v7 --budget-min 62
```

### 3. Compile Skeletons into a Real OpenType Variable Font

```bash
python scripts/build_variable_font.py
```

Generates `docs/WeightToReveal-VF.ttf` and `docs/WeightToReveal-VF.woff2` with a continuous `wght` (`100–900`) axis.

### 4. Run Unit Tests

```bash
pytest -q tests
```

---

## Repository Structure

```text
weight-to-reveal/
├── wtr/                        # Clean-room differentiable stroke-weight optimization package
│   ├── strokes.py              # Direct 4-pt cubic Bézier parameterization & SVG export
│   ├── renderer.py             # Unified unsigned distance-field (SDF) soft rasterizer
│   ├── guidance.py             # Frozen Stable Diffusion SDS/NFSD & low-pass CLIP anti-leak
│   ├── losses.py               # Gap-Band topology, min-length, margin, and curvature losses
│   ├── train.py                # Single-pair optimization entrypoint
│   └── batch.py                # Multi-pair batch runner
├── configs/                    # Reproducible v7 experiment configs
├── scripts/
│   └── build_variable_font.py  # Fixed-topology OpenType Variable Font (fvar/gvar) compiler
├── tests/                      # Geometry, renderer, and loss unit tests
├── docs/                       # Live GitHub Pages interactive demo, 1080p teaser & VF font
└── assets/                     # Visual previews
```

---

## Acknowledgments

This project builds on insights from differentiable vector sketching and diffusion-guided optical illusions, including *Score Distillation Sampling* (Poole et al.), *Factorized Diffusion* (Geng et al., ECCV 2024), and *Stroke of Surprise* (2026).

---

## License

Released under the [MIT License](./LICENSE).
