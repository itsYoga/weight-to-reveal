"""Fast CPU/MPS unit tests for the clean Weight to Reveal package (no GPU/downloads)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wtr.guidance import perp_component  # noqa: E402
from wtr.losses import FakeLeak, gap_band_loss, length_loss, repulsion_loss  # noqa: E402
from wtr.optimizer import ReparamVectorAdam  # noqa: E402
from wtr.sdf_renderer import anneal_tau, ink_to_rgb, render_sdf_views  # noqa: E402
from wtr.strokes import StrokeSet, init_strokes  # noqa: E402
from wtr.train import main as train_main  # noqa: E402
from wtr.eval_sweep import export_demo  # noqa: E402


def test_strokes_init_and_svg(tmp_path):
    for mode in ("gathered", "hatch", "scatter"):
        pts = init_strokes(mode, k=16, n=6, seed=42)
        assert pts.shape == (16, 6, 2)
        st = StrokeSet(pts)
        xy = st.sample_pixels(size=256, samples_per_stroke=12)
        assert xy.shape == (16, 12, 2)
    svg_path = tmp_path / "out.svg"
    StrokeSet(init_strokes("gathered", 8, 6, 0)).to_svg(3.5, path=svg_path)
    assert '<path d="M' in svg_path.read_text(encoding="utf-8")


def test_sdf_renderer_exact_monotonicity_and_gradients():
    xy = torch.tensor([
        [[30.0, 64.0], [98.0, 64.0]],
        [[30.0, 80.0], [98.0, 80.0]],
    ], requires_grad=True)
    thin, bold = render_sdf_views(xy, [3.0, 12.0], size=128, tau=1.5, softmin_beta=1.0)
    assert bool((bold >= thin - 1e-6).all())
    assert float(thin[72, 64].detach()) < 0.2
    assert float(bold[72, 64].detach()) > 0.8
    (thin.sum() + bold.sum()).backward()
    assert xy.grad is not None and torch.isfinite(xy.grad).all() and float(xy.grad.abs().sum()) > 0
    assert anneal_tau(0.0, 3.5, 0.7) > anneal_tau(1.0, 3.5, 0.7)


def test_reparam_vector_adam_smooths_updates():
    pts = init_strokes("gathered", k=4, n=6, seed=0)
    st = StrokeSet(pts)
    opt = ReparamVectorAdam(st.points, st.edges(), lr=0.01, lam=0.1)
    before = st.points.detach().clone()
    st.points.grad = torch.randn_like(st.points)
    opt.step()
    assert torch.isfinite(st.points).all()
    assert not torch.allclose(before, st.points)


def test_losses_and_perp_component():
    xy = StrokeSet(init_strokes("gathered", 8, 6, 0)).sample_pixels(size=256, samples_per_stroke=10)
    xy = xy.detach().requires_grad_(True)
    loss = gap_band_loss(xy, 2.0, 12.0) + repulsion_loss(xy, 8.0) + length_loss(xy)
    loss.backward()
    assert xy.grad is not None and torch.isfinite(xy.grad).all()

    ink = render_sdf_views(xy.detach(), [2.0], size=128, tau=1.0)[0]
    p_b = FakeLeak().prob_b(ink_to_rgb(ink), blur_sigma=4.0)
    assert float(p_b) > 0

    x, y = torch.randn(2, 4, 4, 4), torch.randn(2, 4, 4, 4)
    p = perp_component(x, y)
    assert float((p.flatten(1) * y.flatten(1)).sum(1).abs().max()) < 1e-3


def test_end_to_end_train_and_demo_export(tmp_path):
    run_dir = tmp_path / "runs" / "flower_cat"
    train_main([
        "--a", "a flower", "--b", "a cat",
        "--strokes", "8", "--stroke-points", "6", "--samples-per-stroke", "8",
        "--init", "gathered", "--renderer", "sdf", "--optimizer", "reparam",
        "--template", "sos", "--template-b", "silhouette",
        "--contrast-w", "1.0", "--contrast-mode", "anchored",
        "--leak-rel", "0.3", "--leak-blur", "6.0", "--leak-adaptive",
        "--steps", "4", "--warmup", "1", "--log-every", "2",
        "--fake-sds", "--out", str(run_dir),
    ])
    for fname in ("strokes.pt", "thin.svg", "bold.svg", "log.json", "status.json"):
        assert (run_dir / fname).exists(), fname
    demo = export_demo([run_dir], tmp_path / "demo")
    assert demo.exists() and "Weight to Reveal" in demo.read_text(encoding="utf-8")
