"""Clean-room 2D vector stroke representations for Weight to Reveal.

Supports K independent clamped cubic B-spline strokes (default, Stroke-of-Surprise style)
or a single continuous curve (K=1). Coordinates live in [-1, 1]^2 and map to [0, size]^2 pixels.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

# Uniform cubic B-spline -> cubic Bezier conversion matrix (exact, standard textbook basis).
M_CUBIC = torch.tensor([
    [1 / 6, 4 / 6, 1 / 6, 0.0],
    [0.0, 4 / 6, 2 / 6, 0.0],
    [0.0, 2 / 6, 4 / 6, 0.0],
    [0.0, 1 / 6, 4 / 6, 1 / 6],
], dtype=torch.float32)


def gathered_init(k: int, n: int, seed: int = 0, box: float = 0.38, length: float = 0.20) -> torch.Tensor:
    """Smooth gathered initialization: K gently curved short arcs anchored in [-box, box]^2.

    Replaces jagged random walks with smooth parabolic arcs so strokes start C^2-clean
    and ReparamVectorAdam preserves smooth trajectories throughout optimization.
    """
    g = torch.Generator().manual_seed(seed)
    c = (torch.rand(k, 2, generator=g) * 2 - 1) * box
    th = torch.rand(k, generator=g) * math.pi
    bend = (torch.rand(k, generator=g) - 0.5) * 0.12
    s = torch.linspace(-0.5, 0.5, n)
    d = torch.stack([th.cos(), th.sin()], -1)
    nrm = torch.stack([-th.sin(), th.cos()], -1)
    pts = (c[:, None] + length * s[None, :, None] * d[:, None]
           + (bend[:, None] * (1 - 4 * s ** 2))[..., None] * nrm[:, None])
    return pts.clamp(-0.9, 0.9)


def scatter_init(k: int, n: int, seed: int = 0, length: float = 0.22) -> torch.Tensor:
    """K short gently curved strokes scattered across [-0.35, 0.35] x [-0.4, 0.4]."""
    g = torch.Generator().manual_seed(seed)
    c = (torch.rand(k, 2, generator=g) - 0.5) * torch.tensor([0.7, 0.8])
    th = torch.rand(k, generator=g) * math.pi
    bend = (torch.rand(k, generator=g) - 0.5) * 0.15
    s = torch.linspace(-0.5, 0.5, n)
    d = torch.stack([th.cos(), th.sin()], -1)
    nrm = torch.stack([-th.sin(), th.cos()], -1)
    return (c[:, None] + length * s[None, :, None] * d[:, None]
            + (bend[:, None] * (1 - 4 * s ** 2))[..., None] * nrm[:, None])


def hatch_init(k: int, n: int, seed: int = 0) -> torch.Tensor:
    """K horizontal hatching strokes (or 1 boustrophedon zig-zag if k=1) whose spacing sits
    between thin and bold stroke widths so thickening can fuse them into solid silhouettes."""
    g = torch.Generator().manual_seed(seed)
    if k == 1:
        rows = 12
        u = torch.linspace(0, rows, n)
        row = u.floor().clamp(max=rows - 1)
        frac = u - row
        x = 0.35 * torch.where(row % 2 == 0, 2 * frac - 1, 1 - 2 * frac)
        y = -0.42 + 0.84 * (row + frac.clamp(0.9, 1.0) - 0.9) / rows
        x = x + 0.01 * torch.randn(n, generator=g)
        y = y + 0.01 * torch.randn(n, generator=g)
        return torch.stack([x, y], -1).unsqueeze(0)
    y = torch.linspace(-0.42, 0.42, k)[:, None].expand(k, n)
    x = torch.linspace(-0.35, 0.35, n)[None].expand(k, n)
    x = x + 0.01 * torch.randn(k, n, generator=g)
    y = y + 0.01 * torch.randn(k, n, generator=g)
    return torch.stack([x, y], -1)


def contour_init_from_image(img, k: int, n: int, seed: int = 0) -> torch.Tensor:
    """Extract K long, connected smooth strokes along the silhouette boundary and interior of a PIL image.

    Produces artist-like continuous curves instead of scattered matchsticks.
    """
    import numpy as np
    from scipy.ndimage import binary_erosion, distance_transform_edt

    gray = np.asarray(img.convert("L").resize((256, 256)), dtype=np.float32) / 255.0
    # Dark ink mask (adaptive fallback if image is bright)
    thresh = min(0.75, float(np.percentile(gray, 28)) + 0.12)
    mask = gray < thresh
    if mask.sum() < 120:
        return gathered_init(k, n, seed)

    # 1. Extract silhouette boundary pixels and trace long connected chains
    eroded = binary_erosion(mask, iterations=2)
    boundary = mask & (~eroded)
    by, bx = np.where(boundary)
    rng = np.random.default_rng(seed)

    chains: list[np.ndarray] = []
    k_contour = max(1, int(round(k * 0.65)))
    if len(bx) >= 20:
        pts_b = np.stack([bx, by], axis=-1).astype(np.float32)  # [N, 2]
        used = np.zeros(len(pts_b), dtype=bool)
        target_len = max(18, len(pts_b) // max(k_contour, 1))
        for _ in range(k_contour * 3):
            if len(chains) >= k_contour:
                break
            avail = np.where(~used)[0]
            if len(avail) < 8:
                break
            cur = int(avail[rng.integers(len(avail))])
            chain = [cur]
            used[cur] = True
            for _step in range(target_len):
                avail2 = np.where(~used)[0]
                if len(avail2) == 0:
                    break
                d2 = ((pts_b[avail2] - pts_b[cur]) ** 2).sum(axis=-1)
                j = int(np.argmin(d2))
                if d2[j] > 28.0:  # jump > ~5.3 px -> end chain cleanly
                    break
                cur = int(avail2[j])
                used[cur] = True
                chain.append(cur)
            if len(chain) >= 8:
                chains.append(pts_b[chain])

    # 2. Fill remaining strokes as smooth interior arcs inside the silhouette mask
    iy, ix = np.where(mask)
    dist = distance_transform_edt(mask)
    weights = dist[iy, ix] + 0.5
    weights = weights / weights.sum()
    pts_i = np.stack([ix, iy], axis=-1).astype(np.float32)

    strokes_out = []
    for ch in chains[:k]:
        idx = np.linspace(0, len(ch) - 1, n)
        resamp = np.stack([np.interp(idx, np.arange(len(ch)), ch[:, c]) for c in range(2)], axis=-1)
        strokes_out.append((resamp / 128.0) - 1.0)

    while len(strokes_out) < k:
        c_idx = int(rng.choice(len(pts_i), p=weights))
        c = (pts_i[c_idx] / 128.0) - 1.0
        th = float(rng.uniform(0.0, math.pi))
        length = float(rng.uniform(0.24, 0.42))
        bend = float(rng.uniform(-0.08, 0.08))
        s = np.linspace(-0.5, 0.5, n, dtype=np.float32)
        d_vec = np.array([math.cos(th), math.sin(th)], dtype=np.float32)
        n_vec = np.array([-math.sin(th), math.cos(th)], dtype=np.float32)
        arc = c[None, :] + (length * s)[:, None] * d_vec[None, :] + (bend * (1.0 - 4.0 * s ** 2))[:, None] * n_vec[None, :]
        strokes_out.append(np.clip(arc, -0.82, 0.82))

    return torch.tensor(np.stack(strokes_out[:k], axis=0), dtype=torch.float32).clamp(-0.85, 0.85)


def init_strokes(mode: str, k: int, n: int, seed: int = 0) -> torch.Tensor:
    if mode == "gathered":
        return gathered_init(k, n, seed)
    if mode == "hatch":
        return hatch_init(k, n, seed)
    if mode == "scatter":
        return scatter_init(k, n, seed)
    raise ValueError(f"Unknown init mode: {mode!r}")


class StrokeSet(nn.Module):
    """K independent 2D clamped cubic B-spline strokes with n control points each.

    Parameter `points` has shape [K, n, 2] in [-1, 1]^2 (x right, y down in pixel mapping).
    """

    def __init__(self, points: torch.Tensor):
        super().__init__()
        assert points.dim() == 3 and points.shape[-1] == 2, f"Expected [K, n, 2], got {tuple(points.shape)}"
        assert points.shape[1] >= 4, "Cubic B-spline requires at least 4 control points per stroke"
        self.k, self.n = points.shape[0], points.shape[1]
        self.points = nn.Parameter(points.clone().float())
        self.register_buffer("M", M_CUBIC.clone())

    def sample_norm(self, samples_per_stroke: int = 24) -> torch.Tensor:
        """Sample curve positions in [-1, 1]^2. Returns [K, M, 2].

        Uses direct cubic Bezier evaluation when n == 4 (matching Stroke of Surprise for full
        endpoint reach and 1:1 SVG fidelity), and clamped cubic B-splines when n > 4.
        """
        p = self.points
        if self.n == 4:
            u = torch.linspace(0.0, 1.0, samples_per_stroke, device=p.device, dtype=p.dtype).unsqueeze(-1)
            v = 1.0 - u
            basis = torch.cat([v ** 3, 3 * u * v ** 2, 3 * u ** 2 * v, u ** 3], dim=-1)  # [M, 4]
            return (basis[None, :, :, None] * p[:, None, :, :]).sum(dim=2)  # [K, M, 2]
        p = torch.cat([p[:, :1], p, p[:, -1:]], dim=1)  # clamped endpoints -> [K, n+2, 2]
        seg = (p.unfold(1, 4, 1) @ self.M.T).transpose(2, 3)  # [K, S, 4, 2]
        s = seg.shape[1]
        t = torch.linspace(0.0, 1.0, samples_per_stroke, device=p.device, dtype=p.dtype)
        ts = t * s
        idx = ts.long().clamp(0, s - 1)
        u = (ts - idx.float()).unsqueeze(-1)
        v = 1.0 - u
        basis = torch.cat([v ** 3, 3 * u * v ** 2, 3 * u ** 2 * v, u ** 3], dim=-1)  # [M, 4]
        return (basis[None, :, :, None] * seg[:, idx]).sum(dim=2)  # [K, M, 2]

    def sample_pixels(self, size: int = 512, samples_per_stroke: int = 24) -> torch.Tensor:
        """Sample curve positions in pixel coordinates [0, size]^2. Returns [K, M, 2]."""
        pts = self.sample_norm(samples_per_stroke)
        return (pts + 1.0) * (0.5 * size)

    def curvature_loss(self) -> torch.Tensor:
        """Discrete second-difference bending energy on control points (encourages smooth strokes)."""
        d2 = self.points[:, 2:] - 2.0 * self.points[:, 1:-1] + self.points[:, :-2]
        return (d2 * d2).sum(dim=-1).mean()

    def edges(self) -> list[tuple[int, int]]:
        """Chain edges (i, i+1) inside each stroke for Laplacian preconditioning."""
        out = []
        for s in range(self.k):
            base = s * self.n
            for j in range(self.n - 1):
                out.append((base + j, base + j + 1))
        return out

    @torch.no_grad()
    def to_svg(self, stroke_width: float, size: int = 512, samples_per_stroke: int = 32,
               path: Path | None = None) -> str:
        """Export exact, resolution-independent cubic Bezier SVG paths with round caps and joins."""
        p = self.points.detach().float()
        if self.n == 4:
            seg = p.unsqueeze(1)  # [K, 1, 4, 2] direct cubic Bezier
        else:
            p_clamped = torch.cat([p[:, :1], p, p[:, -1:]], dim=1)
            seg = (p_clamped.unfold(1, 4, 1) @ self.M.T).transpose(2, 3)  # [K, S, 4, 2]
        seg_px = ((seg + 1.0) * (0.5 * size)).cpu()
        paths = []
        for s in range(self.k):
            segs = seg_px[s]
            x0, y0 = float(segs[0, 0, 0]), float(segs[0, 0, 1])
            cmds = [f"M{x0:.2f},{y0:.2f}"]
            for j in range(segs.shape[0]):
                c1x, c1y = float(segs[j, 1, 0]), float(segs[j, 1, 1])
                c2x, c2y = float(segs[j, 2, 0]), float(segs[j, 2, 1])
                ex, ey = float(segs[j, 3, 0]), float(segs[j, 3, 1])
                cmds.append(f"C{c1x:.2f},{c1y:.2f} {c2x:.2f},{c2y:.2f} {ex:.2f},{ey:.2f}")
            paths.append(f'  <path d="{" ".join(cmds)}" />')
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">\n'
            f'  <rect width="100%" height="100%" fill="#ffffff" />\n'
            f'  <g fill="none" stroke="#000000" stroke-width="{stroke_width:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round">\n'
            + "\n".join(paths)
            + "\n  </g>\n</svg>\n"
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(svg, encoding="utf-8")
        return svg
