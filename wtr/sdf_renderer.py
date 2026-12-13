"""Unified Distance-Field Soft Renderer (SDF) + diffvg wrapper for Weight to Reveal.

Core insight: thickening a 2D vector skeleton from half-width r_A to r_B is exact Minkowski
dilation of the curve's unsigned distance field d(x):
    ink(x; r, tau) = sigmoid((r - d(x)) / tau).

Computing d(x) once per step and rendering all stroke-weight views from the same field:
1. Guarantees exact monotonic containment A <= B and exact Minkowski geometry as tau -> 0.
2. Eliminates one-hot max-pool dilation artifacts and dead interior gradients via annealed tau.
3. Optional smooth-min (softmin_beta > 0) shares gradients smoothly across merging stroke junctions.
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

_DIFFVG_SEED = [0]


def _chunk_dist(p: torch.Tensor, a: torch.Tensor, ab: torch.Tensor, ab_len2: torch.Tensor,
                softmin_beta: float) -> torch.Tensor:
    pa = p[:, None, :] - a[None, :, :]
    u = ((pa * ab[None, :, :]).sum(dim=-1) / ab_len2[None, :]).clamp(0.0, 1.0)
    diff = pa - u[..., None] * ab[None, :, :]
    dist = (diff * diff).sum(dim=-1).clamp(min=1e-8).sqrt()
    if softmin_beta > 0:
        return -softmin_beta * torch.logsumexp(-dist / softmin_beta, dim=-1)
    return dist.min(dim=-1).values


def distance_field(xy: torch.Tensor, size: int = 512, softmin_beta: float = 0.0,
                   chunk: int = 8192) -> torch.Tensor:
    """Exact differentiable unsigned distance field d(x) [size, size] in pixels.

    xy: [K, M, 2] pixel coordinates of K strokes (M samples per stroke -> K*(M-1) segments).
    Uses gradient checkpointing per pixel chunk so autograd VRAM stays under ~150 MB even at 512x512.
    """
    device, dtype = xy.device, xy.dtype
    a = xy[:, :-1, :].reshape(-1, 2)  # [S, 2]
    b = xy[:, 1:, :].reshape(-1, 2)   # [S, 2]
    ab = b - a
    ab_len2 = (ab * ab).sum(dim=-1).clamp(min=1e-8)

    grid = torch.arange(size, device=device, dtype=dtype) + 0.5
    gy, gx = torch.meshgrid(grid, grid, indexing="ij")
    pix = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [H*W, 2]

    use_ckpt = torch.is_grad_enabled() and xy.requires_grad
    out = []
    for s in range(0, len(pix), chunk):
        p = pix[s:s + chunk]
        if use_ckpt:
            dmin = checkpoint(_chunk_dist, p, a, ab, ab_len2, softmin_beta, use_reentrant=False)
        else:
            dmin = _chunk_dist(p, a, ab, ab_len2, softmin_beta)
        out.append(dmin)
    return torch.cat(out, dim=0).view(size, size)


def anneal_tau(ratio: float, tau0: float = 3.5, tau1: float = 0.7, anneal_frac: float = 0.7) -> float:
    """Geometric temperature schedule: starts soft (dense gradients) and sharpens to crisp edges."""
    a = min(1.0, max(0.0, ratio) / max(anneal_frac, 1e-6))
    return tau0 * (tau1 / max(tau0, 1e-6)) ** a


def render_sdf_views(xy: torch.Tensor, radii: list[float], size: int = 512, tau: float = 1.0,
                     softmin_beta: float = 0.0, chunk: int = 16384) -> list[torch.Tensor]:
    """Render multiple stroke-weight views from one shared distance field. Returns list of [H, W] ink."""
    d = distance_field(xy, size=size, softmin_beta=softmin_beta, chunk=chunk)
    inv_tau = 1.0 / max(float(tau), 1e-4)
    return [torch.sigmoid((float(r) - d) * inv_tau) for r in radii]


def render_diffvg_views(xy: torch.Tensor, radii: list[float], size: int = 512,
                        samples: int = 2) -> list[torch.Tensor]:
    """Exact analytical vector rendering via pydiffvg (dynamic seed per call)."""
    import pydiffvg
    pydiffvg.set_use_gpu(xy.is_cuda)
    pydiffvg.set_device(xy.device)
    k = xy.shape[0]
    outs = []
    for r in radii:
        shapes, groups = [], []
        for i in range(k):
            pts = xy[i].contiguous()
            shapes.append(pydiffvg.Path(
                num_control_points=torch.zeros(len(pts) - 1, dtype=torch.int32),
                points=pts, stroke_width=torch.tensor(float(r), device=xy.device), is_closed=False,
            ))
            groups.append(pydiffvg.ShapeGroup(
                shape_ids=torch.tensor([i]), fill_color=None,
                stroke_color=torch.tensor([0.0, 0.0, 0.0, 1.0], device=xy.device),
            ))
        args = pydiffvg.RenderFunction.serialize_scene(size, size, shapes, groups)
        _DIFFVG_SEED[0] += 1
        img = pydiffvg.RenderFunction.apply(size, size, samples, samples, _DIFFVG_SEED[0], None, *args)
        outs.append(img[:, :, 3])
    return outs


def ink_to_rgb(ink: torch.Tensor) -> torch.Tensor:
    """Ink [H, W] in [0, 1] -> white-background RGB [3, H, W] in [0, 1]."""
    return (1.0 - ink).unsqueeze(0).repeat(3, 1, 1)
