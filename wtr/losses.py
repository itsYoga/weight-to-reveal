"""Problem-specific losses for Weight to Reveal:
1. gap_band_loss: pushes inter-stroke gaps away from the thin-width clutter zone and the
   ragged bold-width merge boundary (Minkowski-offset topology control).
2. repulsion_loss: compact-support self-repulsion kernel (fab3dwire / SLDgen) preventing retracing.
3. length_loss: total stroke length regularizer (removes spaghetti / redundant strokes).
4. LowPassClipLeak: blurred-view CLIP anti-leak penalty with DNG-style odds scaling.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _pairwise_far(xy: torch.Tensor, min_arc: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute pairwise pixel distances [N, N] and boolean mask for pairs far along the same stroke
    or on different strokes. xy: [K, M, 2] in pixels."""
    k, m, _ = xy.shape
    seg = (xy[:, 1:] - xy[:, :-1]).norm(dim=-1)  # [K, M-1]
    arc = torch.cat([seg.new_zeros(k, 1), seg.cumsum(dim=-1)], dim=-1)  # [K, M]
    stroke_offset = torch.arange(k, device=xy.device, dtype=xy.dtype)[:, None] * 1e6
    arc_flat = (arc + stroke_offset).reshape(-1)  # [K*M]
    pts = xy.reshape(-1, 2)
    d = torch.cdist(pts, pts)
    far = (arc_flat[:, None] - arc_flat[None, :]).abs() > min_arc
    return d, far


def gap_band_loss(xy: torch.Tensor, r_thin: float, r_bold: float, margin_frac: float = 0.5) -> torch.Tensor:
    """Topological gap-band regularizer on the 2D skeleton (pixel coords [K, M, 2]).

    For each sample point's distance `gap` to the nearest non-local stroke piece:
    - gap < 2*r_thin: strokes already touch in thin view A (clutter / premature merge) -> quadratic penalty
    - gap near 2*r_bold: strokes barely kiss in bold view B (ragged topology) -> Gaussian bump penalty
    """
    d_thin = 2.0 * r_thin
    d_bold = 2.0 * r_bold
    margin = max(margin_frac * d_thin, 1.0)
    d, far = _pairwise_far(xy, min_arc=3.0 * d_bold)
    gap = d.masked_fill(~far, float("inf")).min(dim=1).values
    ok = torch.isfinite(gap)
    if not bool(ok.any()):
        return xy.sum() * 0.0
    gap = gap[ok]
    clutter = (torch.relu(d_thin - gap) / max(d_thin, 1.0)).pow(2)
    boundary = torch.exp(-(gap - d_bold).pow(2) / (2.0 * margin ** 2))
    return (clutter + boundary).mean()


def repulsion_loss(xy: torch.Tensor, d0: float, eps: float = 0.1) -> torch.Tensor:
    """Compact-support curve self-repulsion (Tojo et al. 2024 / SLDgen): zero for d >= d0."""
    d, far = _pairwise_far(xy, min_arc=3.0 * d0)
    r = d / max(d0, 1e-4)
    close = far & (r < 1.0)
    if not bool(close.any()):
        return xy.sum() * 0.0
    r = r[close]
    c = 1.0 / (1.0 + eps * eps) ** 2
    return (1.0 / (r * r + eps * eps) + c * r * r - c * (2.0 + eps * eps)).sum() / len(d)


def length_loss(xy: torch.Tensor) -> torch.Tensor:
    """Total stroke length in pixels (normalised by 512)."""
    return (xy[:, 1:] - xy[:, :-1]).norm(dim=-1).sum() / 512.0


def min_length_loss(pts_norm: torch.Tensor, min_len: float = 0.16) -> torch.Tensor:
    """Hinge penalty preventing any stroke from collapsing into a dot (coords in [-1, 1]^2)."""
    seg = (pts_norm[:, 1:] - pts_norm[:, :-1]).norm(dim=-1).sum(dim=-1)  # [K]
    return torch.relu(min_len - seg).pow(2).mean()


def margin_loss(pts_norm: torch.Tensor, limit: float = 0.82) -> torch.Tensor:
    """Soft barrier keeping control points gracefully inside [-limit, limit]^2."""
    return torch.relu(pts_norm.abs() - limit).pow(2).mean()


def gaussian_blur_rgb(rgb: torch.Tensor, sigma: float) -> torch.Tensor:
    """Differentiable separable Gaussian blur on [3, H, W]."""
    if sigma <= 0:
        return rgb
    r = max(1, int(round(3.0 * sigma)))
    k = torch.exp(-torch.arange(-r, r + 1, device=rgb.device, dtype=rgb.dtype) ** 2 / (2.0 * sigma ** 2))
    k = k / k.sum()
    x = rgb.unsqueeze(0)
    x = F.conv2d(x, k.view(1, 1, 1, -1).expand(3, 1, 1, -1), padding=(0, r), groups=3)
    x = F.conv2d(x, k.view(1, 1, -1, 1).expand(3, 1, -1, 1), padding=(r, 0), groups=3)
    return x[0]


class LowPassClipLeak:
    """Judges whether the thin view A (optionally low-pass blurred) already leaks concept B."""

    def __init__(self, device: torch.device, prompt_a: str, prompt_b: str,
                 model_id: str = "openai/clip-vit-large-patch14",
                 temp_scale: float | None = None):
        from transformers import CLIPModel, CLIPTokenizer
        self.device = device
        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        tok = CLIPTokenizer.from_pretrained(model_id)
        ids = tok([f"a drawing of {prompt_a}", f"a drawing of {prompt_b}"],
                  padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            t = self.model.get_text_features(**ids)
            t = t if torch.is_tensor(t) else t.pooler_output
        self.text = F.normalize(t.float(), dim=-1)
        self.scale = float(temp_scale) if (temp_scale is not None and temp_scale > 0) else float(self.model.logit_scale.exp())
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)

    def _prob_b_single(self, rgb: torch.Tensor, blur_sigma: float = 0.0) -> torch.Tensor:
        x = gaussian_blur_rgb(rgb, blur_sigma).unsqueeze(0)
        x = F.interpolate(x, size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            f = self.model.get_image_features(pixel_values=x)
        f = f if torch.is_tensor(f) else f.pooler_output
        f = F.normalize(f.float(), dim=-1)
        return torch.softmax(self.scale * f @ self.text.T, dim=-1)[0, 1]

    def prob_b(self, rgb: torch.Tensor, blur_sigma: float | tuple[float, ...] = 0.0) -> torch.Tensor:
        if isinstance(blur_sigma, (tuple, list)):
            vals = [self._prob_b_single(rgb, float(s)) for s in blur_sigma]
            return sum(vals) / len(vals)
        return self._prob_b_single(rgb, float(blur_sigma))


class FakeLeak:
    """Differentiable test stand-in (no model download)."""

    def prob_b(self, rgb: torch.Tensor, blur_sigma: float | tuple[float, ...] = 0.0) -> torch.Tensor:
        if isinstance(blur_sigma, (tuple, list)):
            vals = [(1.0 - gaussian_blur_rgb(rgb, float(s))).mean() * 4.0 for s in blur_sigma]
            return sum(vals) / len(vals)
        return (1.0 - gaussian_blur_rgb(rgb, float(blur_sigma))).mean() * 4.0
