"""Clean-room Score Distillation Sampling (SDS / NFSD) with Anchored Contrast and Perp-Neg.

Implements:
- Classic SDS (Poole et al. 2022)
- Noise-Free Score Distillation / NFSD (Katzir et al. 2023)
- Anchored Contrast: delta_A + lam * (eps_A - eps_B) so shared style terms cancel cleanly
- Perp-Neg (Armandpour et al. 2023): orthogonal negative projection
"""
from __future__ import annotations

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

TEMPLATES_A = {
    "sos": "{} minimal 2d line drawing. on a white background.",
    "sketch": "a simple black line sketch of {} on a white background",
}
TEMPLATES_B = {
    "same": None,
    "bold_ink": "{}, bold black ink drawing with thick strokes on a white background.",
    "silhouette": "{}, bold black ink silhouette on a white background.",
}
DEFAULT_NEGATIVE = (
    "unrealistic, blurry, low quality, out of focus, ugly, low contrast, dull, dark, "
    "low-resolution, gloomy"
)


def perp_component(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Component of x orthogonal to y (per batch element)."""
    xf, yf = x.flatten(1), y.flatten(1)
    coef = (xf * yf).sum(dim=1, keepdim=True) / (yf * yf).sum(dim=1, keepdim=True).clamp(min=1e-6)
    return (xf - coef * yf).view_as(x)


class DiffusionGuidance(nn.Module):
    def __init__(self, device: torch.device, model_id: str | None = None):
        super().__init__()
        from diffusers import DDIMScheduler, StableDiffusionPipeline

        model_id = model_id or os.environ.get("SD_MODEL_ID", "stable-diffusion-v1-5/stable-diffusion-v1-5")
        pipe = StableDiffusionPipeline.from_pretrained(model_id, safety_checker=None, requires_safety_checker=False)
        pipe = pipe.to(device)
        self.pipe = pipe
        self.device = device
        self.vae = pipe.vae
        self.unet = pipe.unet
        self.tokenizer = pipe.tokenizer
        self.text_encoder = pipe.text_encoder
        for m in (self.vae, self.unet, self.text_encoder):
            m.requires_grad_(False)
        self.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        self.T = int(self.scheduler.config.num_train_timesteps)
        self.alphas = self.scheduler.alphas_cumprod.to(device)
        self.autocast = device.type == "cuda"
        self.res = int(self.unet.config.sample_size * 2 ** (len(self.vae.config.block_out_channels) - 1))
        self.scale = float(getattr(self.vae.config, "scaling_factor", 0.18215))
        self.null_emb = self.encode_text([""])  # [1, 77, D]

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        ids = self.tokenizer(
            list(texts), padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt",
        ).input_ids.to(self.device)
        return self.text_encoder(ids)[0]

    @torch.no_grad()
    def sample_image(self, prompt: str, negative_prompt: str = DEFAULT_NEGATIVE, seed: int = 0, steps: int = 24):
        """Generate a clean 512x512 PIL image from the already-loaded frozen SD pipeline (for contour init)."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast):
            out = self.pipe(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=steps,
                guidance_scale=8.5,
                generator=gen,
                height=512,
                width=512,
            )
        return out.images[0]

    def encode_image(self, rgb: torch.Tensor) -> torch.Tensor:
        """rgb: [B, 3, H, W] in [0, 1] -> latents [B, 4, 64, 64]."""
        if rgb.shape[-1] != self.res:
            rgb = F.interpolate(rgb, size=(self.res, self.res), mode="bilinear", antialias=True, align_corners=False)
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.autocast):
            lat = self.vae.encode(2.0 * rgb - 1.0).latent_dist.mean * self.scale
        return lat.float()

    def _unet_pred(self, noisy: torch.Tensor, t: torch.Tensor, emb: torch.Tensor, chunk: int = 8) -> torch.Tensor:
        outs = []
        for i in range(0, len(noisy), chunk):
            outs.append(self.unet(noisy[i:i + chunk], t[i:i + chunk], encoder_hidden_states=emb[i:i + chunk]).sample)
        return torch.cat(outs, dim=0)

    def loss(
        self,
        latents: torch.Tensor,
        pos_emb: torch.Tensor,
        neg_emb: torch.Tensor,
        guidance: float = 100.0,
        method: str = "nfsd",
        t_range: tuple[float, float] = (0.05, 0.95),
        contrast_emb: torch.Tensor | None = None,
        contrast_w: torch.Tensor | None = None,
        contrast_mode: str = "anchored",
        per_view: bool = False,
        shared_t: bool = True,
    ) -> torch.Tensor:
        b = latents.shape[0]
        lo, hi = t_range
        if shared_t and b > 1:
            t = torch.randint(int(self.T * lo), int(self.T * hi), (1,), device=self.device).expand(b)
        else:
            t = torch.randint(int(self.T * lo), int(self.T * hi), (b,), device=self.device)
        noise = torch.randn_like(latents)
        noisy = self.scheduler.add_noise(latents.detach(), noise, t)
        w = (1.0 - self.alphas[t]).view(-1, 1, 1, 1)
        use_c = contrast_emb is not None and contrast_w is not None and bool((contrast_w != 0).any())

        if method == "nfsd":
            null_b = self.null_emb.expand(b, -1, -1)
            emb = torch.cat([neg_emb, pos_emb, null_b] + ([contrast_emb] if use_c else []), dim=0)
            k = 4 if use_c else 3
            with torch.no_grad(), torch.autocast("cuda", enabled=self.autocast):
                pred = self._unet_pred(torch.cat([noisy] * k), torch.cat([t] * k), emb)
            chunks = pred.float().chunk(k)
            eps_neg, eps_pos, eps_null = chunks[:3]
            direction = eps_pos - eps_null
            if use_c:
                cw = contrast_w.view(-1, 1, 1, 1)
                if contrast_mode == "anchored":
                    # delta_A + |w| * (eps_A - eps_B): shared drawing-style terms cancel out
                    direction = direction + cw.abs() * (eps_pos - chunks[3])
                else:
                    other = chunks[3] - eps_null
                    direction = direction - cw.abs() * perp_component(other, direction)
            small = (t < 200).float().view(-1, 1, 1, 1)
            delta_d = small * eps_null + (1.0 - small) * (eps_null - eps_neg)
            grad = torch.nan_to_num(w * (guidance * direction + delta_d))
        else:
            emb = torch.cat([neg_emb, pos_emb] + ([contrast_emb] if use_c else []), dim=0)
            k = 3 if use_c else 2
            with torch.no_grad(), torch.autocast("cuda", enabled=self.autocast):
                pred = self._unet_pred(torch.cat([noisy] * k), torch.cat([t] * k), emb)
            chunks = pred.float().chunk(k)
            eps_uncond, eps_pos = chunks[:2]
            direction = eps_pos - eps_uncond
            if use_c:
                cw = contrast_w.view(-1, 1, 1, 1)
                if contrast_mode == "anchored":
                    direction = direction + cw.abs() * (eps_pos - chunks[2])
                else:
                    other = chunks[2] - eps_uncond
                    direction = direction - cw.abs() * perp_component(other, direction)
            eps_cfg = eps_uncond + guidance * direction
            grad = torch.nan_to_num(w * (eps_cfg - noise))

        target = (latents - grad).detach()
        if per_view:
            return 0.5 * (latents.float() - target.float()).pow(2).flatten(1).sum(dim=1)
        return 0.5 * F.mse_loss(latents.float(), target.float(), reduction="sum")


class FakeGuidance:
    """Fast deterministic stand-in for unit tests (zero model downloads)."""

    def __init__(self, device: torch.device):
        self.device = device

    def encode_text(self, texts: list[str]) -> torch.Tensor:
        out = []
        for s in texts:
            v = float((sum(ord(c) for c in s) % 97) + 1) / 100.0
            out.append(torch.full((1, 4, 8), v, device=self.device))
        return torch.cat(out, dim=0)

    def sample_image(self, prompt: str, negative_prompt: str = "", seed: int = 0, steps: int = 4):
        from PIL import Image, ImageDraw
        img = Image.new("L", (256, 256), 255)
        draw = ImageDraw.Draw(img)
        draw.ellipse((64, 56, 192, 200), fill=0)
        return img.convert("RGB")

    def encode_image(self, rgb: torch.Tensor) -> torch.Tensor:
        return F.interpolate(rgb, size=(32, 32), mode="bilinear", align_corners=False)

    def loss(self, latents: torch.Tensor, pos_emb: torch.Tensor, neg_emb: torch.Tensor, **kwargs) -> torch.Tensor:
        # Target slightly darker than white so strokes receive smooth non-zero gradients
        target = torch.full_like(latents, 0.85)
        if kwargs.get("per_view"):
            return 0.5 * (latents - target).pow(2).flatten(1).sum(dim=1)
        return 0.5 * F.mse_loss(latents, target, reduction="sum")
