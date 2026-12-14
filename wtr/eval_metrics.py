"""Paper-grade held-out evaluation suite for Weight to Reveal (non-circular metrics).

Uses a strictly held-out OpenCLIP encoder (ViT-H-14 / laion2b_s32b_b79k, never used inside
SD 1.5 or LowPassClipLeak) to compute:
- Sim_A, Sim_B: cosine similarity to target prompts at thin & bold weights
- WeightScore = min(P_A(I_thin), P_B(I_bold)): worst-view binary recognizability (analogous to FoldScore)
- AntiLeakMargin = P_A(I_thin) - P_B(I_thin) (raw and low-pass blurred sigma=6)
- InkRatio: mean(I_bold) / mean(I_thin)

Example:
    python -m wtr.eval_metrics --runs runs/gputw_batch5_v7/v7_lotus_cat runs/ablation_v7/abl_no_leak
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .losses import gaussian_blur_rgb
from .sdf_renderer import ink_to_rgb, render_sdf_views
from .strokes import StrokeSet

SIZE = 512


class HeldOutEvaluator:
    def __init__(self, device: torch.device, model_name: str = "ViT-H-14", pretrained: str = "laion2b_s32b_b79k"):
        import open_clip
        self.device = device
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model = self.model.to(device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=device).view(1, 3, 1, 1)
        self.std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def score_rgb(self, rgb: torch.Tensor, prompts: list[str], blur_sigma: float = 0.0) -> tuple[list[float], list[float]]:
        x = gaussian_blur_rgb(rgb, blur_sigma) if blur_sigma > 0 else rgb
        x = F.interpolate(x.unsqueeze(0), size=(224, 224), mode="bilinear", antialias=True, align_corners=False)
        x = (x - self.mean) / self.std
        img_f = F.normalize(self.model.encode_image(x).float(), dim=-1)
        txt = self.tokenizer([f"a minimalist black ink drawing of {p}" for p in prompts]).to(self.device)
        txt_f = F.normalize(self.model.encode_text(txt).float(), dim=-1)
        sims = (img_f @ txt_f.T)[0]  # [N]
        probs = torch.softmax(sims * float(self.model.logit_scale.exp()), dim=-1)
        return [round(float(s), 4) for s in sims], [round(float(p), 4) for p in probs]


def evaluate_run(run_dir: Path, evaluator: HeldOutEvaluator, device: torch.device) -> dict:
    ckpt = torch.load(run_dir / "strokes.pt", map_location=device, weights_only=False)
    args = ckpt["args"]
    strokes = StrokeSet(ckpt["points"].to(device))
    xy = strokes.sample_pixels(size=SIZE, samples_per_stroke=int(args.get("samples_per_stroke", 16)))

    r_thin = 0.5 * float(args["width"])
    radii = [r_thin, r_thin * float(args["thick"])]
    prompts = [args["a"], args["b"]]
    if args.get("c"):
        radii.append(r_thin * float(args["thick_c"]))
        prompts.append(args["c"])

    inks = render_sdf_views(xy, radii, size=SIZE, tau=0.7, softmin_beta=float(args.get("sdf_softmin", 1.0)))
    thin_rgb = ink_to_rgb(inks[0])
    bold_rgb = ink_to_rgb(inks[1])

    sim_thin, prob_thin = evaluator.score_rgb(thin_rgb, prompts, blur_sigma=0.0)
    _, prob_thin_blur = evaluator.score_rgb(thin_rgb, prompts, blur_sigma=6.0)
    sim_bold, prob_bold = evaluator.score_rgb(bold_rgb, prompts, blur_sigma=0.0)

    ink_thin = float(inks[0].mean())
    ink_bold = float(inks[1].mean())
    res = {
        "name": run_dir.name,
        "a": args["a"],
        "b": args["b"],
        "strokes": int(ckpt["points"].shape[0]),
        "sim_a": sim_thin[0],
        "sim_b": sim_bold[1],
        "p_a_thin": prob_thin[0],
        "p_b_bold": prob_bold[1],
        "weight_score": round(min(prob_thin[0], prob_bold[1]), 4),
        "anti_leak_raw": round(prob_thin[0] - prob_thin[1], 4),
        "anti_leak_blur": round(prob_thin_blur[0] - prob_thin_blur[1], 4),
        "ink_ratio": round(ink_bold / max(ink_thin, 1e-6), 2),
    }
    if len(prompts) == 3:
        sim_c, prob_c = evaluator.score_rgb(ink_to_rgb(inks[2]), prompts, blur_sigma=0.0)
        res["c"] = args["c"]
        res["sim_c"] = sim_c[2]
        res["p_c_bold"] = prob_c[2]
        res["weight_score_3phase"] = round(min(prob_thin[0], prob_bold[1], prob_c[2]), 4)
    return res


def main() -> None:
    p = argparse.ArgumentParser(description="Held-out ViT-H-14 evaluation for Weight to Reveal runs")
    p.add_argument("--runs", nargs="+", required=True, help="Run directories containing strokes.pt")
    p.add_argument("--out", default="", help="Optional path to save JSON table")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ev = HeldOutEvaluator(dev)
    rows = [evaluate_run(Path(r), ev, dev) for r in args.runs]

    print("| Run | Pair | WeightScore | Sim A | Sim B | AntiLeak (raw) | AntiLeak (blur) | InkRatio |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['name']} | {r['a']} → {r['b']} | **{r['weight_score']:.3f}** | "
            f"{r['sim_a']:.3f} | {r['sim_b']:.3f} | {r['anti_leak_raw']:+.3f} | "
            f"{r['anti_leak_blur']:+.3f} | {r['ink_ratio']:.2f}x |"
        )
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
