"""Main training loop for Weight to Reveal.

Example:
    python -m wtr.train --a "a flower" --b "a cat" --steps 1500 --out runs/flower_cat
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

import torch
import torchvision

from .guidance import DEFAULT_NEGATIVE, TEMPLATES_A, TEMPLATES_B, DiffusionGuidance, FakeGuidance
from .losses import (
    FakeLeak,
    LowPassClipLeak,
    gap_band_loss,
    length_loss,
    margin_loss,
    min_length_loss,
    repulsion_loss,
)
from .optimizer import ReparamVectorAdam
from .sdf_renderer import anneal_tau, ink_to_rgb, render_diffvg_views, render_sdf_views
from .strokes import StrokeSet, contour_init_from_image, init_strokes

SIZE = 512


class Abort(RuntimeError):
    pass


def pick_device(require_gpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if require_gpu:
        raise Abort("--require-gpu set but no CUDA device is available")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def atomic_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def render_views(xy: torch.Tensor, args, ratio: float) -> list[torch.Tensor]:
    r_thin = 0.5 * float(args.width)
    factors = [float(args.thick)] + ([float(args.thick_c)] if args.c else [])
    radii = [r_thin] + [r_thin * k for k in factors]
    if args.renderer == "diffvg":
        return render_diffvg_views(xy, radii, size=SIZE)
    tau = anneal_tau(ratio, args.sdf_tau0, args.sdf_tau1, args.sdf_anneal)
    return render_sdf_views(xy, radii, size=SIZE, tau=tau, softmin_beta=args.sdf_softmin)


def add_relative_regularisers(
    strokes: StrokeSet,
    args,
    g: torch.Tensor,
    leak_model,
    ratio: float,
    leak_model_c=None,
) -> dict[str, float]:
    """Scale each geometric/anti-leak gradient relative to the SDS gradient norm."""
    xy = strokes.sample_pixels(size=SIZE, samples_per_stroke=args.samples_per_stroke)
    r_thin = 0.5 * float(args.width)
    r_bold = r_thin * float(args.thick)
    terms: list[tuple[str, float, torch.Tensor]] = []

    if args.band_rel > 0:
        gb = gap_band_loss(xy, r_thin, r_bold, args.band_margin)
        if args.c:
            r_c = r_thin * float(args.thick_c)
            gb = 0.5 * (gb + gap_band_loss(xy, r_bold, r_c, args.band_margin))
        terms.append(("gap_band", float(args.band_rel), gb))
    if args.repel_rel > 0:
        terms.append(("repel", float(args.repel_rel), repulsion_loss(xy, d0=args.repel_d0 * float(args.width))))
    if args.short_rel > 0:
        terms.append(("length", float(args.short_rel), length_loss(xy)))
    if args.curv_rel > 0:
        terms.append(("curv_reg", float(args.curv_rel), strokes.curvature_loss()))
    if args.min_len_rel > 0:
        terms.append(("min_len", float(args.min_len_rel), min_length_loss(strokes.points, min_len=float(args.min_len))))
    if args.margin_rel > 0:
        terms.append(("margin", float(args.margin_rel), margin_loss(strokes.points, limit=float(args.margin_limit))))
    if args.leak_rel > 0 and leak_model is not None:
        # Render at 256x256 (CLIP resizes to 224x224 anyway) -> 4x faster leak pass
        leak_size = 256
        scale = leak_size / float(SIZE)
        xy_leak = strokes.sample_pixels(size=leak_size, samples_per_stroke=args.samples_per_stroke)
        tau = anneal_tau(ratio, args.sdf_tau0, args.sdf_tau1, args.sdf_anneal) * scale
        leak_radii = [r_thin * scale] + ([r_bold * scale] if (args.c and leak_model_c is not None) else [])
        leak_inks = render_sdf_views(xy_leak, leak_radii, size=leak_size, tau=tau, softmin_beta=args.sdf_softmin)
        sigmas: float | tuple[float, ...] = float(args.leak_blur) * scale
        if getattr(args, "leak_blur2", 0.0) > 0:
            sigmas = (float(args.leak_blur) * scale, float(args.leak_blur2) * scale)
        p_b = leak_model.prob_b(ink_to_rgb(leak_inks[0]), blur_sigma=sigmas)
        rel_w = float(args.leak_rel)
        if args.leak_adaptive:
            pv = float(p_b.detach().clamp(0.0, 0.99))
            rel_w = rel_w * min(5.0, pv / max(1.0 - pv, 1e-3))
        leak_term = torch.relu(p_b - float(args.leak_margin)).pow(2)
        if args.c and leak_model_c is not None and len(leak_inks) > 1:
            p_c = leak_model_c.prob_b(ink_to_rgb(leak_inks[1]), blur_sigma=sigmas)
            leak_term = 0.5 * (leak_term + torch.relu(p_c - float(args.leak_margin)).pow(2))
        terms.append(("leak", rel_w, leak_term))

    gn = g.norm()
    stats: dict[str, float] = {}
    for i, (name, rel, term) in enumerate(terms):
        stats[name] = round(float(term.detach()), 4)
        (gt,) = torch.autograd.grad(term, strokes.points, retain_graph=i < len(terms) - 1)
        n = gt.norm()
        if bool(torch.isfinite(n)) and float(n) > 0 and float(gn) > 0:
            g.add_(gt * (rel * gn / n))
    return stats


def run(args) -> dict:
    t_start = time.time()
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    write_json(out / "args.json", vars(args))

    dev = pick_device(args.require_gpu)
    torch.manual_seed(args.seed)

    guide = FakeGuidance(dev) if args.fake_sds else DiffusionGuidance(dev, model_id=getattr(args, "sd_model", None))
    leak_model = None
    leak_model_c = None
    if args.leak_rel > 0:
        leak_scale = float(args.leak_scale) if getattr(args, "leak_scale", 0.0) > 0 else None
        leak_model = FakeLeak() if args.fake_sds else LowPassClipLeak(dev, args.a, args.b, temp_scale=leak_scale)
        if args.c:
            leak_model_c = FakeLeak() if args.fake_sds else LowPassClipLeak(dev, args.b, args.c, temp_scale=leak_scale)

    tpl_a = TEMPLATES_A[args.template]
    tpl_b = tpl_a if args.template_b == "same" else TEMPLATES_B[args.template_b]
    if args.c:
        # 3-phase: Thin A (line) -> Medium B (bold_ink / line) -> Bold C (solid silhouette)
        tpl_mid = tpl_a if getattr(args, "template_mid", "bold_ink") == "same" else TEMPLATES_B[args.template_mid]
        prompts = [tpl_a.format(args.a), tpl_mid.format(args.b), tpl_b.format(args.c)]
    else:
        prompts = [tpl_a.format(args.a), tpl_b.format(args.b)]
    neg_str = DEFAULT_NEGATIVE if args.negative == "sos" else (args.negative or "")
    pos_emb = guide.encode_text(prompts)
    neg_emb = guide.encode_text([neg_str] * len(prompts))

    contrast_emb, contrast_w = None, None
    if args.contrast_w > 0:
        if args.c:
            others = [tpl_a.format(args.b), tpl_mid.format(args.c), tpl_b.format(args.a)]
            cw_list = [float(args.contrast_w), float(args.contrast_w), float(args.contrast_w) if args.contrast_all else 0.0]
        else:
            others = [tpl_a.format(args.b), tpl_b.format(args.a)]
            cw_list = [float(args.contrast_w), float(args.contrast_w) if args.contrast_all else 0.0]
        contrast_emb = guide.encode_text(others)
        contrast_w = torch.tensor(cw_list, device=dev)

    if args.init == "contour_b":
        target_outer = args.c if args.c else args.b
        init_prompt = f"minimalist centered solid black ink silhouette of {target_outer} on a pure white background, vector icon, no text, no frame"
        init_img = guide.sample_image(init_prompt, negative_prompt=neg_str + ", border, frame, background, gray, texture, text", seed=args.seed)
        init_img.save(out / "init_b.png")
        pts0 = contour_init_from_image(init_img, args.strokes, args.stroke_points, args.seed).to(dev)
    else:
        pts0 = init_strokes(args.init, args.strokes, args.stroke_points, args.seed).to(dev)
    strokes = StrokeSet(pts0).to(dev)

    if args.optimizer == "reparam":
        opt = ReparamVectorAdam(strokes.points, strokes.edges(), lr=args.lr, lam=args.reparam_lam)
    else:
        opt = torch.optim.Adam([strokes.points], lr=args.lr)

    good = strokes.points.detach().clone()
    log: list[dict] = []
    step_times: list[float] = []
    bad_streak, n_bad, n_oom = 0, 0, 0
    stop_reason = "finished"

    def save_frame(step: int, ratio: float) -> None:
        torch.save({"points": strokes.points.detach().cpu(), "args": vars(args), "step": step},
                   out / "frames" / f"{step:05d}.pt")
        with torch.no_grad():
            xy = strokes.sample_pixels(size=SIZE, samples_per_stroke=args.samples_per_stroke)
            views = render_views(xy, args, ratio)
            row = [ink_to_rgb(v) for v in views]
            torchvision.utils.save_image(torch.stack(row).cpu(), out / "frames" / f"{step:05d}.png",
                                         nrow=len(row), padding=4, pad_value=0.6)

    step = 0
    for step in range(args.steps + 1):
        if args.max_minutes and (time.time() - t_start) / 60.0 > args.max_minutes:
            stop_reason = f"time budget ({args.max_minutes} min) reached"
            break
        t0 = time.time()
        opt.zero_grad()
        ratio = step / max(args.steps, 1)
        warm = step < args.warmup
        try:
            xy = strokes.sample_pixels(size=SIZE, samples_per_stroke=args.samples_per_stroke)
            views = render_views(xy, args, ratio)
            if args.single_view == "thin":
                idx = [0]
                imgs = [ink_to_rgb(views[0])]
            elif args.single_view == "bold" and len(views) > 1:
                idx = [1]
                imgs = [ink_to_rgb(views[1])]
            elif warm and args.warmup_target == "bold" and len(views) > 1:
                idx = [1]
                imgs = [ink_to_rgb(views[1])]
            elif warm and args.warmup_target == "thin":
                idx = [0]
                imgs = [ink_to_rgb(views[0])]
            else:
                idx = list(range(len(views)))
                imgs = [ink_to_rgb(v) for v in views]
            # Cosine LR decay in second half so curves settle smoothly as tau sharpens
            if getattr(args, "lr_end_frac", 1.0) < 1.0 and ratio > 0.4:
                frac = (ratio - 0.4) / 0.6
                lr_cur = float(args.lr) * (
                    float(args.lr_end_frac) + 0.5 * (1.0 - float(args.lr_end_frac)) * (1.0 + math.cos(math.pi * frac))
                )
                if hasattr(opt, "param_groups"):
                    for pg in opt.param_groups:
                        pg["lr"] = lr_cur
                else:
                    opt.lr = lr_cur
            # Anneal t_max down in the second half so fine artistic details lock in without late-stage noise
            t_max_cur = args.t_max
            if args.t_max_end > 0 and args.t_max_end < args.t_max and ratio > 0.4:
                frac = (ratio - 0.4) / 0.6
                t_max_cur = args.t_max - frac * (args.t_max - args.t_max_end)
            low_vram_chunk = (
                dev.type == "cuda"
                and len(imgs) >= 3
                and (torch.cuda.get_device_properties(dev).total_memory < 20 * 1024**3)
            )
            curv = strokes.curvature_loss()
            reg_stats: dict[str, float] = {}
            if low_vram_chunk and not args.balance_views:
                # Exact gradient accumulation one view at a time: cuts 3-phase VRAM from ~16.5GB -> ~7.5GB (fits 15GB T4)
                total_loss_val = 0.0
                finite = True
                for vi in range(len(idx)):
                    lat_v = guide.encode_image(imgs[vi].unsqueeze(0))
                    ii_v = torch.tensor([idx[vi]], device=dev)
                    lv = guide.loss(
                        lat_v, pos_emb[ii_v], neg_emb[ii_v],
                        guidance=args.guidance, method=args.sds, t_range=(args.t_min, t_max_cur),
                        contrast_emb=None if contrast_emb is None else contrast_emb[ii_v],
                        contrast_w=None if contrast_w is None else contrast_w[ii_v],
                        contrast_mode=args.contrast_mode,
                        per_view=False,
                    )
                    if not bool(torch.isfinite(lv)):
                        finite = False
                        break
                    total_loss_val += float(lv.detach())
                    lv.backward(retain_graph=vi < len(idx) - 1)
                loss = torch.tensor(total_loss_val, device=dev)
                g = strokes.points.grad
                finite = finite and g is not None and bool(torch.isfinite(g).all())
            else:
                lat = guide.encode_image(torch.stack(imgs))
                ii = torch.tensor(idx, device=dev)
                losses_v = guide.loss(
                    lat, pos_emb[ii], neg_emb[ii],
                    guidance=args.guidance, method=args.sds, t_range=(args.t_min, t_max_cur),
                    contrast_emb=None if contrast_emb is None else contrast_emb[ii],
                    contrast_w=None if contrast_w is None else contrast_w[ii],
                    contrast_mode=args.contrast_mode,
                    per_view=True,
                    shared_t=bool(getattr(args, "shared_t", True)),
                )
                loss = losses_v.sum()
                finite = bool(torch.isfinite(loss))
                if finite:
                    if args.balance_views and len(idx) > 1:
                        # Perimeter-balanced gradient: prevent thin view's larger exposed perimeter from overpowering bold silhouette
                        g_total = torch.zeros_like(strokes.points)
                        norms = []
                        for vi in range(len(idx)):
                            (gv,) = torch.autograd.grad(losses_v[vi], strokes.points, retain_graph=vi < len(idx) - 1)
                            nv = gv.norm()
                            if bool(torch.isfinite(nv)) and float(nv) > 0:
                                if idx[vi] == 0:
                                    w_v = 1.0
                                elif args.c and idx[vi] == 2:
                                    w_v = float(getattr(args, "c_weight", 1.0))
                                else:
                                    w_v = float(args.bold_weight)
                                g_total.add_(gv * (w_v / nv))
                                norms.append(float(nv))
                        if norms:
                            g_total.mul_(sum(norms) / len(norms))
                        strokes.points.grad = g_total
                    else:
                        loss.backward()
                    g = strokes.points.grad
                    finite = g is not None and bool(torch.isfinite(g).all())
            if finite and not warm:
                reg_stats = add_relative_regularisers(strokes, args, g, leak_model, ratio, leak_model_c=leak_model_c)
            elif finite and warm and args.curv_rel > 0:
                (gc,) = torch.autograd.grad(strokes.curvature_loss(), strokes.points)
                nc, gn = gc.norm(), g.norm()
                if bool(torch.isfinite(nc)) and float(nc) > 0 and float(gn) > 0:
                    g.add_(gc * (float(args.curv_rel) * gn / nc))
        except torch.OutOfMemoryError:
            opt.zero_grad()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            n_oom += 1
            if n_oom >= 3:
                stop_reason = "aborted: repeated CUDA OOM"
                break
            continue

        if not finite:
            bad_streak += 1
            n_bad += 1
            with torch.no_grad():
                strokes.points.copy_(good)
            if isinstance(opt, ReparamVectorAdam):
                opt.reset_state()
            else:
                opt.state.clear()
            if bad_streak >= args.max_bad:
                stop_reason = f"aborted: {bad_streak} consecutive non-finite steps"
                break
            continue

        bad_streak = 0
        if args.clip > 0:
            torch.nn.utils.clip_grad_norm_([strokes.points], args.clip)
        opt.step()
        with torch.no_grad():
            strokes.points.clamp_(-0.95, 0.95)
            if isinstance(opt, ReparamVectorAdam):
                opt.sync_u()
            good.copy_(strokes.points)
        step_times.append(time.time() - t0)

        if step % args.log_every == 0 or step == args.steps:
            sps = sum(step_times[-50:]) / max(len(step_times[-50:]), 1)
            rec = {
                "step": step,
                "loss": round(float(loss.detach()), 3),
                "curv": round(float(curv.detach()), 5),
                "tau": round(anneal_tau(ratio, args.sdf_tau0, args.sdf_tau1, args.sdf_anneal), 3),
                **reg_stats,
                "sec_per_step": round(sps, 3),
                "min": round((time.time() - t_start) / 60.0, 2),
                "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev.type == "cuda" else 0.0,
            }
            log.append(rec)
            print(rec, flush=True)
            write_json(out / "status.json", {**rec, "state": "running"})
            save_frame(step, ratio)

    save_frame(step, 1.0)
    atomic_save({"points": strokes.points.detach().cpu(), "args": vars(args), "step": step}, out / "strokes.pt")
    strokes.to_svg(float(args.width), size=SIZE, path=out / "thin.svg")
    strokes.to_svg(float(args.width) * float(args.thick), size=SIZE, path=out / "bold.svg")
    if args.c:
        strokes.to_svg(float(args.width) * float(args.thick_c), size=SIZE, path=out / "bold_c.svg")
    write_json(out / "log.json", log)
    status = {
        "state": "done" if stop_reason == "finished" else "stopped",
        "reason": stop_reason,
        "last_step": step,
        "bad_steps": n_bad,
        "oom": n_oom,
        "minutes": round((time.time() - t_start) / 60.0, 2),
    }
    write_json(out / "status.json", status)
    if stop_reason.startswith("aborted"):
        raise Abort(stop_reason)
    return status


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Weight to Reveal: Differentiable Stroke-Weight Topology")
    p.add_argument("--a", default="a flower")
    p.add_argument("--b", default="a cat")
    p.add_argument("--c", default="")
    p.add_argument("--single-view", choices=["none", "thin", "bold"], default="none")
    p.add_argument("--strokes", type=int, default=32)
    p.add_argument("--stroke-points", type=int, default=6)
    p.add_argument("--samples-per-stroke", type=int, default=16)
    p.add_argument("--init", choices=["gathered", "hatch", "scatter", "contour_b"], default="gathered")
    p.add_argument("--width", type=float, default=3.5, help="thin stroke width in pixels at 512 px")
    p.add_argument("--thick", type=float, default=6.0, help="bold stroke width multiplier for B")
    p.add_argument("--thick-c", type=float, default=10.0, help="extra-bold multiplier for optional C")
    p.add_argument("--renderer", choices=["sdf", "diffvg"], default="sdf")
    p.add_argument("--sdf-tau0", type=float, default=3.5)
    p.add_argument("--sdf-tau1", type=float, default=0.7)
    p.add_argument("--sdf-anneal", type=float, default=0.7)
    p.add_argument("--sdf-softmin", type=float, default=1.0)
    p.add_argument("--optimizer", choices=["reparam", "adam"], default="reparam")
    p.add_argument("--reparam-lam", type=float, default=0.1)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--lr-end-frac", type=float, default=0.25, help="cosine LR decay target fraction in second half (1.0 = off)")
    p.add_argument("--clip", type=float, default=0.1)
    p.add_argument("--sds", choices=["nfsd", "sds"], default="nfsd")
    p.add_argument("--sd-model", default=None, help="HuggingFace SD model id (default: SD 1.5; e.g. sd2-community/stable-diffusion-2-1-base)")
    p.add_argument("--shared-t", action="store_true", default=True, help="share diffusion timestep t across views")
    p.add_argument("--no-shared-t", dest="shared_t", action="store_false")
    p.add_argument("--guidance", type=float, default=100.0)
    p.add_argument("--t-min", type=float, default=0.05)
    p.add_argument("--t-max", type=float, default=0.95)
    p.add_argument("--t-max-end", type=float, default=0.55, help="annealed t_max at end of optimization (0 = off)")
    p.add_argument("--template", choices=list(TEMPLATES_A), default="sos")
    p.add_argument("--template-mid", choices=list(TEMPLATES_B), default="bold_ink")
    p.add_argument("--template-b", choices=list(TEMPLATES_B), default="silhouette")
    p.add_argument("--negative", default="sos")
    p.add_argument("--contrast-w", type=float, default=1.0, help="strength of A-vs-B contrast (0 = off)")
    p.add_argument("--contrast-mode", choices=["anchored", "perp"], default="anchored")
    p.add_argument("--contrast-all", action="store_true")
    p.add_argument("--band-rel", type=float, default=0.2)
    p.add_argument("--band-margin", type=float, default=0.5)
    p.add_argument("--repel-rel", type=float, default=0.05)
    p.add_argument("--repel-d0", type=float, default=2.0)
    p.add_argument("--short-rel", type=float, default=0.05)
    p.add_argument("--curv-weight", type=float, default=0.0, help="legacy raw curvature weight (prefer --curv-rel)")
    p.add_argument("--curv-rel", type=float, default=0.08, help="gradient-norm relative curvature smoothness")
    p.add_argument("--min-len-rel", type=float, default=0.06, help="prevent strokes from collapsing into dots")
    p.add_argument("--min-len", type=float, default=0.16, help="minimum stroke arc length in [-1, 1]^2")
    p.add_argument("--margin-rel", type=float, default=0.08, help="keep strokes gracefully inside canvas margin")
    p.add_argument("--margin-limit", type=float, default=0.82)
    p.add_argument("--warmup-target", choices=["bold", "thin", "both"], default="bold",
                   help="Coarse-to-fine warmup: bold builds macro B silhouette before refining thin A")
    p.add_argument("--balance-views", action="store_true", default=True,
                   help="Normalize per-view gradient norms so bold silhouette is not drowned by thin perimeter")
    p.add_argument("--no-balance-views", dest="balance_views", action="store_false")
    p.add_argument("--bold-weight", type=float, default=1.3, help="relative weight for bold view B when balancing")
    p.add_argument("--c-weight", type=float, default=1.0, help="relative weight for bold view C in 3-phase mode")
    p.add_argument("--leak-rel", type=float, default=0.3)
    p.add_argument("--leak-margin", type=float, default=0.2)
    p.add_argument("--leak-blur", type=float, default=6.0)
    p.add_argument("--leak-blur2", type=float, default=0.0, help="optional 2nd coarser Gaussian sigma for multi-scale anti-leak")
    p.add_argument("--leak-scale", type=float, default=0.0, help="override CLIP softmax scale to prevent saturation (e.g. 20.0; 0 = native)")
    p.add_argument("--leak-adaptive", action="store_true")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--warmup", type=int, default=150)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--max-minutes", type=float, default=0.0)
    p.add_argument("--max-bad", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--require-gpu", action="store_true")
    p.add_argument("--fake-sds", action="store_true")
    p.add_argument("--out", default="runs/demo")
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except Exception:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        write_json(out / "status.json", {"state": "error", "error": traceback.format_exc().splitlines()[-1]})
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
