"""Time-budgeted batch runner for Weight to Reveal (RTX 3090 / Kaggle T4)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="JSON list of {name, args}")
    ap.add_argument("--out", required=True, help="output root directory")
    ap.add_argument("--budget-min", type=float, default=0.0, help="total budget in minutes (0 = unlimited)")
    ap.add_argument("--fake-sds", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    args = ap.parse_args(argv)

    jobs = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    summary = []

    for i, job in enumerate(jobs):
        name = job["name"]
        job_out = out_root / name
        if (job_out / "strokes.pt").exists():
            print(f"[skip] {name} already done", flush=True)
            continue
        cmd = [sys.executable, "-m", "wtr.train", *job["args"], "--out", str(job_out)]
        if args.fake_sds:
            cmd.append("--fake-sds")
        if args.require_gpu:
            cmd.append("--require-gpu")
        if args.budget_min > 0:
            left = args.budget_min - (time.time() - t0) / 60.0
            if left <= 2.0:
                print(f"[stop] budget exhausted before {name}", flush=True)
                break
            per_job = max(3.0, left / max(len(jobs) - i, 1))
            cmd += ["--max-minutes", f"{per_job:.1f}"]
        print(f"[{i + 1}/{len(jobs)}] running {name}", flush=True)
        t_j = time.time()
        rc = subprocess.run(cmd).returncode
        summary.append({"name": name, "rc": rc, "min": round((time.time() - t_j) / 60.0, 2)})
        (out_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Batch complete in {(time.time() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
