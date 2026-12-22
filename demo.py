"""
Live-Demo CLI for Unseen Lecturer Inputs (K1 Assessment - 50% Weight)

Example:
    python demo.py --fg data/raw/fg_02_hair.jpg --bg data/raw/bg_01_campus_table.jpg --mask data/trimap/trimap_fg_02_hair.png --feather 3
"""

import argparse
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from codes.compositing import run_four_routes
from codes.matting import MAX_SIDE, closed_form_matting, load_image_bgr, load_trimap
from codes.metrics import compute_lab_stats_diff, save_panel_grid

SEED = 42


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track M Live Demo: Closed-Form Matting + 4 Compositing Routes"
    )
    p.add_argument("--fg", required=True, help="Path to foreground image")
    p.add_argument("--bg", required=True, help="Path to background image")
    p.add_argument("--mask", required=True, help="Path to 3-value trimap OR binary mask")
    p.add_argument("--out", default="outputs/demo", help="Output folder")
    p.add_argument("--max-side", type=int, default=MAX_SIDE, help="Max image side (px)")
    p.add_argument("--feather", type=int, default=3, help="Alpha feathering radius (0 = raw matte)")
    p.add_argument("--harmonize-strength", type=float, default=1.0, help="Lab harmonization [0.0..1.0]")
    p.add_argument("--scale", type=float, default=1.0, help="Foreground scale factor")
    p.add_argument("--cx", type=int, default=None, help="Target center X on BG")
    p.add_argument("--cy", type=int, default=None, help="Target center Y on BG")
    p.add_argument("--band-px", type=int, default=10, help="Unknown band width if binary mask")
    p.add_argument("--poisson-mode", choices=["normal", "mixed"], default="normal", help="Poisson mode")
    return p.parse_args()


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load FG, BG, and mask/trimap
    fg_bgr = load_image_bgr(args.fg, max_side=args.max_side)
    bg_bgr = load_image_bgr(args.bg, max_side=args.max_side)
    trimap = load_trimap(args.mask, fg_bgr.shape[:2], binary_band_px=args.band_px)
    p_mode = cv2.NORMAL_CLONE if args.poisson_mode == "normal" else cv2.MIXED_CLONE

    # 2. Closed-Form Matting
    t0 = time.perf_counter()
    alpha_raw, fg_clean = closed_form_matting(fg_bgr, trimap)
    t_matte = time.perf_counter() - t0

    # 3. Four Compositing Routes
    res = run_four_routes(
        fg_clean=fg_clean,
        alpha_raw=alpha_raw,
        bg_bgr=bg_bgr,
        cx=args.cx,
        cy=args.cy,
        scale=args.scale,
        feather_radius=args.feather,
        harmonize_strength=args.harmonize_strength,
        poisson_mode=p_mode,
    )

    # 4. Print stats & save outputs
    before = compute_lab_stats_diff(res["placed_fg"], bg_bgr, res["placed_alpha"])
    after = compute_lab_stats_diff(res["placed_fg_lab"], bg_bgr, res["placed_alpha"])

    print(f"FG: {args.fg} ({fg_bgr.shape[1]}x{fg_bgr.shape[0]}) | BG: {args.bg} ({bg_bgr.shape[1]}x{bg_bgr.shape[0]})")
    print(f"Params: feather={args.feather}, harmonize={args.harmonize_strength}, scale={args.scale}, poisson={args.poisson_mode}")
    print(f"Matting time: {t_matte:.2f}s")
    print(f"Lab diff BEFORE: dMu={before['dMu_mean']:.2f}, dStd={before['dStd_mean']:.2f}")
    print(f"Lab diff AFTER : dMu={after['dMu_mean']:.2f}, dStd={after['dStd_mean']:.2f}")

    cv2.imwrite(str(out_dir / "alpha.png"), np.round(alpha_raw * 255).astype(np.uint8))
    cv2.imwrite(str(out_dir / "1_alpha_blend.png"), res["alpha_blend"])
    cv2.imwrite(str(out_dir / "2_alpha_lab.png"), res["alpha_lab"])
    cv2.imwrite(str(out_dir / "3_poisson_normal.png"), res["poisson"])
    cv2.imwrite(str(out_dir / "4_poisson_lab.png"), res["poisson_lab"])

    save_panel_grid(
        [
            ("FG Input", fg_bgr),
            ("Alpha Matte", np.round(alpha_raw * 255).astype(np.uint8)),
            (f"1. Alpha (r={args.feather})", res["alpha_blend"]),
            ("2. Alpha + Lab", res["alpha_lab"]),
            (f"3. Poisson ({args.poisson_mode})", res["poisson"]),
            ("4. Poisson + Lab", res["poisson_lab"]),
        ],
        out_dir / "demo_comparison_grid.png",
        title="Live Demo Comparison",
    )
    print(f"Saved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
