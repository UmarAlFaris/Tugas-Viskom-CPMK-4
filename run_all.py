"""
One-Command Reproducibility Runner (run_all.py)
Starts cleanly from ONLY data/raw/, data/trimap/, and data/gt_alpha/, and reproduces:
  - data/processed/   (768x1024 working PNGs)
  - outputs/mattes/   (5 alpha mattes + 2x 200x200 GT eval strips)
  - outputs/composites/, outputs/grids/, outputs/zooms/, outputs/survey/
  - outputs/tables/   (4 CSV metric tables)
  - outputs/plots/    (5-value feathering ablation chart)
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from codes.compositing import alpha_blend, run_four_routes
from codes.matting import (
    MAX_SIDE,
    closed_form_matting,
    load_trimap,
    prepare_processed_from_raw,
)
from codes.metrics import (
    compute_composite_metrics,
    compute_lab_stats_diff,
    compute_matte_metrics,
    extract_edge_zoom,
    load_lpips_alex,
    save_ablation_plot,
    save_panel_grid,
)

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
TRIMAP_DIR = ROOT / "data" / "trimap"
GT_ALPHA_DIR = ROOT / "data" / "gt_alpha"
OUT_DIR = ROOT / "outputs"

SEED = 42
DEFAULT_FEATHER = 3
ABLATION_RADII = [0, 3, 9, 21, 41]  # 5 values (>= 4 required)

# 7 FG -> BG Experiments (3 Real-GT jar pairs + 4 soft-edge / lighting-contrast pairs)
EXPERIMENTS = [
    {
        "id": "01_jar_campus_table",
        "fg": "fg_01_jar_indoor",
        "bg": "bg_01_campus_table",
        "gt": "gt_01_campus_table_jar",
        "cx": 408, "cy": 491, "scale": 0.70,
        "zoom_xy": (408, 370),
    },
    {
        "id": "02_jar_indoor_table",
        "fg": "fg_01_jar_indoor",
        "bg": "bg_02_indoor_table",
        "gt": "gt_02_indoor_table_jar",
        "cx": 365, "cy": 558, "scale": 1.50,
        "zoom_xy": (365, 310),
    },
    {
        "id": "03_jar_street",
        "fg": "fg_01_jar_indoor",
        "bg": "bg_03_street",
        "gt": "gt_03_street_jar",
        "cx": 392, "cy": 694, "scale": 0.62,
        "zoom_xy": (392, 605),
    },
    {
        "id": "04_hair_campus_vbg",
        "fg": "fg_02_hair",
        "bg": "bg_01_campus_table",
        "gt": None,
        "cx": None, "cy": None, "scale": 1.0,
        "zoom_xy": (316, 796),
    },
    {
        "id": "05_leaves_indoor",
        "fg": "fg_03_leaves",
        "bg": "bg_02_indoor_table",
        "gt": None,
        "cx": None, "cy": None, "scale": 1.0,
        "zoom_xy": (380, 480),
    },
    {
        "id": "06_cat_paw_hallway",
        "fg": "fg_04_cat_paw",
        "bg": "bg_04_hallway_floor",
        "gt": None,
        "cx": 384, "cy": 640, "scale": 0.85,
        "zoom_xy": (300, 820),
    },
    {
        "id": "07_cat_sit_room",
        "fg": "fg_05_cat_sit",
        "bg": "bg_05_room_floor",
        "gt": None,
        "cx": 384, "cy": 680, "scale": 0.85,
        "zoom_xy": (460, 560),
    },
]


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    tables_dir = OUT_DIR / "tables"
    mattes_dir = OUT_DIR / "mattes"
    grids_dir = OUT_DIR / "grids"
    zooms_dir = OUT_DIR / "zooms"
    survey_dir = OUT_DIR / "survey"
    plots_dir = OUT_DIR / "plots"
    for d in (tables_dir, mattes_dir, grids_dir, zooms_dir, survey_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Step 1: Downscale 13 raw photos from data/raw/ -> data/processed/ (768x1024)
    print("=== Step 1: Preparing 768x1024 working images from data/raw/ ===")
    exported = prepare_processed_from_raw(RAW_DIR, PROCESSED_DIR, max_side=MAX_SIDE)
    print(f"Prepared {len(exported)} working images in {PROCESSED_DIR}")

    # Step 2: Closed-Form Matting once per FG photo
    print("\n=== Step 2: Closed-Form Matting (pymatting) on 5 FG images ===")
    fg_cache, trimap_cache, matte_cache = {}, {}, {}
    for stem in sorted({exp["fg"] for exp in EXPERIMENTS}):
        fg_bgr = cv2.imread(str(PROCESSED_DIR / f"{stem}.png"))
        tri = load_trimap(TRIMAP_DIR / f"trimap_{stem}.png", fg_bgr.shape[:2])
        alpha, fg_clean = closed_form_matting(fg_bgr, tri)

        fg_cache[stem] = fg_bgr
        trimap_cache[stem] = tri
        matte_cache[stem] = (alpha, fg_clean)
        cv2.imwrite(str(mattes_dir / f"alpha_{stem}.png"), np.round(alpha * 255).astype(np.uint8))
        print(f"  Matted {stem}")

    # Step 3: Matting SAD & MSE on the 2x 200x200 manual alpha GT crops
    print("\n=== Step 3: Matting Evaluation (2x 200x200 Unknown Region) ===")
    coords = json.loads((GT_ALPHA_DIR / "crop_coords.json").read_text(encoding="utf-8"))
    matte_rows = []
    for stem, box in coords.items():
        x, y, sz = box["x"], box["y"], box["size"]
        pred_crop = matte_cache[stem][0][y : y + sz, x : x + sz]
        tri_crop = trimap_cache[stem][y : y + sz, x : x + sz]
        gt_crop = cv2.imread(str(GT_ALPHA_DIR / f"gt_alpha_{stem}.png"), cv2.IMREAD_GRAYSCALE)
        rgb_crop = fg_cache[stem][y : y + sz, x : x + sz]

        m = compute_matte_metrics(pred_crop, gt_crop, tri_crop)
        matte_rows.append({"image": stem, **m})
        print(f"  {stem}: unknown_px={m['unknown_pixels']}, SAD={m['SAD']:.2f}, MSE={m['MSE']:.5f}")

        save_panel_grid(
            [
                ("200x200 Crop", rgb_crop),
                ("Trimap Crop", tri_crop),
                ("Pred Alpha (CF)", np.round(pred_crop * 255).astype(np.uint8)),
                ("Manual GT Alpha", gt_crop),
            ],
            mattes_dir / f"eval_{stem}.png",
            title=f"Matting Eval: {stem} | SAD={m['SAD']:.1f}, MSE={m['MSE']:.4f}",
        )

    matte_df = pd.DataFrame(matte_rows)
    matte_df.to_csv(tables_dir / "matting_metrics.csv", index=False)

    # Step 4: Compositing (7 pairs x 4 routes), Metrics, Grids, Zooms, Blind Survey, Ablation
    print("\n=== Step 4: Compositing 7 Pairs x 4 Routes + Metrics ===")
    lpips_fn = load_lpips_alex()
    gt_rows, lab_rows, ablation_rows = [], [], []
    survey_key = {}
    rng = random.Random(SEED)

    for exp in EXPERIMENTS:
        exp_id = exp["id"]
        fg_bgr = fg_cache[exp["fg"]]
        alpha_raw, fg_clean = matte_cache[exp["fg"]]
        bg_bgr = cv2.imread(str(PROCESSED_DIR / f"{exp['bg']}.png"))

        res = run_four_routes(
            fg_clean=fg_clean,
            alpha_raw=alpha_raw,
            bg_bgr=bg_bgr,
            cx=exp["cx"],
            cy=exp["cy"],
            scale=exp["scale"],
            feather_radius=DEFAULT_FEATHER,
        )

        # Save individual route outputs
        comp_dir = OUT_DIR / "composites" / exp_id
        comp_dir.mkdir(parents=True, exist_ok=True)
        routes = [
            ("Alpha Blend", "1_alpha_blend", res["alpha_blend"]),
            ("Alpha + Lab", "2_alpha_lab", res["alpha_lab"]),
            ("Poisson NORMAL", "3_poisson_normal", res["poisson"]),
            ("Poisson + Lab", "4_poisson_lab", res["poisson_lab"]),
        ]
        for _, fname, img in routes:
            cv2.imwrite(str(comp_dir / f"{fname}.png"), img)

        # Lab stats before vs. after harmonization
        before = compute_lab_stats_diff(res["placed_fg"], bg_bgr, res["placed_alpha"])
        after = compute_lab_stats_diff(res["placed_fg_lab"], bg_bgr, res["placed_alpha"])
        lab_rows.append({"pair": exp_id, "stage": "Before_Lab", **before})
        lab_rows.append({"pair": exp_id, "stage": "After_Lab", **after})

        panels = [
            ("FG", fg_bgr),
            ("BG", bg_bgr),
            ("1. Alpha", res["alpha_blend"]),
            ("2. Alpha+Lab", res["alpha_lab"]),
            ("3. Poisson", res["poisson"]),
            ("4. Poisson+Lab", res["poisson_lab"]),
        ]
        zooms = [
            ("1. Alpha", extract_edge_zoom(res["alpha_blend"], exp["zoom_xy"])),
            ("2. Alpha+Lab", extract_edge_zoom(res["alpha_lab"], exp["zoom_xy"])),
            ("3. Poisson", extract_edge_zoom(res["poisson"], exp["zoom_xy"])),
            ("4. Poisson+Lab", extract_edge_zoom(res["poisson_lab"], exp["zoom_xy"])),
        ]

        # Real-GT metrics & 5-value feathering ablation
        if exp["gt"] is not None:
            gt_bgr = cv2.imread(str(PROCESSED_DIR / f"{exp['gt']}.png"))
            panels.append(("Real GT", gt_bgr))
            zooms.append(("Real GT", extract_edge_zoom(gt_bgr, exp["zoom_xy"])))

            for method_label, _, img in routes:
                gt_rows.append({"pair": exp_id, "method": method_label, **compute_composite_metrics(img, gt_bgr, lpips_fn)})

            for r in ABLATION_RADII:
                ab_raw = alpha_blend(res["placed_fg"], bg_bgr, res["placed_alpha"], feather_radius=r)
                ab_lab = alpha_blend(res["placed_fg_lab"], bg_bgr, res["placed_alpha"], feather_radius=r)
                ablation_rows.append({"pair": exp_id, "method": "Alpha Blend", "feather_radius": r, **compute_composite_metrics(ab_raw, gt_bgr, lpips_fn)})
                ablation_rows.append({"pair": exp_id, "method": "Alpha + Lab", "feather_radius": r, **compute_composite_metrics(ab_lab, gt_bgr, lpips_fn)})

        save_panel_grid(panels, grids_dir / f"grid_{exp_id}.png", title=f"Comparison: {exp_id}")
        save_panel_grid(zooms, zooms_dir / f"zoom_{exp_id}.png", title=f"Edge Zoom (200x200): {exp_id}")

        # Blind randomized A/B/C/D sheet for >= 5-person realism vote
        shuffled = routes.copy()
        rng.shuffle(shuffled)
        labels = ["Option A", "Option B", "Option C", "Option D"]
        survey_key[exp_id] = {lbl: name for lbl, (name, _, _) in zip(labels, shuffled)}
        save_panel_grid(
            [(lbl, img) for lbl, (_, _, img) in zip(labels, shuffled)],
            survey_dir / f"blind_{exp_id}.png",
            title=f"Which looks most realistic? ({exp_id})",
        )
        print(f"  Finished {exp_id} (Lab dMu: {before['dMu_mean']:.2f} -> {after['dMu_mean']:.2f})")

    # Save tables & ablation chart
    gt_df = pd.DataFrame(gt_rows)
    lab_df = pd.DataFrame(lab_rows)
    ablation_df = pd.DataFrame(ablation_rows)

    gt_df.to_csv(tables_dir / "composite_gt_metrics.csv", index=False)
    lab_df.to_csv(tables_dir / "lab_harmonization_metrics.csv", index=False)
    ablation_df.to_csv(tables_dir / "ablation_feather.csv", index=False)
    (survey_dir / "survey_answer_key.json").write_text(json.dumps(survey_key, indent=2), encoding="utf-8")
    save_ablation_plot(ablation_df, plots_dir / "ablation_feather.png")

    print("\n=== Summary: Matting Metrics (200x200 Unknown Region) ===")
    print(matte_df.to_string(index=False))
    print("\n=== Summary: Real-GT Composite Metrics (Mean across 3 GT Pairs) ===")
    print(gt_df.groupby("method")[["PSNR", "SSIM", "LPIPS"]].mean().round(4))
    print("\n=== Summary: Lab Harmonization (Mean across 7 Pairs) ===")
    print(lab_df.groupby("stage")[["dMu_L", "dMu_a", "dMu_b", "dMu_mean", "dStd_mean"]].mean().round(3))
    print(f"\nAll done! Outputs saved under: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
