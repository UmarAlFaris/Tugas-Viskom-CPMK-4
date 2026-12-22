"""
Stage 1 — Image Loading, Trimap Preparation, and Closed-Form Matting (Sub-CPMK 4.1)
NRP 5054241015 -> D3 = 0 (even) -> Closed-Form Matting (pymatting) with manual trimap.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from pymatting import estimate_alpha_cf, estimate_foreground_ml

MAX_SIDE = 1024  # 3072x4096 -> 768x1024 (exact 4x downscale)


def load_image_bgr(path: str | Path, max_side: int = MAX_SIDE) -> np.ndarray:
    """Load an image with EXIF auto-rotation and downscale if larger than `max_side`."""
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1.0:
        bgr = cv2.resize(
            bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_AREA,  # Best interpolation for shrinking
        )
    return bgr


def prepare_processed_from_raw(
    raw_dir: Path,
    processed_dir: Path,
    max_side: int = MAX_SIDE,
) -> list[Path]:
    """Generate working 768x1024 PNGs directly from EXIF-intact data/raw/*.jpg."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    for jpg_path in sorted(raw_dir.glob("*.jpg")):
        img_bgr = load_image_bgr(jpg_path, max_side=max_side)
        out_path = processed_dir / f"{jpg_path.stem}.png"
        cv2.imwrite(str(out_path), img_bgr)
        exported.append(out_path)
    return exported


def load_trimap(
    path: str | Path,
    target_hw: tuple[int, int],
    binary_band_px: int = 10,
) -> np.ndarray:
    """
    Return a strict 3-value trimap {0=BG, 128=Unknown, 255=FG} matching `target_hw`.
    - Uses INTER_NEAREST so resizing never invents fake gray values.
    - If a binary mask {0, 255} is given (e.g., live demo), creates an Unknown band
      around the border using erode/dilate of width `binary_band_px`.
    """
    raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise FileNotFoundError(f"Mask/trimap not found: {path}")

    th, tw = target_hw
    if raw.shape != (th, tw):
        raw = cv2.resize(raw, (tw, th), interpolation=cv2.INTER_NEAREST)

    # Case 1: Already a 3-value trimap (contains gray unknown pixels)
    if np.any((raw >= 64) & (raw <= 192)):
        trimap = np.full((th, tw), 128, dtype=np.uint8)
        trimap[raw < 64] = 0
        trimap[raw > 192] = 255
        return trimap

    # Case 2: Binary mask -> build Unknown ring via erode & dilate
    fg_bin = (raw >= 128).astype(np.uint8) * 255
    k = max(3, int(binary_band_px) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    sure_fg = cv2.erode(fg_bin, kernel)
    possible_fg = cv2.dilate(fg_bin, kernel)

    trimap = np.zeros((th, tw), dtype=np.uint8)
    trimap[possible_fg > 0] = 128
    trimap[sure_fg > 0] = 255
    return trimap


def closed_form_matting(
    image_bgr: np.ndarray,
    trimap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solve I = alpha * F + (1 - alpha) * B via Closed-Form Matting (Levin et al., 2008).
    Returns:
        alpha  : float32 (H, W) in [0.0, 1.0]
        fg_bgr : uint8   (H, W, 3) decontaminated foreground F (reduces background halo)
    """
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0

    # Strict {0.0, 0.5, 1.0} trimap expected by pymatting
    tri = np.full(trimap.shape, 0.5, dtype=np.float64)
    tri[trimap == 0] = 0.0
    tri[trimap == 255] = 1.0

    # 1) Solve Matting Laplacian for soft alpha
    alpha = np.clip(estimate_alpha_cf(rgb, tri), 0.0, 1.0)

    # 2) Estimate pure foreground colors F (removes old BG color spill on semi-transparent edges)
    fg_rgb = np.clip(np.round(estimate_foreground_ml(rgb, alpha) * 255.0), 0, 255).astype(np.uint8)
    fg_bgr = cv2.cvtColor(fg_rgb, cv2.COLOR_RGB2BGR)

    return alpha.astype(np.float32), fg_bgr
