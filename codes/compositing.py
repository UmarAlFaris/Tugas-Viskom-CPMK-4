"""
Stage 2 — Placement, Lab Harmonization, Alpha Blending, and Poisson Blending (Sub-CPMK 4.2)
NRP 5054241015 -> Track M:
    - Alpha Blending (feathering)
    - Poisson Blending (D2 = 1 -> cv2.NORMAL_CLONE)
    - Lab Harmonization (Reinhard mean & std matching per L, a, b channel)
"""

from __future__ import annotations

import cv2
import numpy as np


def bgr_to_cielab(bgr: np.ndarray) -> np.ndarray:
    """Convert uint8 BGR -> standard CIE Lab float32: L in [0,100], a & b in [-128,127]."""
    lab_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab = np.empty_like(lab_cv)
    lab[:, :, 0] = lab_cv[:, :, 0] * (100.0 / 255.0)
    lab[:, :, 1] = lab_cv[:, :, 1] - 128.0
    lab[:, :, 2] = lab_cv[:, :, 2] - 128.0
    return lab


def cielab_to_bgr(lab: np.ndarray) -> np.ndarray:
    """Convert standard CIE Lab float32 -> uint8 BGR."""
    lab_cv = np.empty_like(lab)
    lab_cv[:, :, 0] = np.clip(lab[:, :, 0] * (255.0 / 100.0), 0.0, 255.0)
    lab_cv[:, :, 1] = np.clip(lab[:, :, 1] + 128.0, 0.0, 255.0)
    lab_cv[:, :, 2] = np.clip(lab[:, :, 2] + 128.0, 0.0, 255.0)
    return cv2.cvtColor(np.round(lab_cv).astype(np.uint8), cv2.COLOR_LAB2BGR)


def place_foreground(
    fg_bgr: np.ndarray,
    alpha: np.ndarray,
    bg_shape_hw: tuple[int, int],
    cx: int | None = None,
    cy: int | None = None,
    scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Place (and optionally resize/move) FG + alpha onto a canvas matching BG size."""
    bh, bw = bg_shape_hw
    fh, fw = fg_bgr.shape[:2]

    ys, xs = np.where(alpha > 0.05)
    if len(xs) == 0:
        return np.zeros((bh, bw, 3), dtype=np.uint8), np.zeros((bh, bw), dtype=np.float32)

    # Keep exact original position when no move/scale is requested and sizes match
    if cx is None and cy is None and abs(scale - 1.0) < 1e-6 and (fh, fw) == (bh, bw):
        return fg_bgr.copy(), alpha.copy()

    # Crop tightly around object, then scale
    crop_fg = fg_bgr[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    crop_a = alpha[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]

    new_w = max(4, int(round(crop_fg.shape[1] * scale)))
    new_h = max(4, int(round(crop_fg.shape[0] * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    crop_fg = cv2.resize(crop_fg, (new_w, new_h), interpolation=interp)
    crop_a = np.clip(cv2.resize(crop_a, (new_w, new_h), interpolation=interp), 0.0, 1.0)

    # Paste centered at (cx, cy), clipping safely to BG boundaries
    tx = (bw // 2 if cx is None else int(cx)) - new_w // 2
    ty = (bh // 2 if cy is None else int(cy)) - new_h // 2

    dx0, dy0 = max(0, tx), max(0, ty)
    dx1, dy1 = min(bw, tx + new_w), min(bh, ty + new_h)
    sx0, sy0 = dx0 - tx, dy0 - ty
    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

    placed_fg = np.zeros((bh, bw, 3), dtype=np.uint8)
    placed_a = np.zeros((bh, bw), dtype=np.float32)
    if dx1 > dx0 and dy1 > dy0:
        placed_fg[dy0:dy1, dx0:dx1] = crop_fg[sy0:sy1, sx0:sx1]
        placed_a[dy0:dy1, dx0:dx1] = crop_a[sy0:sy1, sx0:sx1]
    return placed_fg, placed_a


def harmonize_lab(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    alpha: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Reinhard (2001) Lab Color Harmonization:
    Matches mean and std of FG pixels (alpha > 0.5) to BG for each channel (L, a, b):
        C_new = (C_F - mu_F) * (std_B / (std_F + eps)) + mu_B
    `strength` in [0.0, 1.0] blends original FG (0.0) and full Lab transfer (1.0).
    """
    fg_mask = alpha > 0.5
    if not np.any(fg_mask):
        return fg_bgr.copy()

    fg_lab = bgr_to_cielab(fg_bgr)
    bg_lab = bgr_to_cielab(bg_bgr)
    out_lab = fg_lab.copy()

    eps = 1e-6
    for ch in range(3):
        mu_f = float(fg_lab[:, :, ch][fg_mask].mean())
        std_f = float(fg_lab[:, :, ch][fg_mask].std())
        mu_b = float(bg_lab[:, :, ch].mean())
        std_b = float(bg_lab[:, :, ch].std())

        transferred = (fg_lab[:, :, ch] - mu_f) * (std_b / (std_f + eps)) + mu_b
        out_lab[:, :, ch] = (1.0 - strength) * fg_lab[:, :, ch] + strength * transferred

    return cielab_to_bgr(out_lab)


def alpha_blend(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    alpha: np.ndarray,
    feather_radius: int = 3,
) -> np.ndarray:
    """
    Alpha Blending with optional Gaussian feathering:
        I = alpha_f * F + (1 - alpha_f) * B
    `feather_radius = 0` uses the raw matte; larger `r` softens the boundary (kernel = 2r + 1).
    """
    a = alpha.astype(np.float32)
    if feather_radius > 0:
        k = int(feather_radius) * 2 + 1
        a = np.clip(cv2.GaussianBlur(a, (k, k), 0), 0.0, 1.0)

    a3 = a[:, :, None]
    comp = a3 * fg_bgr.astype(np.float32) + (1.0 - a3) * bg_bgr.astype(np.float32)
    return np.clip(np.round(comp), 0, 255).astype(np.uint8)


def poisson_blend(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    alpha: np.ndarray,
    mode: int = cv2.NORMAL_CLONE,
) -> np.ndarray:
    """
    Safe Poisson Blending (Perez et al., 2003; D2 = 1 -> cv2.NORMAL_CLONE).
    Solves Laplacian(I) = Laplacian(F) inside the binary mask with boundary I = B.
    Zeroes a 2px frame border + adds a 1px zero-mask ring so seamlessClone never crashes.
    """
    mask = (alpha > 0.5).astype(np.uint8) * 255
    mask[:2, :] = 0
    mask[-2:, :] = 0
    mask[:, :2] = 0
    mask[:, -2:] = 0

    x, y, bw, bh = cv2.boundingRect(mask)
    if bw < 3 or bh < 3:
        return bg_bgr.copy()

    src_roi = fg_bgr[y - 1 : y + bh + 1, x - 1 : x + bw + 1]
    mask_roi = mask[y - 1 : y + bh + 1, x - 1 : x + bw + 1]
    center = (x + bw // 2, y + bh // 2)

    return cv2.seamlessClone(src_roi, bg_bgr, mask_roi, center, mode)


def run_four_routes(
    fg_clean: np.ndarray,
    alpha_raw: np.ndarray,
    bg_bgr: np.ndarray,
    cx: int | None = None,
    cy: int | None = None,
    scale: float = 1.0,
    feather_radius: int = 3,
    harmonize_strength: float = 1.0,
    poisson_mode: int = cv2.NORMAL_CLONE,
) -> dict:
    """Run all 4 assigned compositing routes from a matted foreground."""
    placed_fg, placed_alpha = place_foreground(
        fg_clean, alpha_raw, bg_bgr.shape[:2], cx=cx, cy=cy, scale=scale
    )
    placed_fg_lab = harmonize_lab(
        placed_fg, bg_bgr, placed_alpha, strength=harmonize_strength
    )

    return {
        "placed_fg": placed_fg,
        "placed_fg_lab": placed_fg_lab,
        "placed_alpha": placed_alpha,
        "alpha_blend": alpha_blend(placed_fg, bg_bgr, placed_alpha, feather_radius),
        "alpha_lab": alpha_blend(placed_fg_lab, bg_bgr, placed_alpha, feather_radius),
        "poisson": poisson_blend(placed_fg, bg_bgr, placed_alpha, mode=poisson_mode),
        "poisson_lab": poisson_blend(placed_fg_lab, bg_bgr, placed_alpha, mode=poisson_mode),
    }
