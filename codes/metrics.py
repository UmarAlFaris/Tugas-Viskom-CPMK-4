"""
Stage 3 — Quantitative Metrics and Qualitative Visualization Helpers (Sub-CPMK 4.4)
- Matting     : SAD, MSE strictly on the trimap Unknown region (128)
- Compositing : PSNR, SSIM, LPIPS (AlexNet) vs. real photographed GT
- Harmonize   : CIE Lab |mu_F - mu_B| and |std_F - std_B| before & after harmonization
"""

from __future__ import annotations

from pathlib import Path

import cv2
import lpips
import matplotlib
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from codes.compositing import bgr_to_cielab

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_lpips_alex():
    """Load LPIPS AlexNet safely on PyTorch >= 2.6 (lpips v0.1 uses legacy pickle weights)."""
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        model = lpips.LPIPS(net="alex")
    finally:
        torch.load = orig_load
    model.eval()
    return model


def compute_matte_metrics(
    pred_alpha: np.ndarray,
    gt_alpha: np.ndarray,
    trimap_crop: np.ndarray,
) -> dict[str, float]:
    """Compute SAD and MSE strictly inside the trimap Unknown region (trimap == 128)."""
    pred = pred_alpha.astype(np.float64)
    gt = gt_alpha.astype(np.float64)
    if gt.max() > 1.0:
        gt = gt / 255.0

    unknown = trimap_crop == 128
    if not np.any(unknown):
        unknown = np.ones_like(pred, dtype=bool)

    diff = np.abs(pred[unknown] - gt[unknown])
    return {
        "unknown_pixels": int(np.sum(unknown)),
        "SAD": float(np.sum(diff)),
        "MSE": float(np.mean(diff ** 2)),
    }


def compute_composite_metrics(
    comp_bgr: np.ndarray,
    gt_bgr: np.ndarray,
    lpips_fn,
) -> dict[str, float]:
    """Compute PSNR (higher), SSIM (higher), and LPIPS (lower) vs. real GT photo."""
    comp_rgb = cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB)
    gt_rgb = cv2.cvtColor(gt_bgr, cv2.COLOR_BGR2RGB)

    psnr = float(peak_signal_noise_ratio(gt_rgb, comp_rgb, data_range=255))
    ssim = float(structural_similarity(gt_rgb, comp_rgb, channel_axis=2, data_range=255))

    def to_tensor(rgb: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0

    with torch.no_grad():
        lpips_val = float(lpips_fn(to_tensor(comp_rgb), to_tensor(gt_rgb)).item())

    return {"PSNR": psnr, "SSIM": ssim, "LPIPS": lpips_val}


def compute_lab_stats_diff(
    fg_bgr: np.ndarray,
    bg_bgr: np.ndarray,
    alpha: np.ndarray,
) -> dict[str, float]:
    """Compute per-channel |mu_F - mu_B| and |std_F - std_B| in CIE Lab."""
    fg_mask = alpha > 0.5
    fg_lab = bgr_to_cielab(fg_bgr)
    bg_lab = bgr_to_cielab(bg_bgr)

    out: dict[str, float] = {}
    d_mu_all, d_sd_all = [], []

    for idx, ch_name in enumerate(("L", "a", "b")):
        d_mu = abs(float(fg_lab[:, :, idx][fg_mask].mean()) - float(bg_lab[:, :, idx].mean()))
        d_sd = abs(float(fg_lab[:, :, idx][fg_mask].std()) - float(bg_lab[:, :, idx].std()))
        out[f"dMu_{ch_name}"] = d_mu
        out[f"dStd_{ch_name}"] = d_sd
        d_mu_all.append(d_mu)
        d_sd_all.append(d_sd)

    out["dMu_mean"] = float(np.mean(d_mu_all))
    out["dStd_mean"] = float(np.mean(d_sd_all))
    return out


def extract_edge_zoom(
    img_bgr: np.ndarray,
    center_xy: tuple[int, int],
    crop_size: int = 200,
) -> np.ndarray:
    """Extract a 200x200 zoom crop centered around a critical edge."""
    h, w = img_bgr.shape[:2]
    cx, cy = center_xy
    x0 = max(0, min(w - crop_size, cx - crop_size // 2))
    y0 = max(0, min(h - crop_size, cy - crop_size // 2))
    return img_bgr[y0 : y0 + crop_size, x0 : x0 + crop_size]


def save_panel_grid(
    panels: list[tuple[str, np.ndarray]],
    out_path: Path,
    title: str | None = None,
    dpi: int = 150,
) -> None:
    """Save a clean side-by-side comparison grid."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 4.4))
    if n == 1:
        axes = [axes]

    for ax, (label, img) in zip(axes, panels):
        if img.ndim == 2:
            ax.imshow(img, cmap="gray", vmin=0, vmax=255 if img.max() > 1.0 else 1.0)
        else:
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def save_ablation_plot(ablation_df, out_path: Path) -> None:
    """Plot mean PSNR, SSIM, and LPIPS across feathering radii."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grouped = (
        ablation_df.groupby(["method", "feather_radius"])[["PSNR", "SSIM", "LPIPS"]]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    specs = [
        ("PSNR", "PSNR (dB) - higher is better"),
        ("SSIM", "SSIM - higher is better"),
        ("LPIPS", "LPIPS - lower is better"),
    ]
    for ax, (col, ylabel) in zip(axes, specs):
        for method, sub in grouped.groupby("method"):
            ax.plot(sub["feather_radius"], sub[col], marker="o", linewidth=2, label=method)
        ax.set_xlabel("Feathering Radius r (px)")
        ax.set_ylabel(ylabel)
        ax.set_title(col, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Ablation Study: Alpha Feathering Radius (Mean over 3 Real-GT Pairs)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=160, bbox_inches="tight")
    plt.close(fig)
