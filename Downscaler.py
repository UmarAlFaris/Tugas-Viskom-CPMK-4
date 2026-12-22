from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MAX_SIDE = 1024  # 3072x4096 -> 768x1024


def resize_max_side(bgr: np.ndarray, max_side: int = MAX_SIDE) -> np.ndarray:
    h, w = bgr.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return bgr
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    return cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)    


def load_image_bgr(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        rgb = np.array(img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def Downscaler(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    max_side: int = MAX_SIDE,
) -> None:
    processed_dir.mkdir(parents=True, exist_ok=True)
    photos = sorted(raw_dir.glob("*.jpg"))  # 13 main photos only (skips raw/NRP/)

    for path in photos:
        bgr = load_image_bgr(path)
        resized = resize_max_side(bgr, max_side=max_side)
        out_path = processed_dir / f"{path.stem}.png"
        cv2.imwrite(str(out_path), resized)
        h, w = resized.shape[:2]
        print(f"{path.name} -> {out_path.name} ({w}x{h})")

    print(f"Done: exported {len(photos)} images to {processed_dir}")


if __name__ == "__main__":
    Downscaler()