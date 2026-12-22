import json
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
TRIMAP_DIR = ROOT / "data" / "trimap"
GT_ALPHA_DIR = ROOT / "data" / "gt_alpha"

TARGETS = ["fg_02_hair", "fg_04_cat_paw"]
CROP_SIZE = 200
HUD_H = 36
ZOOM = 3  # 200x200 displayed as 600x600


def make_checkerboard(h: int, w: int, cell: int = 10) -> np.ndarray:
    yy, xx = np.indices((h, w))
    board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
    c1 = np.array([210, 210, 210], dtype=np.uint8)
    c2 = np.array([150, 150, 150], dtype=np.uint8)
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[board == 0] = c1
    out[board == 1] = c2
    return out


def pick_crop_box(stem: str, img_bgr: np.ndarray, trimap: np.ndarray | None, existing: dict | None) -> dict | None:
    h, w = img_bgr.shape[:2]
    cx = existing["x"] if existing else (w - CROP_SIZE) // 2
    cy = existing["y"] if existing else (h - CROP_SIZE) // 2
    locked = existing is not None

    base = img_bgr.copy()
    if trimap is not None:
        unk = trimap == 128
        yellow = np.zeros_like(base)
        yellow[:] = (0, 220, 255)
        base[unk] = cv2.addWeighted(base, 0.70, yellow, 0.30, 0)[unk]

    win = f"Step 1: Pick 200x200 Crop - {stem}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 600, 800)

    def clamp_box(x0: int, y0: int) -> tuple[int, int]:
        return max(0, min(w - CROP_SIZE, x0)), max(0, min(h - CROP_SIZE, y0))

    def on_mouse(event, mx, my, _flags, _param):
        nonlocal cx, cy, locked
        img_y = my - HUD_H
        if img_y < 0:
            return
        if event == cv2.EVENT_MOUSEMOVE and not locked:
            cx, cy = clamp_box(mx - CROP_SIZE // 2, img_y - CROP_SIZE // 2)
        elif event == cv2.EVENT_LBUTTONDOWN:
            cx, cy = clamp_box(mx - CROP_SIZE // 2, img_y - CROP_SIZE // 2)
            locked = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            locked = False

    cv2.setMouseCallback(win, on_mouse)

    while True:
        vis = base.copy()
        color = (0, 255, 0) if locked else (0, 200, 255)
        cv2.rectangle(vis, (cx, cy), (cx + CROP_SIZE, cy + CROP_SIZE), color, 2)

        status = "LOCKED (Enter=Confirm, RightClick=Unlock)" if locked else "Move & LeftClick to place box"
        hud = np.full((HUD_H, w, 3), 25, dtype=np.uint8)
        cv2.putText(
            hud,
            f"{stem} | box=({cx},{cy}) {CROP_SIZE}x{CROP_SIZE} | {status}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(win, np.vstack([hud, vis]))

        key = cv2.waitKey(15) & 0xFF
        if key in (13, 32):  # Enter or Space
            cv2.destroyWindow(win)
            return {"x": int(cx), "y": int(cy), "size": CROP_SIZE}
        elif key in (ord("q"), 27):
            cv2.destroyWindow(win)
            return None


def apply_brush_dab(alpha: np.ndarray, px: int, py: int, radius: int, target: float, soft: bool) -> None:
    h, w = alpha.shape
    r = max(1, radius)
    x0, x1 = max(0, px - r), min(w, px + r + 1)
    y0, y1 = max(0, py - r), min(h, py + r + 1)
    if x0 >= x1 or y0 >= y1:
        return

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - px) ** 2 + (yy - py) ** 2
    inside = dist2 <= r * r

    patch = alpha[y0:y1, x0:x1]
    if not soft:
        patch[inside] = target
    else:
        sigma = max(0.8, r * 0.45)
        weights = np.exp(-0.5 * dist2 / (sigma * sigma)).astype(np.float32) * 0.35
        weights[~inside] = 0.0
        patch[:] = np.clip(patch + (target - patch) * weights, 0.0, 1.0)


def apply_brush_stroke(
    alpha: np.ndarray,
    p0: tuple[int, int],
    p1: tuple[int, int],
    radius: int,
    target: float,
    soft: bool,
) -> None:
    dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    step = max(1.0, radius * 0.4)
    n_steps = max(1, int(np.ceil(dist / step)))
    for i in range(n_steps + 1):
        t = i / n_steps
        x = int(round(p0[0] + (p1[0] - p0[0]) * t))
        y = int(round(p0[1] + (p1[1] - p0[1]) * t))
        apply_brush_dab(alpha, x, y, radius, target, soft)


def paint_alpha_gt(
    stem: str,
    crop_bgr: np.ndarray,
    trimap_crop: np.ndarray | None,
    out_alpha_path: Path,
) -> bool:
    h, w = crop_bgr.shape[:2]
    checker = make_checkerboard(h, w, cell=10)

    if out_alpha_path.exists():
        loaded = cv2.imread(str(out_alpha_path), cv2.IMREAD_GRAYSCALE)
        alpha = (loaded.astype(np.float32) / 255.0) if (loaded is not None and loaded.shape == (h, w)) else np.zeros((h, w), dtype=np.float32)
    elif trimap_crop is not None:
        # Start with known FG=1.0, known BG & Unknown=0.0 so you only paint edges
        alpha = (trimap_crop == 255).astype(np.float32)
    else:
        alpha = np.zeros((h, w), dtype=np.float32)

    target = 1.0       # 1.0 = FG white, 0.0 = BG black
    soft = True        # Soft feathered brush by default
    radius = 6
    view_mode = 0      # 0=Overlay, 1=Checkerboard cutout, 2=Raw grayscale alpha
    drawing = False
    prev_pt: tuple[int, int] | None = None
    cursor: tuple[int, int] | None = None
    dirty = False
    undo_stack: list[np.ndarray] = []

    win = f"Step 2: Paint Soft Alpha GT - {stem}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, w * ZOOM, h * ZOOM + HUD_H)

    def save_alpha():
        nonlocal dirty
        alpha_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
        cv2.imwrite(str(out_alpha_path), alpha_u8)
        dirty = False
        print(f"Saved alpha GT: {out_alpha_path}")

    def on_mouse(event, mx, my, flags, _param):
        nonlocal drawing, prev_pt, cursor, radius, dirty
        if event == cv2.EVENT_MOUSEWHEEL:
            step = 1 if radius <= 10 else 2
            radius = max(1, min(40, radius + (step if flags > 0 else -step)))
            return

        img_y = my - HUD_H
        if img_y < 0 and not drawing:
            cursor = None
            return

        px = max(0, min(w - 1, mx // ZOOM))
        py = max(0, min(h - 1, img_y // ZOOM))
        cursor = (px, py)

        if event == cv2.EVENT_LBUTTONDOWN:
            undo_stack.append(alpha.copy())
            if len(undo_stack) > 40:
                undo_stack.pop(0)
            drawing = True
            prev_pt = (px, py)
            apply_brush_dab(alpha, px, py, radius, target, soft)
            dirty = True
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            apply_brush_stroke(alpha, prev_pt or (px, py), (px, py), radius, target, soft)
            prev_pt = (px, py)
            dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            prev_pt = None

    cv2.setMouseCallback(win, on_mouse)

    while True:
        a3 = alpha[:, :, None]
        if view_mode == 0:
            # Green tint proportional to alpha over original photo
            green = np.zeros_like(crop_bgr, dtype=np.float32)
            green[:, :, 1] = 230.0
            vis_small = (crop_bgr.astype(np.float32) * (1.0 - 0.45 * a3) + green * (0.45 * a3)).astype(np.uint8)
            view_name = "OVERLAY"
        elif view_mode == 1:
            # Cutout composited on checkerboard
            vis_small = (crop_bgr.astype(np.float32) * a3 + checker.astype(np.float32) * (1.0 - a3)).astype(np.uint8)
            view_name = "CUTOUT"
        else:
            # Raw 0..255 grayscale alpha
            gray = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
            vis_small = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            view_name = "RAW_ALPHA"

        vis = cv2.resize(vis_small, (w * ZOOM, h * ZOOM), interpolation=cv2.INTER_NEAREST)

        if cursor is not None:
            color = (0, 255, 0) if target > 0.5 else (0, 80, 255)
            cv2.circle(vis, (cursor[0] * ZOOM + ZOOM // 2, cursor[1] * ZOOM + ZOOM // 2), radius * ZOOM, color, 1, cv2.LINE_AA)

        mode_str = "FG+" if target > 0.5 else "BG-"
        brush_str = "SOFT" if soft else "HARD"
        status = "*UNSAVED*" if dirty else "saved"
        hud = np.full((HUD_H, w * ZOOM, 3), 25, dtype=np.uint8)
        cv2.putText(
            hud,
            f"{stem} | {mode_str} {brush_str} r={radius} | {view_name} | {status}",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(win, np.vstack([hud, vis]))

        key = cv2.waitKey(15) & 0xFF
        if key == 255:
            continue
        elif key == ord("1"):
            target = 1.0
        elif key == ord("2"):
            target = 0.0
        elif key == ord("h"):
            soft = not soft
        elif key in (ord("["), ord("-")):
            radius = max(1, radius - (1 if radius <= 10 else 2))
        elif key in (ord("]"), ord("="), ord("+")):
            radius = min(40, radius + (1 if radius < 10 else 2))
        elif key == ord("v"):
            view_mode = (view_mode + 1) % 3
        elif key == ord("z"):
            if undo_stack:
                alpha = undo_stack.pop()
                dirty = True
        elif key == ord("s"):
            save_alpha()
        elif key in (13, ord("n")):  # Enter or N -> save & finish this crop
            save_alpha()
            cv2.destroyWindow(win)
            return True
        elif key in (ord("q"), 27):
            if dirty:
                save_alpha()
            cv2.destroyWindow(win)
            return False


def main() -> None:
    GT_ALPHA_DIR.mkdir(parents=True, exist_ok=True)
    coords_path = GT_ALPHA_DIR / "crop_coords.json"
    coords = json.loads(coords_path.read_text(encoding="utf-8")) if coords_path.exists() else {}

    for stem in TARGETS:
        img_path = PROCESSED_DIR / f"{stem}.png"
        if not img_path.exists():
            print(f"Missing {img_path}. Run Downscaler.py first.")
            return

        img_bgr = cv2.imread(str(img_path))
        tri_path = TRIMAP_DIR / f"trimap_{stem}.png"
        trimap = cv2.imread(str(tri_path), cv2.IMREAD_GRAYSCALE) if tri_path.exists() else None

        box = pick_crop_box(stem, img_bgr, trimap, coords.get(stem))
        if box is None:
            print("Cancelled.")
            break

        coords[stem] = box
        coords_path.write_text(json.dumps(coords, indent=2), encoding="utf-8")

        x, y, sz = box["x"], box["y"], box["size"]
        crop_bgr = img_bgr[y : y + sz, x : x + sz]
        trimap_crop = trimap[y : y + sz, x : x + sz] if trimap is not None else None

        crop_path = GT_ALPHA_DIR / f"crop_{stem}.png"
        cv2.imwrite(str(crop_path), crop_bgr)
        print(f"Saved crop: {crop_path} at ({x}, {y})")

        out_alpha_path = GT_ALPHA_DIR / f"gt_alpha_{stem}.png"
        keep_going = paint_alpha_gt(stem, crop_bgr, trimap_crop, out_alpha_path)
        if not keep_going:
            break

    cv2.destroyAllWindows()
    print(f"Done! Check {GT_ALPHA_DIR}")


if __name__ == "__main__":
    main()
