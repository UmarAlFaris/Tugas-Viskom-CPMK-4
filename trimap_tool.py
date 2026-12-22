from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
TRIMAP_DIR = ROOT / "data" / "trimap"

# Trimap grayscale values (strictly 3 values)
BG_VAL = 0
UNK_VAL = 128
FG_VAL = 255
HUD_H = 36

MODE_INFO = {
    FG_VAL: ("FG (255)", (0, 220, 0)),       # Green overlay
    UNK_VAL: ("UNKNOWN (128)", (0, 220, 255)),  # Yellow overlay
    BG_VAL: ("BG / Erase (0)", (200, 200, 200)),
}


def load_or_init_trimap(out_path: Path, shape_hw: tuple[int, int]) -> np.ndarray:
    if out_path.exists():
        mask = cv2.imread(str(out_path), cv2.IMREAD_GRAYSCALE)
        if mask is not None and mask.shape == shape_hw:
            # Snap just in case an external edit touched it
            snapped = np.full_like(mask, UNK_VAL)
            snapped[mask < 64] = BG_VAL
            snapped[mask > 192] = FG_VAL
            return snapped
    return np.full(shape_hw, BG_VAL, dtype=np.uint8)


def render_canvas(
    img_bgr: np.ndarray,
    trimap: np.ndarray,
    mode: int,
    radius: int,
    cursor: tuple[int, int] | None,
    raw_view: bool,
    title_text: str,
) -> np.ndarray:
    if raw_view:
        vis = cv2.cvtColor(trimap, cv2.COLOR_GRAY2BGR)
    else:
        vis = img_bgr.copy()
        overlay = img_bgr.copy()
        overlay[trimap == FG_VAL] = (0, 220, 0)      # Green = FG
        overlay[trimap == UNK_VAL] = (0, 220, 255)  # Yellow = Unknown
        # Dim background slightly so painted regions stand out clearly
        vis[trimap == BG_VAL] = (vis[trimap == BG_VAL] * 0.75).astype(np.uint8)
        painted = trimap != BG_VAL
        vis[painted] = cv2.addWeighted(img_bgr, 0.55, overlay, 0.45, 0)[painted]

    # Brush preview circle
    if cursor is not None:
        _, color = MODE_INFO[mode]
        cv2.circle(vis, cursor, radius, color, 1, cv2.LINE_AA)

    # Top HUD bar stacked above the image (never covers the photo)
    hud = np.full((HUD_H, vis.shape[1], 3), 25, dtype=np.uint8)
    cv2.putText(
        hud,
        title_text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([hud, vis])


def main() -> None:
    fg_paths = sorted(PROCESSED_DIR.glob("fg_*.png"))
    if not fg_paths:
        print(f"No fg_*.png found in {PROCESSED_DIR}. Run Downscaler.py first.")
        return

    TRIMAP_DIR.mkdir(parents=True, exist_ok=True)

    win = "Trimap Painter (1:FG 2:UNK 3:BG | [/]:Size | Z:Undo | V:View | S:Save | N/P:Img | Q:Quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 600, 800)

    idx = 0
    mode = FG_VAL
    radius = 24
    raw_view = False
    drawing = False
    prev_pt: tuple[int, int] | None = None
    cursor: tuple[int, int] | None = None
    dirty = False
    undo_stack: list[np.ndarray] = []

    def load_current():
        nonlocal img_bgr, trimap, out_path, undo_stack, dirty
        fg_path = fg_paths[idx]
        img_bgr = cv2.imread(str(fg_path))
        out_path = TRIMAP_DIR / f"trimap_{fg_path.stem}.png"
        trimap = load_or_init_trimap(out_path, img_bgr.shape[:2])
        undo_stack = []
        dirty = False
        print(f"Loaded [{idx + 1}/{len(fg_paths)}]: {fg_path.name} -> {out_path.name}")

    def save_current():
        nonlocal dirty
        unique_vals = set(np.unique(trimap).tolist())
        assert unique_vals.issubset({BG_VAL, UNK_VAL, FG_VAL}), f"Invalid values: {unique_vals}"
        cv2.imwrite(str(out_path), trimap)
        dirty = False
        print(f"Saved: {out_path} (values present: {sorted(unique_vals)})")

    def on_mouse(event, x, y, flags, _param):
        nonlocal drawing, prev_pt, cursor, radius, dirty
        img_y = y - HUD_H

        if event == cv2.EVENT_MOUSEWHEEL:
            step = 4 if flags > 0 else -4
            radius = max(2, min(120, radius + step))
            return

        if img_y < 0 and not drawing:
            cursor = None
            return

        pt = (max(0, min(img_bgr.shape[1] - 1, x)), max(0, min(img_bgr.shape[0] - 1, img_y)))
        cursor = pt

        if event == cv2.EVENT_LBUTTONDOWN:
            undo_stack.append(trimap.copy())
            if len(undo_stack) > 30:
                undo_stack.pop(0)
            drawing = True
            prev_pt = pt
            cv2.circle(trimap, pt, radius, mode, -1)
            dirty = True
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            if prev_pt is not None:
                cv2.line(trimap, prev_pt, pt, mode, radius * 2)
            cv2.circle(trimap, pt, radius, mode, -1)
            prev_pt = pt
            dirty = True
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            prev_pt = None

    img_bgr: np.ndarray = np.empty(0)
    trimap: np.ndarray = np.empty(0)
    out_path: Path = Path()
    load_current()
    cv2.setMouseCallback(win, on_mouse)

    while True:
        mode_name, _ = MODE_INFO[mode]
        status = "*UNSAVED*" if dirty else "saved"
        view_tag = "RAW" if raw_view else "OVERLAY"
        hud = f"[{idx + 1}/{len(fg_paths)}] {fg_paths[idx].name} | {mode_name} | r={radius} | {view_tag} | {status}"
        frame = render_canvas(img_bgr, trimap, mode, radius, cursor, raw_view, hud)
        cv2.imshow(win, frame)

        key = cv2.waitKey(15) & 0xFF
        if key == 255:
            continue
        elif key == ord("1"):
            mode = FG_VAL
        elif key == ord("2"):
            mode = UNK_VAL
        elif key == ord("3"):
            mode = BG_VAL
        elif key in (ord("["), ord("-")):
            radius = max(2, radius - 4)
        elif key in (ord("]"), ord("="), ord("+")):
            radius = min(120, radius + 4)
        elif key == ord("z"):
            if undo_stack:
                trimap = undo_stack.pop()
                dirty = True
        elif key == ord("c"):
            undo_stack.append(trimap.copy())
            trimap[:] = BG_VAL
            dirty = True
        elif key == ord("v"):
            raw_view = not raw_view
        elif key == ord("s"):
            save_current()
        elif key == ord("n"):
            if dirty:
                save_current()
            idx = (idx + 1) % len(fg_paths)
            load_current()
        elif key == ord("p"):
            if dirty:
                save_current()
            idx = (idx - 1) % len(fg_paths)
            load_current()
        elif key in (ord("q"), 27):  # Q or Esc
            if dirty:
                save_current()
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
