# AI Declaration

| No | Alat | Tujuan | Prompt utama | Bagian dari AI | Yang Anda ubah |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | Antigravity (Gemini Neon)  | Membuat kode tools (downscaling, pelukis trimap, dan crop GT alpha) | "make a script that exports all photos to 768x1024... trimap painter... crop picker and soft alpha painter" | `Tools/Downscaler.py`, `Tools/trimap_tool.py`, `Tools/gt_alpha_tool.py` | Mengganti nama modul/fungsi ke `Downscaler.py`, memindahkan helper ke folder `Tools/`, serta melukis sendiri secara manual seluruh 5 trimap dan 2 GT alpha. |
| 2 | Antigravity (Gemini Neon)  | membuat kode pipeline inti Closed-Form Matting, compositing 4 rute, metrik, dan run_all | "proceed on making the main code... split into /codes folder so it is cleaner to read" | `codes/matting.py`, `codes/compositing.py`, `codes/metrics.py`, `run_all.py` | `lpips.LPIPS(net='alex')` crash `UnpicklingError` pada PyTorch 2.6 (`weights_only=True`), diperbaiki dengan `load_lpips_alex()`. |
| 3 | Antigravity (Gemini Neon)  | membuat kode demo | "proceed on making the demo code..." | `demo.py` | make `demo.ipynb` for better visual |