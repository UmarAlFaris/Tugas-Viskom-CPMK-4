# Logbook

## 22/12/2026
### Apa Yang Dicoba
- Menyiapkan repositori dan environment `cpmk4`
- Memotret 13 foto asli + 13 frame NRP (EXIF utuh)
- Menulis dan commit `HIPOTESIS.md` sebelum eksperimen
- Downscale foto ke `768×1024` (ukuran awal terlalu besar)
- Membuat 5 trimap manual (`0 / 128 / 255`) dan 2 GT alpha manual (`200×200`)
- Membuat kode matting, compositing 4 rute, metrik, `run_all.py`, dan `demo.ipynb`

### Hasil Singkat
- Repository, 26 foto EXIF utuh di `data/raw/`, `HIPOTESIS.md`
- 5 trimap di `data/trimap/` dan 2 GT alpha `200×200` di `data/gt_alpha/`
- `python run_all.py` selesai dari awal: SAD/MSE, PSNR/SSIM/LPIPS, Lab Δμ/Δσ, grid, zoom, dan grafik ablation terbentuk

### Keputusan Berikutnya
- Menyebarkan survei buta teracak (`outputs/survey/`) ke ≥ 5 responden
- Melengkapi dokumentasi (`README.md`, `AI_DECLARATION.md`) dan mengecek `demo.ipynb`

## 23/12/2026
### Apa Yang Dicoba
- Mengumpulkan dan merekap hasil survei dari 9 responden
- Memperbarui `.gitignore`, `README.md`, `AI_DECLARATION.md`, dan `LOGBOOK.md`
- Menyiapkan slide presentasi dan video demo

### Hasil Singkat
- Survei 9 responden selesai: Alpha Blend 48/63 (76.2%), Alpha + Lab 9/63, Poisson NORMAL 4/63 (6.3%), Poisson + Lab 2/63 (3.2%)
- Repositori bisa di run dengan satu file `python run_all.py`

### Keputusan Berikutnya
- Menulis analisis Hipotesis vs. Hasil dan Kasus Gagal di slide presentasi
- Export `.pptx` + `.pdf`, rekam video demo