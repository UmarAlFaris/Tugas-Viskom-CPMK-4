# Tugas CPMK 4 - Visi Komputer

- Nama: Umar Al Faris
- NRP: 5054241015
- Track : M -> Matting & Compositing

## Penugasan Berbasis NRP
- D1 = 5 (ganjil): Track M -> Matting & Compositing
- D2 = 1 (`1 mod 3 = 1`): Metode blending pembanding -> Poisson Blending cv2.NORMAL_CLONE
- D3 = 0 (`0 mod 2 = 0`): Variasi matting -> Closed-Form Matting dengan trimap buatan sendiri

## Foto
Seluruh foto di `data/raw/` dipotret sendiri dan ada EXIF. Satu2nya foto manusia adalah foto rambut saya sendiri dan saya consent


## Cara Menjalankan
```bash
# 1. Buat & aktifkan environment Python 3.12
conda create -n cpmk4 python=3.12 -y
conda activate cpmk4
pip install -r requirements.txt

# 2. Reproduksi seluruh eksperimen, tabel, dan gambar dari data/raw/
python run_all.py

# 3. Live demo pada input baru (CLI)
python demo.py --fg <path_fg> --bg <path_bg> --mask <path_trimap_or_binary_mask> --feather 3

# Atau buka demo.ipynb dengan kernel cpmk4
```