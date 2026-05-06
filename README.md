# Webinar Facial Expression Detector

Sistem monitoring ekspresi wajah peserta webinar secara real-time menggunakan pendekatan **hybrid DeepFace + MediaPipe**.

![Python](https://img.shields.io/badge/Python-3.9-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![DeepFace](https://img.shields.io/badge/DeepFace-0.0.79-orange)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.9-red)

---

## Tentang Proyek

Sistem ini dirancang untuk membantu narasumber webinar memantau kondisi peserta secara otomatis melalui kamera. Terdapat **5 kondisi** yang dideteksi secara real-time:

| Kondisi | Sumber Deteksi | Keterangan |
|---|---|---|
| 😊 Senang | DeepFace | Peserta antusias |
| 😃 Tertarik | DeepFace | Peserta aktif terlibat |
| 😐 Netral | DeepFace | Peserta memperhatikan |
| 🤔 Bingung | DeepFace | Ekspresi ketidakpahaman |
| 😴 Mengantuk | MediaPipe EAR | Mata mulai menutup |

Kondisi **wajah tidak terdeteksi** (peserta tidak ada di depan kamera) juga tercatat secara otomatis.

---

## Arsitektur Sistem

Sistem menggunakan dua model secara paralel dengan logika prioritas:

```
Setiap frame   → MediaPipe Face Mesh  → Hitung EAR (Eye Aspect Ratio)
Setiap 8 frame → DeepFace             → Klasifikasi ekspresi

Prioritas:
  1. Wajah tidak terdeteksi (MediaPipe) → Tidak Terdeteksi
  2. EAR < 0.19 selama ≥ 5 analisis    → Mengantuk
  3. Lainnya                            → DeepFace (Senang/Tertarik/Netral/Bingung)
```

**Mengapa hybrid?**
- DeepFace tidak dapat mendeteksi kantuk secara akurat
- MediaPipe menggunakan kalkulasi geometris (EAR) yang jauh lebih ringan dan akurat untuk kantuk
- Kombinasi keduanya menghasilkan sistem yang lebih lengkap dan efisien

---

## Tampilan

Sistem menampilkan HUD (Heads-Up Display) langsung di atas video webcam:
- **Panel atas** — judul & durasi sesi berjalan
- **Label ekspresi** — kondisi dominan saat ini dengan ikon
- **Panel kanan** — bar chart skor 6 kondisi + nilai EAR real-time
- **Panel kiri bawah** — rekap statistik sesi

Di akhir sesi, grafik ringkasan (pie chart + bar chart) disimpan otomatis sebagai file PNG.

---

## Instalasi

### Prasyarat
- Python 3.9
- macOS dengan Apple Silicon (M1/M2/M3) — karena menggunakan `tensorflow-macos`
- Webcam

### Langkah Instalasi

```bash
# 1. Clone repo
git clone https://github.com/harrmahar/webinar-facial-expression-detector.git
cd webinar-facial-expression-detector

# 2. Buat virtual environment
python3.9 -m venv cv-env
source cv-env/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Catatan:** Proses install cukup lama (~500 MB) karena mengunduh TensorFlow dan model DeepFace.

---

## Cara Pakai

```bash
# Aktifkan virtual environment
source cv-env/bin/activate

# Jalankan
python emotion_detector.py
```

### Kontrol Keyboard

| Tombol | Fungsi |
|---|---|
| `Q` | Keluar & tampilkan ringkasan sesi |
| `S` | Simpan screenshot frame saat ini |

---

## Konfigurasi

Parameter dapat disesuaikan di bagian atas `emotion_detector.py`:

```python
ANALYZE_EVERY_N_FRAMES = 8    # Seberapa sering DeepFace dijalankan (lebih tinggi = lebih ringan)
EAR_THRESHOLD = 0.19          # Threshold EAR untuk deteksi mengantuk (turunkan jika kurang sensitif)
EAR_CONSEC_MIN = 5            # Jumlah analisis berturut-urut sebelum dinyatakan mengantuk
```

---

## Dependencies

| Library | Versi | Fungsi |
|---|---|---|
| tensorflow-macos | 2.15.0 | Backend deep learning |
| deepface | 0.0.79 | Analisis ekspresi wajah |
| mediapipe | 0.10.9 | Face mesh & landmark (EAR) |
| opencv-python | 4.x | Pengolahan frame & HUD |
| matplotlib | 3.8.0 | Grafik ringkasan sesi |
| numpy | 1.26.4 | Kalkulasi numerik |

---

## Proyek

Laporan UTS Mata Kuliah Computer Vision — Program Studi S2 Teknik Informatika
