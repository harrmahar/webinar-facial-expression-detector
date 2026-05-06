# Panduan Install & Menjalankan Program

## Syarat
- Python 3.9 atau 3.10 (disarankan)
- Webcam terhubung ke laptop
- Koneksi internet (untuk download model pertama kali)

---

## Langkah 1 — Install Python

Cek apakah Python sudah terinstall:
```
python --version
```
Kalau belum, download di: https://www.python.org/downloads/

---

## Langkah 2 — Install Semua Library

Buka Terminal (Mac/Linux) atau Command Prompt (Windows), lalu jalankan:

```
pip install -r requirements.txt
```

Proses ini bisa memakan waktu 5–15 menit tergantung koneksi internet.

---

## Langkah 3 — Jalankan Program

```
python emotion_detector.py
```

> Pertama kali dijalankan, program akan otomatis download model AI (~100 MB).
> Setelah itu langsung muncul jendela webcam.

---

## Kontrol Keyboard

| Tombol | Fungsi |
|--------|--------|
| `Q`    | Keluar & lihat ringkasan sesi |
| `S`    | Simpan screenshot frame saat ini |

---

## Output yang Dihasilkan

- **Jendela real-time**: tampilan webcam dengan kotak wajah, label ekspresi, dan statistik
- **Terminal**: ringkasan persentase ekspresi setelah keluar
- **Grafik PNG**: disimpan otomatis di folder yang sama setelah sesi selesai
- **Folder screenshots/**: berisi screenshot jika menekan tombol S

---

## Troubleshooting

**Kamera tidak terdeteksi:**
Coba ganti baris `cv2.VideoCapture(0)` menjadi `cv2.VideoCapture(1)` di dalam file `emotion_detector.py`

**Program lambat:**
Naikkan nilai `ANALYZE_EVERY_N_FRAMES` di bagian konfigurasi (misalnya dari 8 menjadi 15)

**Error saat install:**
Pastikan pip sudah update: `pip install --upgrade pip`
