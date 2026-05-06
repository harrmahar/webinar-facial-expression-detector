"""
================================================================
  SISTEM DETEKSI EKSPRESI WAJAH - MONITORING PESERTA WEBINAR
  Proyek UTS Computer Vision - S2 Teknik Informatika
================================================================

Cara pakai:
  1. Install dependencies dulu: pip install -r requirements.txt
  2. Jalankan: python emotion_detector.py
  3. Tekan 'q' untuk keluar dan lihat ringkasan sesi
  4. Tekan 's' untuk simpan screenshot frame saat ini

Sistem hybrid:
  - DeepFace  → Senang, Tertarik, Netral, Bingung
  - MediaPipe → Mengantuk (via Eye Aspect Ratio / EAR)

================================================================
"""

import cv2
import numpy as np
from deepface import DeepFace
import mediapipe as mp
import collections
import time
import os
from datetime import datetime
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


# ─────────────────────────────────────────────
#   KONFIGURASI
# ─────────────────────────────────────────────

ANALYZE_EVERY_N_FRAMES = 8      # Seberapa sering DeepFace dijalankan

FONT_SCALE = 0.7
FONT = cv2.FONT_HERSHEY_SIMPLEX

# EAR (Eye Aspect Ratio) — deteksi mengantuk
EAR_THRESHOLD    = 0.19   # Di bawah nilai ini = mata mulai menutup
EAR_CONSEC_MIN   = 5      # Minimal berapa analisis berturut-turut EAR rendah
                           # sebelum dinyatakan mengantuk

# Landmark index mata di MediaPipe Face Mesh (468 titik)
LEFT_EYE_IDX  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33,  160, 158, 133, 153, 144]

# Mapping DeepFace → kategori webinar
# sad/angry/disgust tidak punya kategori sendiri → fallback ke netral
DEEPFACE_TO_WEBINAR = {
    'happy':    'senang',
    'surprise': 'tertarik',
    'neutral':  'netral',
    'fear':     'bingung',
    'sad':      'netral',
    'angry':    'netral',
    'disgust':  'netral',
}

# Label tampilan
EMOTION_ID = {
    'senang':           'Senang',
    'tertarik':         'Tertarik',
    'netral':           'Netral',
    'bingung':          'Bingung',
    'mengantuk':        'Mengantuk',
    'tidak_terdeteksi': 'Tdk Terdeteksi',
}

# Warna BGR
EMOTION_COLORS = {
    'senang':           (0,   210,   0),
    'tertarik':         (0,   200, 255),
    'netral':           (180, 180, 180),
    'bingung':          (0,   140, 255),
    'mengantuk':        (120,  60, 200),
    'tidak_terdeteksi': (60,   60,  60),
}

# Ikon teks
EMOTION_ICONS = {
    'senang':           ':-)',
    'tertarik':         ':-D',
    'netral':           ':-|',
    'bingung':          ':-?',
    'mengantuk':        '(-_-)',
    'tidak_terdeteksi': '[---]',
}

# Urutan tampil di panel HUD
WEBINAR_ORDER = ['senang', 'tertarik', 'netral', 'bingung',
                 'mengantuk', 'tidak_terdeteksi']


# ─────────────────────────────────────────────
#   FUNGSI EAR
# ─────────────────────────────────────────────

def _eye_coords(landmarks, indices, w, h):
    return [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in indices]


def eye_aspect_ratio(landmarks, eye_indices, w, h):
    """Hitung Eye Aspect Ratio dari landmark MediaPipe."""
    p = _eye_coords(landmarks, eye_indices, w, h)
    # p[0]=sudut kiri, p[3]=sudut kanan, p[1]&p[5], p[2]&p[4] = atas/bawah
    A = np.linalg.norm(np.array(p[1]) - np.array(p[5]))
    B = np.linalg.norm(np.array(p[2]) - np.array(p[4]))
    C = np.linalg.norm(np.array(p[0]) - np.array(p[3]))
    return (A + B) / (2.0 * C) if C > 0 else 0.0


# ─────────────────────────────────────────────
#   FUNGSI MAPPING DEEPFACE → WEBINAR
# ─────────────────────────────────────────────

def map_to_webinar_emotion(raw_emotion, raw_scores):
    """Konversi output DeepFace ke kategori webinar beserta skor yang di-remap."""
    webinar_scores = {
        'senang':   raw_scores.get('happy',    0.0),
        'tertarik': raw_scores.get('surprise', 0.0),
        'netral':   raw_scores.get('neutral',  0.0)
                    + raw_scores.get('sad',     0.0)
                    + raw_scores.get('angry',   0.0)
                    + raw_scores.get('disgust', 0.0),
        'bingung':  raw_scores.get('fear',     0.0),
    }
    webinar_dominant = DEEPFACE_TO_WEBINAR.get(raw_emotion, 'netral')
    return webinar_dominant, webinar_scores


# ─────────────────────────────────────────────
#   HUD
# ─────────────────────────────────────────────

def draw_hud(frame, current_emotion, emotion_scores, emotion_history,
             session_start, ear_value):
    h, w = frame.shape[:2]

    # ── Panel atas ───────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 45), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    elapsed = int(time.time() - session_start)
    mnt, sek = divmod(elapsed, 60)
    jam, mnt = divmod(mnt, 60)
    cv2.putText(frame, "MONITORING EKSPRESI PESERTA", (10, 30),
                FONT, 0.65, (255, 255, 255), 2)
    cv2.putText(frame, f"Durasi: {jam:02d}:{mnt:02d}:{sek:02d}", (w - 220, 30),
                FONT, 0.6, (180, 220, 255), 1)

    # ── Panel kanan: bar chart ekspresi ─────────────────────
    panel_x = w - 220
    panel_y = 60
    panel_w = 210
    panel_h = 30 + len(WEBINAR_ORDER) * 25 + 10

    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay2, 0.70, frame, 0.30, 0, frame)

    cv2.putText(frame, "Skor Ekspresi (%)", (panel_x + 8, panel_y + 20),
                FONT, 0.5, (200, 200, 200), 1)

    bar_start_y = panel_y + 30
    bar_max_w   = 125

    for i, emo in enumerate(WEBINAR_ORDER):
        label = EMOTION_ID.get(emo, emo)
        score = emotion_scores.get(emo, 0)
        color = EMOTION_COLORS.get(emo, (200, 200, 200))
        by    = bar_start_y + i * 25

        cv2.putText(frame, f"{label[:9]:<9}", (panel_x + 5, by + 13),
                    FONT, 0.38, color, 1)

        bar_len = int(score / 100 * bar_max_w)
        cv2.rectangle(frame, (panel_x + 80, by + 2),
                      (panel_x + 80 + bar_max_w, by + 16), (50, 50, 50), -1)
        if bar_len > 0:
            cv2.rectangle(frame, (panel_x + 80, by + 2),
                          (panel_x + 80 + bar_len, by + 16), color, -1)

        cv2.putText(frame, f"{score:.0f}", (panel_x + 80 + bar_max_w + 4, by + 14),
                    FONT, 0.38, (220, 220, 220), 1)

    # ── EAR indicator ────────────────────────────────────────
    if ear_value is not None:
        ear_color = (0, 60, 220) if ear_value < EAR_THRESHOLD else (0, 200, 80)
        cv2.putText(frame, f"EAR: {ear_value:.3f}", (w - 140, panel_y + panel_h + 20),
                    FONT, 0.45, ear_color, 1)

    # ── Panel kiri bawah: rekap sesi ────────────────────────
    if emotion_history:
        total = sum(emotion_history.values())
        stat_x, stat_y = 10, h - 170
        overlay3 = frame.copy()
        cv2.rectangle(overlay3, (stat_x, stat_y),
                      (stat_x + 210, h - 10), (15, 15, 15), -1)
        cv2.addWeighted(overlay3, 0.70, frame, 0.30, 0, frame)

        cv2.putText(frame, "Rekap Sesi", (stat_x + 8, stat_y + 20),
                    FONT, 0.55, (255, 215, 0), 1)

        for j, (emo, cnt) in enumerate(emotion_history.most_common(5)):
            pct   = cnt / total * 100
            label = EMOTION_ID.get(emo, emo)
            color = EMOTION_COLORS.get(emo, (200, 200, 200))
            ey    = stat_y + 40 + j * 24
            cv2.putText(frame, f"{label:<12} {pct:5.1f}%",
                        (stat_x + 8, ey), FONT, 0.46, color, 1)

    # ── Label ekspresi dominan ───────────────────────────────
    if current_emotion:
        color = EMOTION_COLORS.get(current_emotion, (200, 200, 200))
        label = EMOTION_ID.get(current_emotion, current_emotion)
        icon  = EMOTION_ICONS.get(current_emotion, '')
        if current_emotion == 'tidak_terdeteksi':
            cv2.putText(frame, f"Wajah Tidak Terdeteksi {icon}",
                        (10, 75), FONT, FONT_SCALE, color, 2)
        else:
            cv2.putText(frame, f"Ekspresi: {label} {icon}",
                        (10, 75), FONT, FONT_SCALE, color, 2)

    cv2.putText(frame, "[Q] Keluar & Lihat Ringkasan  [S] Screenshot",
                (10, h - 12), FONT, 0.45, (150, 150, 150), 1)

    return frame


# ─────────────────────────────────────────────
#   GRAFIK RINGKASAN
# ─────────────────────────────────────────────

def save_summary_chart(emotion_history, session_start, output_dir):
    if not emotion_history:
        return None

    COLOR_MAP = {
        'senang':           '#00D200',
        'tertarik':         '#00C8FF',
        'netral':           '#B4B4B4',
        'bingung':          '#008CFF',
        'mengantuk':        '#7838C8',
        'tidak_terdeteksi': '#404040',
    }

    total      = sum(emotion_history.values())
    labels     = [EMOTION_ID.get(e, e) for e in emotion_history]
    sizes      = [c / total * 100 for c in emotion_history.values()]
    colors_mpl = [COLOR_MAP.get(e, '#888888') for e in emotion_history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor('#1a1a2e')

    ax1 = axes[0]
    ax1.set_facecolor('#1a1a2e')
    wedges, texts, autotexts = ax1.pie(
        sizes, labels=labels, colors=colors_mpl,
        autopct='%1.1f%%', startangle=140,
        textprops={'color': 'white', 'fontsize': 11}
    )
    for at in autotexts:
        at.set_color('white')
        at.set_fontsize(10)
    ax1.set_title('Distribusi Ekspresi Sesi',
                  color='white', fontsize=13, fontweight='bold')

    ax2 = axes[1]
    ax2.set_facecolor('#1a1a2e')
    bars = ax2.barh(labels, sizes, color=colors_mpl, edgecolor='white', linewidth=0.5)
    ax2.set_xlabel('Persentase (%)', color='white')
    ax2.set_title('Ekspresi Dominan Peserta',
                  color='white', fontsize=13, fontweight='bold')
    ax2.tick_params(colors='white')
    ax2.spines['bottom'].set_color('white')
    ax2.spines['left'].set_color('white')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)
    for bar, size in zip(bars, sizes):
        ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{size:.1f}%', va='center', color='white', fontsize=10)

    elapsed  = int(time.time() - session_start)
    mnt, sek = divmod(elapsed, 60)
    jam, mnt = divmod(mnt, 60)
    ts = datetime.now().strftime('%Y-%m-%d %H:%M')
    plt.suptitle(
        f'Laporan Monitoring Ekspresi Peserta Webinar\n'
        f'Tanggal: {ts}  |  Durasi: {jam:02d}:{mnt:02d}:{sek:02d}  |  Total Sampel: {total}',
        color='white', fontsize=12, y=1.02
    )

    plt.tight_layout()
    out_path = os.path.join(
        output_dir, f"ringkasan_sesi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    )
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    return out_path


# ─────────────────────────────────────────────
#   PROGRAM UTAMA
# ─────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  DETEKSI EKSPRESI WAJAH - MONITORING WEBINAR")
    print("  Sistem Hybrid: DeepFace + MediaPipe EAR")
    print("=" * 60)
    print("\nMembuka kamera... mohon tunggu.")
    print("Tekan  Q  untuk keluar dan lihat ringkasan.")
    print("Tekan  S  untuk simpan screenshot.\n")

    output_dir     = os.path.dirname(os.path.abspath(__file__))
    screenshot_dir = os.path.join(output_dir, "screenshots")
    os.makedirs(screenshot_dir, exist_ok=True)

    # ── Inisialisasi MediaPipe Face Mesh ─────────────────────
    mp_face_mesh = mp.solutions.face_mesh
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    # ── Buka kamera ──────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak terdeteksi. Pastikan webcam terhubung.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── State ─────────────────────────────────────────────────
    frame_count      = 0
    current_emotion  = None
    emotion_scores   = {}
    emotion_history  = collections.Counter()
    session_start    = time.time()
    last_results     = []
    ear_value        = None
    ear_low_count    = 0     # berapa kali berturut-turut EAR di bawah threshold

    print("Kamera aktif! Mulai monitoring...\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal baca frame dari kamera.")
            break

        frame_count += 1
        h_f, w_f = frame.shape[:2]

        # ── MediaPipe: hitung EAR setiap frame ───────────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_result = face_mesh.process(rgb)

        ear_value   = None
        face_in_mp  = False

        if mp_result.multi_face_landmarks:
            lm = mp_result.multi_face_landmarks[0].landmark
            left_ear  = eye_aspect_ratio(lm, LEFT_EYE_IDX,  w_f, h_f)
            right_ear = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w_f, h_f)
            ear_value = (left_ear + right_ear) / 2.0
            face_in_mp = True

            # Gambar titik mata (opsional, bisa dikomentari)
            for idx in LEFT_EYE_IDX + RIGHT_EYE_IDX:
                px = int(lm[idx].x * w_f)
                py = int(lm[idx].y * h_f)
                cv2.circle(frame, (px, py), 2, (0, 255, 200), -1)

        # ── Update EAR consecutive counter ───────────────────
        if ear_value is not None and ear_value < EAR_THRESHOLD:
            ear_low_count += 1
        else:
            ear_low_count = 0

        # ── DeepFace: analisis setiap N frame ────────────────
        if frame_count % ANALYZE_EVERY_N_FRAMES == 0:

            # Prioritas: jika wajah tidak ada sama sekali
            if not face_in_mp:
                current_emotion = 'tidak_terdeteksi'
                emotion_scores  = {}
                emotion_history['tidak_terdeteksi'] += 1

            # Prioritas: mengantuk (EAR rendah cukup lama)
            elif ear_low_count >= EAR_CONSEC_MIN:
                current_emotion = 'mengantuk'
                emotion_scores  = {'mengantuk': 100}
                emotion_history['mengantuk'] += 1

            # Fallback: DeepFace untuk ekspresi lainnya
            else:
                try:
                    results = DeepFace.analyze(
                        frame,
                        actions=['emotion'],
                        enforce_detection=False,
                        silent=True
                    )
                    if not isinstance(results, list):
                        results = [results]

                    last_results = results
                    face_found   = False

                    for res in results:
                        region = res.get('region', {})
                        if region.get('w', 0) < 20 or region.get('h', 0) < 20:
                            continue
                        face_found  = True
                        raw_emotion = res.get('dominant_emotion', 'neutral')
                        raw_scores  = res.get('emotion', {})
                        current_emotion, emotion_scores = map_to_webinar_emotion(
                            raw_emotion, raw_scores
                        )
                        emotion_history[current_emotion] += 1

                    if not face_found:
                        current_emotion = 'tidak_terdeteksi'
                        emotion_scores  = {}
                        emotion_history['tidak_terdeteksi'] += 1

                except Exception:
                    current_emotion = 'tidak_terdeteksi'
                    emotion_scores  = {}
                    emotion_history['tidak_terdeteksi'] += 1

        # ── Gambar kotak wajah dari DeepFace ─────────────────
        for res in last_results:
            region = res.get('region', {})
            rx = region.get('x', 0)
            ry = region.get('y', 0)
            rw = region.get('w', 0)
            rh = region.get('h', 0)
            if rw > 0 and rh > 0:
                color = EMOTION_COLORS.get(current_emotion, (200, 200, 200))
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), color, 2)

        # ── HUD ──────────────────────────────────────────────
        frame = draw_hud(frame, current_emotion, emotion_scores,
                         emotion_history, session_start, ear_value)

        cv2.imshow("Deteksi Ekspresi Wajah  |  Tekan Q untuk keluar", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('Q'):
            break
        elif key == ord('s') or key == ord('S'):
            ts      = datetime.now().strftime('%Y%m%d_%H%M%S')
            ss_path = os.path.join(screenshot_dir, f"screenshot_{ts}.png")
            cv2.imwrite(ss_path, frame)
            print(f"  Screenshot disimpan: {ss_path}")

    # ── Bersihkan ─────────────────────────────────────────────
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    # ── Ringkasan terminal ────────────────────────────────────
    print("\n" + "=" * 60)
    print("  RINGKASAN SESI MONITORING")
    print("=" * 60)

    if emotion_history:
        total    = sum(emotion_history.values())
        elapsed  = int(time.time() - session_start)
        mnt, sek = divmod(elapsed, 60)
        jam, mnt = divmod(mnt, 60)

        print(f"  Durasi sesi  : {jam:02d}:{mnt:02d}:{sek:02d}")
        print(f"  Total sampel : {total}")
        print()
        print(f"  {'Ekspresi':<16}  {'Jumlah':>7}  {'Persen':>8}")
        print(f"  {'-'*37}")

        for emo, cnt in emotion_history.most_common():
            label = EMOTION_ID.get(emo, emo)
            pct   = cnt / total * 100
            print(f"  {label:<16}  {cnt:>7}  {pct:>7.1f}%")

        print("\nMenyimpan grafik ringkasan...")
        chart_path = save_summary_chart(emotion_history, session_start, output_dir)
        if chart_path:
            print(f"  Grafik disimpan: {chart_path}")

    else:
        print("  Tidak ada data ekspresi yang terekam.")

    print("\nProgram selesai. Terima kasih!\n")


if __name__ == "__main__":
    main()
