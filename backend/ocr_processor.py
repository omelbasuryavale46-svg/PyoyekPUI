"""
ocr_processor.py — Modul OCR Cerdas untuk Smart Parking Pakuwon Mall Jogja
Membaca kode tiang/pilar parkir (blok & lantai) dari video rekaman menggunakan EasyOCR + OpenCV.

Fitur Utama:
  1. Ekstrak multi-frame cerdas dari berbagai durasi video (prioritas frame tidak buram).
  2. Preprocessing OpenCV (CLAHE, Bilateral Denoising, Unsharp Sharpening, Binarization).
  3. Deteksi tiang/pilar dan crop khusus pada area tulisan/pelat penanda.
  4. Disambiguasi karakter (misal: 'Bl'/'BI' -> 'B1', 'D2O' -> 'D20', 'B2i' -> 'B2').
  5. Pengelompokan & voting konsistensi multi-frame dengan skor keyakinan (confidence).
  6. Bukti visual lengkap: Frame beranotasi tiang, crop tiang, dan crop tulisan resolusi tinggi.
"""
import cv2
import re
import logging
import base64
import threading
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)

# ─── EasyOCR Loader ──────────────────────────────────────────
try:
    import easyocr as _easyocr
    _EASYOCR_AVAILABLE = True
except ImportError:
    _easyocr = None
    _EASYOCR_AVAILABLE = False
    logger.warning(
        "[OCR] EasyOCR belum terinstal di environment. "
        "Jalankan: pip install easyocr"
    )

import torch
_ocr_lock   = threading.Lock()
_ocr_reader = None   # dimuat sekali, dipakai ulang


def _get_reader(languages: list[str] | None = None, gpu: bool | None = None):
    global _ocr_reader
    if not _EASYOCR_AVAILABLE:
        return None
    use_gpu = torch.cuda.is_available() if gpu is None else gpu
    with _ocr_lock:
        if _ocr_reader is None:
            # Gunakan bahasa Inggris ('en') untuk kombinasi huruf-angka kode tiang
            langs = ['en'] if not languages else languages
            dev_str = f"GPU ({torch.cuda.get_device_name(0)})" if use_gpu else "CPU"
            logger.info(f"[OCR] Menginisialisasi EasyOCR reader pada {dev_str} (bahasa: {langs})...")
            _ocr_reader = _easyocr.Reader(langs, gpu=use_gpu, verbose=False)
            logger.info("[OCR] EasyOCR reader berhasil dimuat dan siap digunakan.")
    return _ocr_reader


# ─── Disambiguasi & Heuristik Kode Tiang Parkir ───────────────
# Pola lantai parkir mall (Pakuwon Mall Jogja)
_LANTAI_PATTERNS: list[tuple[re.Pattern, Optional[str]]] = [
    (re.compile(r'^(?:LANTAI[\s\-]+)?(GF|GROUND[\s\-]?FLOOR?)$',   re.I), 'Ground Floor'),
    (re.compile(r'^(?:LANTAI[\s\-]+)?(LG|LOWER[\s\-]?GROUND)$',    re.I), 'Lower Ground'),
    (re.compile(r'^(?:LANTAI[\s\-]+)?(UG|UPPER[\s\-]?GROUND)$',    re.I), 'Upper Ground'),
    (re.compile(r'^(?:LANTAI[\s\-]+)?(RF|ROOF[\s\-]?TOP?|ROOFTOP)$', re.I), 'Rooftop'),
    (re.compile(r'^(?:LEVEL|LT|LANTAI)[\s\-]?([1-9])$',            re.I), None),
    (re.compile(r'^L([1-9])$',                                      re.I), None),
    (re.compile(r'^(?:BASEMENT|B)[\s\-]?([1-5])$',                  re.I), None),
    (re.compile(r'^P[\s\-]?([1-6])$',                               re.I), None),
]

_COMMON_EXCLUDE = {
    'NO', 'ID', 'OK', 'HP', 'CC', 'PC', 'THE', 'AND', 'FOR', 'ARE',
    'NOT', 'TO', 'IN', 'OF', 'DAN', 'DI', 'KE', 'YA', 'INI', 'ITU',
    'EXIT', 'OUT', 'MASUK', 'KELUAR', 'MAX', 'MIN', 'KM', 'VIP',
    'FO', 'PO', 'KO', 'EXPO', 'AZKO', 'SI', 'UC', 'PB', 'AA', 'AB',
    'GM', 'Z33',
}

# Pola plat nomor kendaraan Indonesia / angka 3-4 digit agar tidak pernah dibaca sebagai tiang
_LICENSE_PLATE_RE = re.compile(
    r'(?:^|\b)[A-Z0-9@]{1,2}[\s*"\'\.\-]*\d{3,4}(?:[\s*"\'\.\-]*[A-Z0-9]{1,3})?(?:\b|$)',
    re.I,
)


def is_license_plate_text(raw_text: str) -> bool:
    """Deteksi apakah teks merupakan plat nomor kendaraan (misal: AA 1613 UC, AB 1087 SI, A4*1269 PB)."""
    t = raw_text.strip()
    if not t:
        return False
    # Kode tiang parkir tidak pernah memiliki angka 3-4 digit (seperti 1613, 1269, 1087, 3078)
    if re.search(r'\d{3,}', t):
        return True
    if _LICENSE_PLATE_RE.search(t):
        return True
    return False


def clean_and_disambiguate_text(raw_text: str) -> str:
    """
    Perbaiki salah baca OCR karakter serupa pada kode tiang parkir.
    Contoh:
      - 'Bl' / 'BI' / 'B!' -> 'B1'
      - 'Pl' / 'PI' -> 'P1'
      - 'D2O' -> 'D20' (hanya jika sudah ada digit, bukan kata murni seperti 'FO'/'PO')
      - 'B2i' / 'B2(-' -> 'B2'
      - 'E1q' -> 'E19'
    """
    t = raw_text.strip()
    # Bersihkan simbol/tanda baca asing di tepi (pertahankan strip tengah seperti G-15, J-13)
    t = re.sub(r'^[^\w]+|[^\w]+$', '', t)
    # Normalisasi spasi di sekitar tanda hubung: "G - 15" -> "G-15"
    t = re.sub(r'\s*-\s*', '-', t)

    # 1. Huruf lantai/blok umum + 'l' / 'I' / '|' / '!' -> Digit '1' (misal: Bl -> B1, PI -> P1)
    m1 = re.match(r'^([A-GP])([lI|!1])$', t)
    if m1 and t.upper() not in _COMMON_EXCLUDE:
        return f"{m1.group(1)}1"

    # 2. Huruf + digit tunggal + noise huruf kecil (misal: B2i -> B2, A3a -> A3)
    m2 = re.match(r'^([A-Z]\d)[a-z\(\)\-\;\?\:]+$', t)
    if m2:
        return m2.group(1)

    # 3. Huruf + MINIMAL 1 digit + 'O' -> '0' (misal: D2O -> D20, E2O -> E20; TIDAK mengubah 'FO' -> 'F0')
    m3 = re.match(r'^([A-Z]\d+)O$', t)
    if m3:
        return f"{m3.group(1)}0"

    # 4. Huruf + '1' + 'q' -> '19' (misal: E1q -> E19)
    m4 = re.match(r'^([A-Z])1q$', t)
    if m4:
        return f"{m4.group(1)}19"

    # 5. Kode bertanda hubung dengan salah baca '6-15' -> biarkan jika tidak pasti,
    #    tapi perbaiki 'J-l3'/'J-I3' -> 'J-13', 'G-l5' -> 'G-15'
    m5 = re.match(r'^([A-Z])-([lI])(\d)$', t)
    if m5:
        return f"{m5.group(1)}-1{m5.group(3)}"

    return t


def parse_parking_identifiers(text: str) -> tuple[Optional[str], Optional[str]]:
    """
    Ekstrak kandidat (Lantai, Blok) dari teks penanda tiang yang telah dibersihkan.
    Menolak plat nomor kendaraan dan kalimat poster/iklan panjang.
    """
    if is_license_plate_text(text):
        return None, None

    cleaned = clean_and_disambiguate_text(text).upper()
    if not cleaned or cleaned in _COMMON_EXCLUDE:
        return None, None

    # Teks penanda tiang bersifat ringkas (maks 2 kata & maks 16 karakter)
    if len(cleaned) > 16 or len(cleaned.split()) > 2:
        return None, None

    lantai_found: Optional[str] = None
    blok_found:   Optional[str] = None

    # 1. Periksa kecocokan Lantai (exact full token)
    for pattern, fixed_label in _LANTAI_PATTERNS:
        m = pattern.match(cleaned)
        if m:
            if fixed_label:
                lantai_found = fixed_label
            else:
                num = m.group(1)
                full = m.group(0).upper()
                if full.startswith('B'):
                    lantai_found = f"Basement {num}"
                elif full.startswith('P'):
                    lantai_found = f"P{num}"
                else:
                    lantai_found = f"Level {num}"
            break

    # Jika sudah cocok sebagai penanda lantai (misal P1, P2, B1, LG), jangan diduplikasi jadi blok
    if lantai_found:
        return lantai_found, None

    # 2. Periksa kecocokan Blok / Kode Tiang bertanda hubung (misal: G-15, J-15, J-13, A-02)
    m_hyph = re.match(r'^([A-Z]{1,2})-(\d{1,2})$', cleaned)
    if m_hyph:
        candidate = f"{m_hyph.group(1)}-{m_hyph.group(2)}"
        if candidate not in _COMMON_EXCLUDE:
            blok_found = candidate
            return None, blok_found

    # 3. Periksa kecocokan Blok standar tanpa strip (misal: E19, D19, A1, C2, D20)
    m_std = re.match(r'^([A-Z]{1,2}\d{1,2})$', cleaned)
    if m_std:
        candidate = m_std.group(1)
        if candidate not in _COMMON_EXCLUDE:
            blok_found = candidate

    return lantai_found, blok_found


# ─── Masking Kendaraan via YOLO11 (Anti-Plat Nomor) ──────────
def _detect_vehicle_boxes(frame: np.ndarray) -> list[list[int]]:
    """
    Gunakan model YOLO11 yang sudah tersedia untuk mendeteksi bounding box kendaraan,
    sehingga teks plat nomor di badan mobil/motor tidak pernah dianggap sebagai tiang parkir.
    """
    try:
        import cv_processor as cvp
        model = cvp._get_model()
        device = cvp.get_device()
        results = model(frame, conf=0.22, imgsz=640, device=device, verbose=False)
        h, w = frame.shape[:2]
        boxes: list[list[int]] = []
        for box in results[0].boxes:
            cls_id = int(box.cls[0].item())
            if cls_id in cvp.VEHICLE_CLASS_IDS:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                # Sedikit padding (4%) agar plat nomor di tepi bumper tetap tertutup
                px = int((x2 - x1) * 0.04)
                py = int((y2 - y1) * 0.04)
                boxes.append([
                    max(0, x1 - px),
                    max(0, y1 - py),
                    min(w, x2 + px),
                    min(h, y2 + py),
                ])
        return boxes
    except Exception as e:
        logger.debug(f"[OCR] Skip YOLO vehicle masking: {e}")
        return []


def _bbox_inside_any_vehicle(text_bbox: list[list[int]], vehicle_boxes: list[list[int]]) -> bool:
    """Kembalikan True jika pusat teks atau >= 35% area teks berada di dalam bounding box kendaraan."""
    if not vehicle_boxes or not text_bbox:
        return False
    pts = np.array(text_bbox, dtype=np.int32)
    tx1, ty1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
    tx2, ty2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
    cx = (tx1 + tx2) / 2.0
    cy = (ty1 + ty2) / 2.0
    t_area = max(1, (tx2 - tx1) * (ty2 - ty1))

    for vx1, vy1, vx2, vy2 in vehicle_boxes:
        if vx1 <= cx <= vx2 and vy1 <= cy <= vy2:
            return True
        ix = max(0, min(tx2, vx2) - max(tx1, vx1))
        iy = max(0, min(ty2, vy2) - max(ty1, vy1))
        if (ix * iy) / t_area >= 0.35:
            return True
    return False


# ─── Ekstraksi & Pra-Pemrosesan Citra ─────────────────────────
def _get_blur_score(image: np.ndarray) -> float:
    """Hitung tingkat ketajaman frame dengan varians Laplacian."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _extract_smart_frames(video_path: str, n_frames: int = 10) -> list[tuple[int, np.ndarray, float]]:
    """
    Ambil frame dari rentang video secara merata, kemudian urutkan
    berdasarkan ketajaman frame (hindari frame buram).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    # Ambil sampel dari 8% s/d 92% durasi video
    start = max(0, int(total * 0.08))
    end   = min(total - 1, int(total * 0.92))
    n     = max(3, n_frames)

    indices = [int(start + (end - start) * i / (n - 1)) for i in range(n)]
    extracted: list[tuple[int, np.ndarray, float]] = []

    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            score = _get_blur_score(frame)
            extracted.append((idx, frame, score))

    cap.release()
    # Urutkan dari frame yang paling tajam
    extracted.sort(key=lambda x: x[2], reverse=True)
    return extracted


def preprocess_image_variants(image: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """
    Hasilkan beberapa varian gambar untuk meningkatkan akurasi OCR:
      1. Original (standar)
      2. CLAHE (Contrast Limited Adaptive Histogram Equalization)
      3. Denoised + Unsharp Masking
      4. Otsu Adaptive Binarization
    """
    variants: list[tuple[str, np.ndarray]] = [("original", image)]

    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Varian 2: CLAHE untuk meningkatkan kontras lokal di area tiang
    try:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gray)
        variants.append(("clahe", clahe_img))
    except Exception:
        pass

    # Varian 3: Denoise + Unsharp Masking untuk mempertegas tulisan
    try:
        denoised = cv2.bilateralFilter(gray, 7, 50, 50)
        gaussian = cv2.GaussianBlur(denoised, (0, 0), 2.0)
        sharpened = cv2.addWeighted(denoised, 1.5, gaussian, -0.5, 0)
        variants.append(("sharpened", sharpened))
    except Exception:
        pass

    # Varian 4: Otsu Binarization (teks cat / pelat berlatar kontras)
    try:
        _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(("otsu", binarized))
    except Exception:
        pass

    return variants


def _encode_jpeg_b64(image: np.ndarray, quality: int = 80) -> str:
    """Encode citra OpenCV ke string base64 JPEG."""
    if image is None or image.size == 0:
        return ""
    ok, buf = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        return base64.b64encode(buf.tobytes()).decode('utf-8')
    return ""


# ─── Deteksi Geometris Tiang & Visual Annotations ─────────────
def detect_and_crop_pillar(
    frame: np.ndarray,
    text_bbox: list,
    label: str,
    confidence: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Menganalisis posisi teks penanda tiang, mengestimasi area tiang struktural,
    serta menghasilkan:
      1. annotated_frame : Frame utuh dengan kotak hijau penanda tiang & cyan penanda kode.
      2. pillar_crop     : Crop visual bagian tiang vertikal.
      3. text_crop       : Zoom-in crop khusus pada tulisan kode tiang.
    """
    h, w = frame.shape[:2]

    # Koordinat bounding box teks
    pts = np.array(text_bbox, dtype=np.int32)
    tx1 = max(0, int(np.min(pts[:, 0])))
    ty1 = max(0, int(np.min(pts[:, 1])))
    tx2 = min(w, int(np.max(pts[:, 0])))
    ty2 = min(h, int(np.max(pts[:, 1])))

    tw = tx2 - tx1
    th = ty2 - ty1

    # 1. Text Crop (zoom-in pelat/tulisan dengan sedikit padding)
    pad_x = max(10, int(tw * 0.2))
    pad_y = max(8, int(th * 0.25))
    t_crop_x1 = max(0, tx1 - pad_x)
    t_crop_y1 = max(0, ty1 - pad_y)
    t_crop_x2 = min(w, tx2 + pad_x)
    t_crop_y2 = min(h, ty2 + pad_y)
    text_crop = frame[t_crop_y1:t_crop_y2, t_crop_x1:t_crop_x2].copy()

    # 2. Pillar Structural Estimate: Tiang berbentuk vertikal memanjang ke atas dan bawah
    pill_pad_x = max(25, int(tw * 1.2))
    pill_x1 = max(0, tx1 - pill_pad_x)
    pill_x2 = min(w, tx2 + pill_pad_x)
    pill_y1 = max(0, ty1 - int(th * 2.8))
    pill_y2 = min(h, ty2 + int(th * 4.5))

    pillar_crop = frame[pill_y1:pill_y2, pill_x1:pill_x2].copy()

    # 3. Anotasi pada frame utuh
    annotated = frame.copy()

    # Kotak Tiang (Hijau Emerald #10B981)
    cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), (129, 185, 16), 3)

    # Banner Tiang di atas kotak tiang
    banner_y = max(25, pill_y1 - 6)
    cv2.rectangle(
        annotated,
        (pill_x1, max(0, pill_y1 - 28)),
        (min(w, pill_x1 + 160), pill_y1),
        (129, 185, 16),
        -1
    )
    cv2.putText(
        annotated,
        "TIANG PARKIR",
        (pill_x1 + 6, max(18, pill_y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    # Kotak Teks Penanda (Cyan Terang #06B6D4)
    cv2.rectangle(annotated, (tx1 - 4, ty1 - 4), (tx2 + 4, ty2 + 4), (212, 182, 6), 2)

    # Label Teks Kode & Keyakinan
    badge_text = f"{label} ({int(confidence * 100)}%)"
    (badge_w, badge_h), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    badge_y1 = min(h - 10, ty2 + 24)
    cv2.rectangle(
        annotated,
        (tx1 - 4, ty2 + 4),
        (tx1 + badge_w + 12, badge_y1),
        (0, 0, 0),
        -1
    )
    cv2.putText(
        annotated,
        badge_text,
        (tx1 + 2, badge_y1 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )

    return annotated, pillar_crop, text_crop


# ─── Fungsi Utama Analisis Video OCR ─────────────────────────
def analyze_video(
    video_path: str,
    languages: list[str] | None = None,
    gpu: bool | None = None,
    n_frames: int = 10,
) -> dict:
    """
    Ekstrak frame video, lakukan pencarian tiang parkir dan teks kode
    menggunakan EasyOCR dengan pra-pemrosesan OpenCV.
    """
    result: dict = {
        "ocr_available":         _EASYOCR_AVAILABLE,
        "status":                "not_found",  # 'success' | 'uncertain' | 'not_found' | 'error'
        "status_message":        "",
        "lantai_candidates":     [],
        "blok_candidates":       [],
        "best_frame_b64":        "",   # Annotated frame
        "best_frame_orig_b64":   "",   # Clean original frame
        "pillar_crop_b64":       "",   # Crop bagian tiang
        "text_crop_b64":         "",   # Crop bagian tulisan tiang
        "best_frame_idx":        0,
        "best_text":             "",
        "best_confidence":       0.0,
        "raw_texts":             [],
        "error":                 None,
    }

    if not _EASYOCR_AVAILABLE:
        result["status"] = "error"
        result["status_message"] = "Modul EasyOCR belum terinstal di server Python."
        result["error"] = "EasyOCR tidak tersedia. Instalasi diperlukan."
        return result

    try:
        reader = _get_reader(languages, gpu)
        if reader is None:
            result["status"] = "error"
            result["status_message"] = "Gagal memuat EasyOCR reader model."
            result["error"] = "Reader model tidak dapat diinisialisasi."
            return result

        frames_data = _extract_smart_frames(video_path, n_frames=n_frames)
        if not frames_data:
            result["status"] = "error"
            result["status_message"] = "File video tidak dapat dibuka atau tidak memiliki frame."
            result["error"] = "Tidak ada frame yang dapat diekstrak dari video."
            return result

        # Inisialisasi fallback frame visual (gunakan frame paling tajam)
        best_sharp_idx, fallback_frame, _ = frames_data[0]
        result["best_frame_orig_b64"] = _encode_jpeg_b64(fallback_frame, quality=75)
        result["best_frame_b64"]      = result["best_frame_orig_b64"]
        result["best_frame_idx"]      = best_sharp_idx

        lantai_hits: dict[str, list[dict]] = {}
        blok_hits:   dict[str, list[dict]] = {}
        all_raw_texts: list[str]           = []

        for frame_idx, frame, _blur in frames_data:
            h, w = frame.shape[:2]
            # 1. Deteksi semua kendaraan di frame agar teks plat nomor tidak pernah dianggap tiang
            vehicle_boxes = _detect_vehicle_boxes(frame)

            # 2. Jalankan OCR pada resolusi cukup tinggi (1280px) agar kode tiang menengah tetap terbaca
            scale = min(1.0, 1280 / max(w, h, 1))
            work_frame = cv2.resize(frame, (int(w * scale), int(h * scale))) if scale < 1.0 else frame

            detections: list[tuple[list[list[int]], str, float]] = []
            try:
                raw_dets = reader.readtext(work_frame, detail=1, paragraph=False)
                for bbox, text, conf in raw_dets:
                    orig_bbox = [[int(pt[0] / scale), int(pt[1] / scale)] for pt in bbox]
                    detections.append((orig_bbox, text, float(conf)))
            except Exception as e:
                logger.warning(f"[OCR] Error EasyOCR frame {frame_idx}: {e}")
                continue

            # 3. Jika belum ditemukan kode tiang valid pada pass utama, pindai zona tiang atas-tengah
            #    pada resolusi penuh (100%) untuk menangkap tiang lebih jauh (misal P1 / J-13)
            def _has_valid_pillar(det_list: list[tuple[list[list[int]], str, float]]) -> bool:
                for ob, tx, cf in det_list:
                    if cf < 0.35 or _bbox_inside_any_vehicle(ob, vehicle_boxes):
                        continue
                    pts_arr = np.array(ob, dtype=np.int32)
                    cy_norm = float(np.mean(pts_arr[:, 1])) / max(1, h)
                    if cy_norm > 0.78:
                        continue
                    lc, bc = parse_parking_identifiers(tx)
                    if lc or bc:
                        return True
                return False

            if scale < 0.99 and not _has_valid_pillar(detections):
                band_y1 = int(h * 0.22)
                band_y2 = int(h * 0.62)
                band_crop = frame[band_y1:band_y2, :]
                try:
                    band_dets = reader.readtext(band_crop, detail=1, paragraph=False)
                    for bbox, text, conf in band_dets:
                        orig_bbox = [[int(pt[0]), int(pt[1] + band_y1)] for pt in bbox]
                        detections.append((orig_bbox, text, float(conf)))
                except Exception:
                    pass

            # 4. Fallback CLAHE jika tidak ada deteksi teks sama sekali
            if not detections:
                variants = preprocess_image_variants(work_frame)
                for _vname, vimg in variants[1:2]:
                    try:
                        v_dets = reader.readtext(vimg, detail=1, paragraph=False)
                        for bbox, text, conf in v_dets:
                            orig_bbox = [[int(pt[0] / scale), int(pt[1] / scale)] for pt in bbox]
                            detections.append((orig_bbox, text, float(conf)))
                        if detections:
                            break
                    except Exception:
                        pass

            for orig_bbox, text, conf_val in detections:
                raw_text = text.strip()
                if not raw_text or len(raw_text) < 2:
                    continue

                # Tolak teks yang jatuh di dalam bounding box kendaraan (plat nomor, stiker mobil, helm)
                if _bbox_inside_any_vehicle(orig_bbox, vehicle_boxes):
                    logger.debug(f"[OCR] Abaikan teks pada kendaraan/plat nomor: '{raw_text}'")
                    continue

                # Tolak teks di lantai/jalan bawah (y > 78% tinggi frame)
                pts_arr = np.array(orig_bbox, dtype=np.int32)
                cy_norm = float(np.mean(pts_arr[:, 1])) / max(1, h)
                if cy_norm > 0.78:
                    continue

                all_raw_texts.append(raw_text)

                # Parse kemungkinan kode tiang (Lantai & Blok)
                lantai_cand, blok_cand = parse_parking_identifiers(raw_text)
                if not lantai_cand and not blok_cand:
                    continue

                det_entry = {
                    "raw": raw_text,
                    "confidence": conf_val,
                    "frame_idx": frame_idx,
                    "frame": frame,
                    "bbox": orig_bbox,
                }

                if lantai_cand:
                    lantai_hits.setdefault(lantai_cand, []).append(det_entry)
                if blok_cand:
                    blok_hits.setdefault(blok_cand, []).append(det_entry)

        result["raw_texts"] = sorted(set(all_raw_texts))

        # ─── Agregasi Kandidat Lantai & Blok (Voting Multi-Frame) ─
        lantai_results = []
        for lantai, entries in lantai_hits.items():
            confs = [e["confidence"] for e in entries]
            best_e = max(entries, key=lambda x: x["confidence"])
            lantai_results.append({
                "value": lantai,
                "count": len(entries),
                "confidence": round(sum(confs) / len(confs), 3),
                "frame_idx": best_e["frame_idx"],
                "source_text": best_e["raw"],
                "_best_entry": best_e,
            })
        lantai_results.sort(key=lambda x: (-x["count"], -x["confidence"]))

        blok_results = []
        for blok, entries in blok_hits.items():
            confs = [e["confidence"] for e in entries]
            best_e = max(entries, key=lambda x: x["confidence"])
            blok_results.append({
                "value": blok,
                "count": len(entries),
                "confidence": round(sum(confs) / len(confs), 3),
                "frame_idx": best_e["frame_idx"],
                "source_text": best_e["raw"],
                "_best_entry": best_e,
            })
        blok_results.sort(key=lambda x: (-x["count"], -x["confidence"]))

        # Pilih bukti visual dari kandidat pemenang konsisten (prioritas blok, lalu lantai)
        winner_entry: dict | None = None
        winner_label = ""
        highest_conf = 0.0
        if blok_results and (not lantai_results or blok_results[0]["count"] >= 2 or blok_results[0]["confidence"] >= 0.45):
            winner_entry = blok_results[0]["_best_entry"]
            winner_label = (
                f"{lantai_results[0]['value']} / {blok_results[0]['value']}"
                if lantai_results
                else blok_results[0]["value"]
            )
            highest_conf = max(
                blok_results[0]["confidence"],
                lantai_results[0]["confidence"] if lantai_results else 0.0,
            )
        elif lantai_results:
            winner_entry = lantai_results[0]["_best_entry"]
            winner_label = lantai_results[0]["value"]
            highest_conf = lantai_results[0]["confidence"]

        # Bersihkan field internal sebelum dikembalikan sebagai JSON
        result["lantai_candidates"] = [{k: v for k, v in r.items() if k != "_best_entry"} for r in lantai_results]
        result["blok_candidates"]   = [{k: v for k, v in r.items() if k != "_best_entry"} for r in blok_results]

        # ─── Bentuk Bukti Visual Beranotasi & Crop ────────────────
        if winner_entry is not None:
            b_frame = winner_entry["frame"]
            b_idx   = winner_entry["frame_idx"]
            b_bbox  = winner_entry["bbox"]
            b_conf  = winner_entry["confidence"]

            annotated_frame, pillar_crop, text_crop = detect_and_crop_pillar(
                b_frame, b_bbox, winner_label, b_conf
            )

            result["best_frame_b64"]      = _encode_jpeg_b64(annotated_frame, quality=80)
            result["best_frame_orig_b64"] = _encode_jpeg_b64(b_frame, quality=80)
            result["pillar_crop_b64"]     = _encode_jpeg_b64(pillar_crop, quality=85)
            result["text_crop_b64"]       = _encode_jpeg_b64(text_crop, quality=90)
            result["best_frame_idx"]      = b_idx
            result["best_text"]           = winner_label
            result["best_confidence"]     = round(highest_conf, 3)

        # ─── Klasifikasi Status Akhir ──────────────────────────────
        has_blok = len(result["blok_candidates"]) > 0
        has_lantai = len(result["lantai_candidates"]) > 0

        if (has_blok or has_lantai) and highest_conf >= 0.50:
            result["status"] = "success"
            found_summary = []
            if has_lantai:
                found_summary.append(f"Lantai '{result['lantai_candidates'][0]['value']}'")
            if has_blok:
                found_summary.append(f"Blok '{result['blok_candidates'][0]['value']}'")
            result["status_message"] = (
                f"Berhasil mengenali penanda tiang parkir: {' dan '.join(found_summary)} "
                f"dengan tingkat keyakinan {int(highest_conf * 100)}%."
            )
        elif (has_blok or has_lantai) and highest_conf < 0.50:
            result["status"] = "uncertain"
            result["status_message"] = (
                f"Hasil identifikasi belum meyakinkan (keyakinan {int(highest_conf * 100)}%). "
                "Silakan periksa atau koreksi secara manual sebelum melanjutkan."
            )
        else:
            result["status"] = "not_found"
            result["status_message"] = (
                "Tidak ditemukan penanda kode tiang yang jelas pada frame acuan video ini. "
                "Pengelola dapat mengisi Lantai dan Blok secara manual."
            )

    except Exception as exc:
        logger.exception(f"[OCR] Terjadi kesalahan saat menganalisis video: {exc}")
        result["status"] = "error"
        result["status_message"] = f"Kesalahan internal saat analisis OCR: {str(exc)}"
        result["error"] = str(exc)

    return result


def is_available() -> bool:
    """Periksa ketersediaan EasyOCR."""
    return _EASYOCR_AVAILABLE


def get_video_frame_b64(
    video_path: str,
    frame_idx: int = 0,
    time_sec: float | None = None,
    quality: int = 80,
) -> str:
    """Ambil satu frame dari video berdasarkan indeks frame atau timestamp detik dan encode ke base64 JPEG."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ""
    try:
        if time_sec is not None and time_sec > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000.0)
        elif frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return ""
        return _encode_jpeg_b64(frame, quality=quality)
    finally:
        cap.release()

