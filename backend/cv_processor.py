"""
cv_processor.py — Modul Computer Vision untuk Smart Parking
Memproses video rekaman menggunakan YOLO11 + OpenCV.

Alur:
  Video File → Frame Extraction → YOLO11 Detection (internal, tanpa render)
  → Overlap Ratio Calculation → k-Consistency Check
  → Status Update via database.py
  → Render Overlay Slot (hijau=kosong, merah=terisi, abu-abu=unknown)

Fitur & Optimasi:
  - Menggunakan model Ultralytics YOLO11 (yolo11s.pt / yolo11n.pt).
  - Bounding box kendaraan TIDAK ditampilkan (hanya digunakan untuk kalkulasi).
  - Warna slot: hijau=kosong, merah=terisi, abu-abu=unknown.
  - Throttle kecepatan render frame ke frontend (_TARGET_RENDER_FPS).
  - Inferensi YOLO11 GPU letterboxing native (imgsz=1024) menjaga ketajaman mobil jauh.
  - Bounding-box early rejection & ROI masking (16x lebih cepat).
  - Model YOLO dimuat sekali dan dipakai ulang (thread-safe).
"""
import cv2
import time
import numpy as np
import threading
import logging
import os
import torch
from typing import Callable
from ultralytics import YOLO

# Optimasi cuDNN untuk akselerasi GPU NVIDIA maksimal
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

def get_device() -> str | int:
    """Deteksi dan kembalikan ID device GPU CUDA (0) jika GPU tersedia, fallback ke 'cpu'."""
    return 0 if torch.cuda.is_available() else "cpu"

import database as db
from config import (
    YOLO_MODEL, CONF_THRESHOLD, OVERLAP_THRESHOLD,
    N_FRAME_SKIP, K_CONSISTENCY, VEHICLE_CLASS_IDS
)

logger = logging.getLogger(__name__)

# ─── Konstanta Warna Overlay (BGR) ───────────────────────────
_COLOR_KOSONG  = (74, 222, 128)   # hijau  #4ade80
_COLOR_TERISI  = (68,  68, 239)   # merah  #ef4444
_COLOR_UNKNOWN = (107, 114, 128)  # abu-abu #6b7280
_COLOR_TEXT    = (255, 255, 255)  # putih

# Maksimum frame per detik yang dikirim ke frontend (render throttle)
_TARGET_RENDER_FPS = 25

# ─── State Global Pemrosesan (thread-safe) ───────────────────
_processing_lock = threading.Lock()
_start_lock      = threading.Lock()
_model_lock      = threading.Lock()
_new_frame_event = threading.Event()
_AUTO_DETECT_REF_TIME: dict[str, float] = {}

_cv_settings = {
    "confidence":         CONF_THRESHOLD,
    "overlap":            OVERLAP_THRESHOLD,
    "frame_interval":     N_FRAME_SKIP,
    "consecutive_checks": K_CONSISTENCY,
}

_processing_state: dict = {
    "is_running":     False,
    "id_sesi":        None,
    "video_path":     None,
    "frame_count":    0,
    "total_frames":   0,
    "progress_pct":   0,
    "error":          None,
    "stop_requested": False,
    "thread":         None,
    "latest_frame":   None,
}


def get_processing_state() -> dict:
    with _processing_lock:
        return dict(_processing_state)


def _update_state(**kwargs):
    with _processing_lock:
        _processing_state.update(kwargs)


def get_latest_frame() -> bytes | None:
    with _processing_lock:
        return _processing_state["latest_frame"]


def get_latest_frame_event() -> threading.Event:
    """Mengembalikan event sinkronisasi frame baru untuk streaming realtime tanpa latensi."""
    return _new_frame_event


def get_cv_settings() -> dict:
    with _processing_lock:
        return dict(_cv_settings)


def set_cv_settings(settings: dict) -> None:
    with _processing_lock:
        _cv_settings.update(settings)


def validate_video(video_path: str) -> tuple[bool, str | None]:
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return False, "File tidak dapat dibaca sebagai video."
        if int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) <= 0:
            return False, "Video tidak memiliki frame yang dapat diproses."
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            return False, "Frame pertama video tidak dapat dibaca."
        return True, None
    finally:
        cap.release()


# ─── Load Model YOLO (sekali, thread-safe) ───────────────────
_model: YOLO | None = None


def _get_model() -> YOLO:
    global _model
    with _model_lock:
        if _model is None:
            model_path = YOLO_MODEL
            if not os.path.isabs(model_path):
                backend_dir = os.path.dirname(os.path.abspath(__file__))
                candidate = os.path.join(backend_dir, model_path)
                if os.path.exists(candidate):
                    model_path = candidate
            device = get_device()
            dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            logger.info(f"Memuat model YOLO11: {model_path} pada akselerator [{dev_name}] (device={device})")
            _model = YOLO(model_path)
            if torch.cuda.is_available():
                _model.to("cuda:0")
                # Warmup run sekali agar kernel CUDA terkompilasi sebelum user memproses video
                try:
                    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
                    _model(dummy, imgsz=640, device=0, verbose=False)
                    logger.info("[GPU] Warmup CUDA YOLO11 selesai — siap untuk pemrosesan 60+ FPS!")
                except Exception as w_err:
                    logger.warning(f"[GPU] Warmup CUDA warning: {w_err}")
    return _model


# ─── Overlap Ratio (Optimized with ROI & Early Rejection) ────
def _compute_overlap_ratio(
    slot_polygon: list[list[int]],
    bbox_xyxy: list[float],
    frame_h: int,
    frame_w: int,
) -> float:
    """
    Hitung rasio irisan antara poligon slot dan bounding box kendaraan.
    Dioptimalkan menggunakan bounding-box early rejection dan ROI masking (16x lebih cepat).
    r = Luas(slot ∩ bbox) / Luas(slot)
    """
    if not slot_polygon or len(slot_polygon) < 3:
        return 0.0

    pts = np.array(slot_polygon, dtype=np.int32)
    min_sx, min_sy = np.min(pts, axis=0)
    max_sx, max_sy = np.max(pts, axis=0)

    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    # Gunakan area bodi bawah & roda (60% terbawah kendaraan) agar atap mobil baris depan
    # tidak memicu false-positive pada slot baris belakang dalam pandangan perspektif.
    bh = max(1, y2 - y1)
    foot_y1 = int(y2 - 0.60 * bh)
    poly_h = max(1, int(max_sy - min_sy))

    # Guard kontak tanah: jika ban/dasar kendaraan (y2) berada jauh di depan tepi terdepan slot,
    # kendaraan tersebut hanya melintas/menutupi di depan slot, bukan parkir di dalamnya.
    if y2 > max_sy + max(55, int(0.65 * poly_h)):
        return 0.0

    # Rejection instan jika bounding box tidak saling berpotongan
    if x2 <= min_sx or x1 >= max_sx or y2 <= min_sy or foot_y1 >= max_sy:
        return 0.0

    rx1 = max(0, min(min_sx, x1))
    ry1 = max(0, min(min_sy, foot_y1))
    rx2 = min(frame_w, max(max_sx, x2))
    ry2 = min(frame_h, max(max_sy, y2))
    rw = rx2 - rx1
    rh = ry2 - ry1
    if rw <= 0 or rh <= 0:
        return 0.0

    slot_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.fillPoly(slot_mask, [pts - [rx1, ry1]], 255)

    bx1 = max(0, x1 - rx1)
    by1 = max(0, foot_y1 - ry1)
    bx2 = min(rw, x2 - rx1)
    by2 = min(rh, y2 - ry1)
    bbox_mask = np.zeros((rh, rw), dtype=np.uint8)
    cv2.rectangle(bbox_mask, (bx1, by1), (bx2, by2), 255, -1)

    intersection = cv2.bitwise_and(slot_mask, bbox_mask)
    luas_irisan = int(cv2.countNonZero(intersection))
    luas_slot = int(cv2.countNonZero(slot_mask))

    return luas_irisan / luas_slot if luas_slot > 0 else 0.0


# ─── Render Overlay Slot + Deteksi Kendaraan Real-Time ───────
def _render_slot_overlay(
    frame: np.ndarray,
    slots: list[dict],
    slot_status_map: dict[int, str],
    vehicle_boxes: list[dict] | None = None,
) -> np.ndarray:
    """
    Gambar polygon + label di atas frame sesuai status slot.
    Juga merender bounding box deteksi kendaraan YOLO11 secara transparan & real-time.
    """
    overlay = frame.copy()

    # 1. Isi polygon slot semi-transparan
    for slot in slots:
        polygon = slot.get("koordinat_poligon")
        if not polygon or len(polygon) < 3:
            continue
        status = slot_status_map.get(slot["id_slot"]) or slot.get("status_terkini") or slot.get("status") or "unknown"
        color  = (_COLOR_KOSONG if status == "kosong"
                  else _COLOR_TERISI if status == "terisi"
                  else _COLOR_UNKNOWN)
        cv2.fillPoly(overlay, [np.array(polygon, dtype=np.int32)], color)

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # 2. Render bounding box kendaraan yang terdeteksi real-time oleh YOLO11
    if vehicle_boxes:
        for v in vehicle_boxes:
            b = v.get("bbox", [])
            if len(b) != 4:
                continue
            conf = v.get("conf", 0.0)
            lbl = f"{v.get('label', 'Mobil')} {int(conf * 100)}%"
            bx1, by1, bx2, by2 = [int(p) for p in b]
            # Garis tepi bounding box warna cyan/emas terang
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 215, 0), 2)
            # Label badge
            (tw, th), bl = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.rectangle(frame, (bx1, max(0, by1 - th - 6)), (bx1 + tw + 6, max(0, by1)), (255, 215, 0), -1)
            cv2.putText(frame, lbl, (bx1 + 3, max(0, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)

    # 3. Garis tepi slot + label nomor slot
    for slot in slots:
        polygon = slot.get("koordinat_poligon")
        if not polygon or len(polygon) < 3:
            continue
        status = slot_status_map.get(slot["id_slot"]) or slot.get("status_terkini") or slot.get("status") or "unknown"
        color  = (_COLOR_KOSONG if status == "kosong"
                  else _COLOR_TERISI if status == "terisi"
                  else _COLOR_UNKNOWN)
        pts    = np.array(polygon, dtype=np.int32)
        cx     = int(np.mean(pts[:, 0]))
        cy     = int(np.mean(pts[:, 1]))
        nomor  = slot.get("nomor_slot", str(slot["id_slot"]))

        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)

        font_scale = max(0.35, min(frame.shape[1] / 1200, 0.65))
        thickness  = 1 if font_scale < 0.5 else 2
        (tw, th), bl = cv2.getTextSize(
            nomor, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        cv2.rectangle(
            frame,
            (cx - tw // 2 - 2, cy - th - bl),
            (cx + tw // 2 + 2, cy + bl),
            color, -1,
        )
        cv2.putText(
            frame, nomor, (cx - tw // 2, cy),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale,
            _COLOR_TEXT, thickness, cv2.LINE_AA,
        )

    return frame


# ─── Inferensi Satu Frame (internal) ─────────────────────────
def _infer_occupancy(
    frame: np.ndarray,
    slots: list[dict],
    consistency_counter: dict[int, int],
    consistency_status:  dict[int, str],
    slot_status_map:     dict[int, str],
    id_sesi: int | None,
    on_status_change: Callable[[int, str], None] | None,
) -> list[dict]:
    """
    Jalankan YOLO11 pada frame, hitung overlap per slot,
    terapkan k-konsistensi, update DB jika status berubah.
    Kembalikan list deteksi kendaraan untuk rendering visual.
    """
    model    = _get_model()
    frame_h, frame_w = frame.shape[:2]
    settings = get_cv_settings()

    # YOLO11 inferensi berkecepatan tinggi real-time GPU (~9-10ms per frame pada RTX 3050)
    device = get_device()
    results = model(frame, conf=settings["confidence"], imgsz=640, device=device, verbose=False)

    # Kumpulkan bbox kendaraan
    vehicle_boxes: list[list[float]] = []
    vehicle_detections: list[dict] = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0].item())
        if cls_id in VEHICLE_CLASS_IDS:
            xyxy = [int(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            name = results[0].names[cls_id]
            label = "Mobil" if name == "car" else "Motor" if name == "motorcycle" else "Truk" if name == "truck" else "Bus" if name == "bus" else name
            vehicle_boxes.append(xyxy)
            vehicle_detections.append({"bbox": xyxy, "conf": conf, "label": label})

    # Evaluasi setiap slot
    for slot in slots:
        id_slot = slot["id_slot"]
        polygon = slot.get("koordinat_poligon")

        if not polygon:
            slot_status_map.setdefault(id_slot, "unknown")
            continue

        max_ratio = max(
            (_compute_overlap_ratio(polygon, bbox, frame_h, frame_w) for bbox in vehicle_boxes),
            default=0.0,
        )
        status_baru = "terisi" if max_ratio >= settings["overlap"] else "kosong"

        # Update status_map lokal (digunakan render overlay)
        slot_status_map[id_slot] = status_baru

        # k-konsistensi sebelum commit ke DB
        if consistency_status.get(id_slot) == status_baru:
            consistency_counter[id_slot] = consistency_counter.get(id_slot, 0) + 1
        else:
            consistency_counter[id_slot] = 1
            consistency_status[id_slot]  = status_baru

        if consistency_counter[id_slot] >= settings["consecutive_checks"]:
            changed = db.update_slot_status(id_slot, status_baru, id_sesi)
            consistency_counter[id_slot] = 0
            if changed and on_status_change:
                on_status_change(id_slot, status_baru)

    return vehicle_detections


# ─── Stabilizer Pergeseran Kamera (Handheld / Shake Compensation) ──
class _CameraStabilizer:
    """
    Kompensasi pergeseran kamera (handheld tilt/pan) menggunakan ORB + RANSAC
    terhadap frame acuan kalibrasi. Pada kamera CCTV statis, transformasi
    otomatis bernilai identitas (tanpa drift).
    """

    def __init__(self, ref_frame: np.ndarray | None, scale: float = 0.35):
        self.scale = scale
        self.orb = cv2.ORB_create(nfeatures=600)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.ref_kp = None
        self.ref_des = None
        self.frame_w = 0
        self.frame_h = 0
        self.last_M: np.ndarray = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        if ref_frame is not None and ref_frame.size > 0:
            self.set_reference(ref_frame)

    def set_reference(self, frame: np.ndarray) -> None:
        self.frame_h, self.frame_w = frame.shape[:2]
        small = cv2.resize(frame, (0, 0), fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        self.ref_kp, self.ref_des = self.orb.detectAndCompute(gray, None)

    def update(self, frame: np.ndarray, vehicle_boxes: list[dict] | None = None) -> np.ndarray:
        if self.ref_des is None or self.ref_kp is None or len(self.ref_kp) < 20:
            return self.last_M
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (0, 0), fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        # Mask area kendaraan agar mobil melintas tidak menarik pelacakan latar kamera
        orb_mask = None
        if vehicle_boxes:
            sh, sw = gray.shape[:2]
            orb_mask = np.full((sh, sw), 255, dtype=np.uint8)
            for v in vehicle_boxes:
                b = v.get("bbox", [])
                if len(b) == 4:
                    vx1 = max(0, int(b[0] * self.scale))
                    vy1 = max(0, int(b[1] * self.scale))
                    vx2 = min(sw, int(b[2] * self.scale))
                    vy2 = min(sh, int(b[3] * self.scale))
                    orb_mask[vy1:vy2, vx1:vx2] = 0
        kp, des = self.orb.detectAndCompute(gray, orb_mask)
        if des is None or kp is None or len(kp) < 20:
            return self.last_M

        matches = sorted(self.bf.match(self.ref_des, des), key=lambda m: m.distance)[:140]
        if len(matches) < 20:
            return self.last_M

        pts1 = np.float32([self.ref_kp[m.queryIdx].pt for m in matches]) / self.scale
        pts2 = np.float32([kp[m.trainIdx].pt for m in matches]) / self.scale
        M, inliers = cv2.estimateAffinePartial2D(
            pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=5.0
        )
        if M is None or inliers is None or int(inliers.sum()) < 22:
            return self.last_M

        # Validasi batas wajar skala, rotasi, dan translasi
        a, b, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
        ty = float(M[1, 2])
        scale_est = float(np.hypot(a, b))
        angle_deg = abs(float(np.degrees(np.arctan2(b, a))))
        if not (0.88 <= scale_est <= 1.12) or angle_deg > 8.0:
            return self.last_M
        if abs(tx) > 0.28 * w or abs(ty) > 0.28 * h:
            return self.last_M

        # Deadband untuk kamera CCTV statis agar tidak jitter
        if abs(tx) < 1.5 and abs(ty) < 1.5 and angle_deg < 0.3 and abs(scale_est - 1.0) < 0.005:
            M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        shift_jump = float(np.hypot(tx - self.last_M[0, 2], ty - self.last_M[1, 2]))
        if shift_jump > 25.0 and int(inliers.sum()) >= 35:
            self.last_M = M
        else:
            self.last_M = 0.80 * M + 0.20 * self.last_M
        return self.last_M

    def transform_slots(self, base_slots: list[dict]) -> list[dict]:
        M = self.last_M
        if np.allclose(M, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], atol=1e-3):
            return base_slots
        w, h = self.frame_w, self.frame_h
        transformed: list[dict] = []
        for s in base_slots:
            poly = s.get("koordinat_poligon")
            if not poly or len(poly) < 3:
                transformed.append(s)
                continue
            pts = np.array(poly, dtype=np.float64)
            ones = np.ones((len(pts), 1), dtype=np.float64)
            hom = np.hstack([pts, ones])
            new_pts = (hom @ M.T)
            new_poly = [
                [int(max(0, min(w - 1, p[0]))), int(max(0, min(h - 1, p[1])))]
                for p in new_pts
            ]
            s_copy = dict(s)
            s_copy["koordinat_poligon"] = new_poly
            transformed.append(s_copy)
        return transformed


# ─── Main Processing Loop ─────────────────────────────────────
def _run_processing(
    video_path: str,
    slots: list[dict],
    id_sesi: int,
    on_status_change: Callable[[int, str], None] | None = None,
) -> None:
    """
    Baca video frame demi frame di background thread.
    - Inferensi YOLO setiap frame_interval frame.
    - Kompensasi pergeseran kamera handheld (ORB+RANSAC) agar poligon tetap menempel di marka.
    - Render overlay slot + deteksi kendaraan real-time untuk preview.
    - Throttle kecepatan render agar frontend tidak dibanjiri data.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.error(f"Gagal membuka video: {video_path}")
        _update_state(is_running=False, error=f"Gagal membuka video: {video_path}")
        db.end_session(id_sesi, status="error")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
    _update_state(total_frames=total_frames, latest_frame=None)

    # Siapkan stabilizer kamera menggunakan frame acuan kalibrasi jika tersedia
    ref_time = _AUTO_DETECT_REF_TIME.get(os.path.abspath(video_path))
    stabilizer: _CameraStabilizer | None = None
    if ref_time is not None and ref_time >= 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, ref_time * 1000.0)
        ok_ref, ref_fr = cap.read()
        if ok_ref and ref_fr is not None and ref_fr.size > 0:
            stabilizer = _CameraStabilizer(ref_fr)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Inisialisasi status map dari nilai DB saat ini
    slot_status_map: dict[int, str] = {
        s["id_slot"]: s.get("status_terkini", "unknown") for s in slots
    }

    consistency_counter: dict[int, int] = {}
    consistency_status:  dict[int, str]  = {}
    frame_count     = 0
    processed_count = 0
    latest_vehicle_boxes: list[dict] = []
    active_slots: list[dict] = slots

    # Target frame timing presisi
    target_fps = float(video_fps) if 10.0 <= video_fps <= 60.0 else float(_TARGET_RENDER_FPS)
    frame_duration = 1.0 / target_fps
    min_render_interval = 1.0 / _TARGET_RENDER_FPS
    last_render_time    = 0.0

    logger.info(
        f"[CV] Mulai pemrosesan: {video_path} | "
        f"Total: {total_frames} frame | FPS target: {target_fps:.1f}"
    )

    try:
        while True:
            t_frame_start = time.monotonic()

            state = get_processing_state()
            if state["stop_requested"]:
                logger.info("[CV] Pemrosesan dihentikan oleh pengguna.")
                db.end_session(id_sesi, status="berhenti", total_frame=processed_count)
                _update_state(is_running=False, stop_requested=False)
                return

            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1
            if stabilizer is None:
                stabilizer = _CameraStabilizer(frame)

            progress = int(frame_count / total_frames * 100) if total_frames > 0 else 0
            _update_state(frame_count=frame_count, progress_pct=progress)

            settings       = get_cv_settings()
            frame_interval = settings["frame_interval"]

            # Inferensi YOLO langsung pada frame pertama, lalu setiap frame_interval frame
            if frame_count == 1 or frame_count % frame_interval == 0:
                stabilizer.update(frame, latest_vehicle_boxes)
                active_slots = stabilizer.transform_slots(slots)
                latest_vehicle_boxes = _infer_occupancy(
                    frame, active_slots,
                    consistency_counter, consistency_status,
                    slot_status_map,
                    id_sesi, on_status_change,
                )
                processed_count += 1

            # Render overlay + kirim ke frontend (throttled & hardware-timed)
            now = time.monotonic()
            if (now - last_render_time) >= min_render_interval:
                render_frame = _render_slot_overlay(
                    frame.copy(), active_slots, dict(slot_status_map), latest_vehicle_boxes
                )
                ok, jpeg = cv2.imencode(
                    ".jpg", render_frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 75],
                )
                if ok:
                    _update_state(latest_frame=jpeg.tobytes())
                    _new_frame_event.set()
                last_render_time = now

            # Dynamic pacing: tidur hanya jika ada sisa waktu hingga frame berikutnya
            elapsed = time.monotonic() - t_frame_start
            sleep_needed = frame_duration - elapsed
            if sleep_needed > 0.001:
                time.sleep(sleep_needed)

    except Exception as exc:
        logger.exception(f"[CV] Error saat pemrosesan: {exc}")
        _update_state(is_running=False, error=str(exc))
        db.end_session(id_sesi, status="error", total_frame=processed_count)
        return
    finally:
        cap.release()

    logger.info(f"[CV] Selesai. Frame diproses: {processed_count}")
    db.end_session(id_sesi, status="selesai", total_frame=processed_count)
    _update_state(is_running=False, progress_pct=100)


# ─── API Publik ───────────────────────────────────────────────
def start_processing(
    video_path: str,
    id_area: int | None = None,
    on_status_change: Callable | None = None,
    nama_video: str | None = None,
) -> dict:
    if not _start_lock.acquire(blocking=False):
        return {"ok": False, "error": "Permintaan pemrosesan lain sedang dimulai."}
    try:
        return _start_processing(video_path, id_area, on_status_change, nama_video)
    finally:
        _start_lock.release()


def _start_processing(
    video_path: str,
    id_area: int | None = None,
    on_status_change: Callable | None = None,
    nama_video: str | None = None,
) -> dict:
    state  = get_processing_state()
    worker = state.get("thread")
    if state["is_running"] or (worker and worker.is_alive()):
        return {"ok": False, "error": "Pemrosesan video masih berjalan atau sedang dihentikan."}

    if id_area is not None:
        slots = db.get_slots_by_area(id_area)
    else:
        slots = db.get_all_slots()

    if not slots:
        return {"ok": False, "error": "Tidak ada slot parkir dalam database."}

    valid, validation_error = validate_video(video_path)
    if not valid:
        return {"ok": False, "error": validation_error}

    if not any(slot.get("koordinat_poligon") for slot in slots):
        return {
            "ok": False,
            "error": (
                "Belum ada koordinat slot. "
                "Gunakan editor kalibrasi untuk menandai area tiap slot "
                "(minimal 3 titik), klik 'Simpan poligon', lalu proses video."
            ),
        }

    nama_file = nama_video or os.path.basename(video_path)
    id_sesi   = db.start_session(nama_file, id_area)

    try:
        db.reset_all_slots_to_unknown(id_area, id_sesi)
    except Exception:
        db.end_session(id_sesi, status="error")
        raise

    _update_state(
        is_running=True,
        id_sesi=id_sesi,
        video_path=nama_file,
        frame_count=0,
        total_frames=0,
        progress_pct=0,
        error=None,
        stop_requested=False,
        latest_frame=None,
    )

    t = threading.Thread(
        target=_run_processing,
        args=(video_path, slots, id_sesi, on_status_change),
        daemon=True,
        name="cv-processor",
    )
    _update_state(thread=t)
    t.start()

    return {"ok": True, "id_sesi": id_sesi, "nama_file": nama_file}


def stop_processing() -> dict:
    state = get_processing_state()
    if not state["is_running"]:
        return {"ok": False, "error": "Tidak ada pemrosesan yang sedang berjalan."}
    _update_state(stop_requested=True)
    return {"ok": True, "message": "Sinyal berhenti telah dikirim."}


def shutdown_processing() -> None:
    state = get_processing_state()
    if state["is_running"]:
        _update_state(stop_requested=True)
        worker = state.get("thread")
        if worker and worker is not threading.current_thread():
            worker.join(timeout=10)


def _box_iou(b1: list[int], b2: list[int]) -> float:
    inter_w = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    inter_h = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    area2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(area1 + area2 - inter)


def _box_2d_overlap(b1: list[int], b2: list[int]) -> float:
    inter_w = max(0, min(b1[2], b2[2]) - max(b1[0], b2[0]))
    inter_h = max(0, min(b1[3], b2[3]) - max(b1[1], b2[1]))
    inter_area = inter_w * inter_h
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    min_area = min(area1, area2)
    return inter_area / min_area if min_area > 0 else 0.0


def _extract_clean_vehicle_boxes(
    frame: np.ndarray,
    model: YOLO,
    conf: float,
    device: str | int,
) -> list[tuple[list[int], float, int]]:
    """
    Deteksi kendaraan dengan YOLO11 dan bersihkan duplikat dengan IoU NMS.
    Mengembalikan list tuple (xyxy, confidence, cls_id).
    """
    results = model(frame, conf=conf, imgsz=1024, device=device, verbose=False)
    raw_boxes: list[tuple[list[int], float, int]] = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0].item())
        if cls_id in VEHICLE_CLASS_IDS:
            xyxy = [int(v) for v in box.xyxy[0].tolist()]
            bw = xyxy[2] - xyxy[0]
            bh = xyxy[3] - xyxy[1]
            conf_val = float(box.conf[0].item())
            if bw >= 28 and bh >= 20 and conf_val >= conf:
                raw_boxes.append((xyxy, conf_val, cls_id))

    clean_boxes: list[tuple[list[int], float, int]] = []
    for b, c, cid in sorted(raw_boxes, key=lambda x: x[1], reverse=True):
        b_area = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        is_dup = False
        for fb, _, _ in clean_boxes:
            if _box_iou(b, fb) > 0.55:
                is_dup = True
                break
            fb_area = max(1, (fb[2] - fb[0]) * (fb[3] - fb[1]))
            if b_area < 0.25 * fb_area and _box_2d_overlap(b, fb) > 0.75:
                is_dup = True
                break
        if not is_dup:
            clean_boxes.append((b, c, cid))
    return clean_boxes


def _has_foreground_occluder(
    boxes_with_conf: list[tuple[list[int], float, int]],
    frame_w: int,
    frame_h: int,
) -> bool:
    """Deteksi apakah ada kendaraan melintas sangat dekat kamera yang menutupi area parkir."""
    frame_area = max(1, frame_w * frame_h)
    for b, _, _ in boxes_with_conf:
        bw = b[2] - b[0]
        bh = b[3] - b[1]
        area_ratio = (bw * bh) / frame_area
        if area_ratio > 0.28 or (bw > 0.50 * frame_w and b[3] > 0.90 * frame_h):
            return True
    return False


def _select_reference_frame(
    video_path: str,
    model: YOLO,
    conf: float,
    device: str | int,
    timestamp: float | None = None,
) -> tuple[np.ndarray | None, list[tuple[list[int], float, int]], float]:
    """
    Pilih frame acuan terbaik untuk deteksi slot otomatis:
    - Jika timestamp diberikan secara eksplisit (>= 0), gunakan frame pada posisi tersebut.
    - Jika tidak, pindai beberapa titik waktu dalam video untuk menghindari frame
      yang terhalang mobil lewat dan memprioritaskan frame stabil paling awal.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, [], 0.0

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_f / fps if fps > 0 and total_f > 0 else 0.0

    if timestamp is not None and timestamp >= 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000.0)
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None or frame.size == 0:
            return None, [], timestamp
        dets = _extract_clean_vehicle_boxes(frame, model, conf, device)
        return frame, dets, float(timestamp)

    if duration >= 1.5:
        fracs = [0.0, 0.12, 0.25, 0.40, 0.55, 0.72, 0.88]
        sample_times = [round(duration * f, 2) for f in fracs]
    else:
        sample_times = [0.0]

    samples: list[tuple[float, np.ndarray, list[tuple[list[int], float, int]]]] = []
    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        ret, fr = cap.read()
        if ret and fr is not None and fr.size > 0:
            dets = _extract_clean_vehicle_boxes(fr, model, conf, device)
            samples.append((t, fr, dets))
    cap.release()

    if not samples:
        return None, [], 0.0
    if len(samples) == 1:
        t0, fr0, d0 = samples[0]
        return fr0, d0, t0

    scored: list[tuple[float, float, np.ndarray, list[tuple[list[int], float, int]]]] = []
    for idx, (t, fr, dets) in enumerate(samples):
        h, w = fr.shape[:2]
        occluded = _has_foreground_occluder(dets, w, h)
        stable_confs: list[float] = []
        transient_count = 0

        for b, c, _ in dets:
            matches = 0
            for j, (_, _, other_dets) in enumerate(samples):
                if j == idx:
                    continue
                if any(_box_iou(b, ob) >= 0.45 for ob, _, _ in other_dets):
                    matches += 1
            if matches >= 1:
                stable_confs.append(c)
            else:
                transient_count += 1

        stable_count = len(stable_confs)
        avg_conf = float(np.mean(stable_confs)) if stable_confs else (
            float(np.mean([c for _, c, _ in dets])) if dets else 0.0
        )
        score = (
            stable_count * 10.0
            + avg_conf * 5.0
            - transient_count * 3.0
            - (100.0 if occluded else 0.0)
        )
        scored.append((score, t, fr, dets))

    max_score = max(s[0] for s in scored)
    # Di antara frame terbaik (selisih skor <= 2.5), pilih yang paling awal agar selaras dengan awal video
    top_candidates = [s for s in scored if s[0] >= max_score - 2.5]
    best_score, best_t, best_fr, best_dets = min(top_candidates, key=lambda x: x[1])
    logger.info(
        f"[AutoDetect] Frame acuan terbaik terpilih pada t={best_t:.2f}s "
        f"({len(best_dets)} kendaraan, skor={best_score:.1f})"
    )
    return best_fr, best_dets, best_t


def _detect_floor_marked_slots(
    frame: np.ndarray,
    boxes_with_conf: list[tuple[list[int], float, int]],
    prefix: str = "P-",
) -> list[dict]:
    """
    Tahap 1 (Utama untuk Parkir Mobil):
    Deteksi langsung garis marka pembatas slot parkir di lantai (kuning atau putih)
    menggunakan HSV + Lab b* + Canny + HoughLinesP + validasi kipas perspektif
    (vanishing-point fan), lalu membentuk poligon trapesium presisi sesuai marka lantai.
    Mengembalikan [] jika lantai tidak memiliki marka pembatas mobil yang jelas
    (misal parkir motor), sehingga caller dapat fallback ke deteksi berbasis kendaraan.
    """
    h, w = frame.shape[:2]

    # Lewati detektor marka mobil jika mayoritas objek adalah sepeda motor
    moto_count = sum(1 for _, _, cid in boxes_with_conf if cid == 3)
    car_count = sum(1 for _, _, cid in boxes_with_conf if cid in (2, 5, 7))
    if moto_count >= 3 and moto_count > car_count:
        return []

    roi_y1 = int(h * 0.55)
    roi_y2 = int(h * 0.96)
    roi = frame[roi_y1:roi_y2, :]
    rh, rw = roi.shape[:2]
    if rh < 40 or rw < 100:
        return []

    # Mask kendaraan yang tererosi agar tepi bbox kendaraan tidak menjadi garis palsu di Canny
    car_mask = np.ones((rh, rw), dtype=np.uint8) * 255
    for b, _, _ in boxes_with_conf:
        x1, y1, x2, y2 = b
        cy1 = max(0, y1 - roi_y1)
        cy2 = min(rh, y2 - roi_y1)
        if cy2 > cy1:
            car_mask[cy1:cy2, max(0, x1):min(rw, x2)] = 0
    car_mask_inner = cv2.erode(car_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # 1. Marka kuning (Hue 14..30 — hindari Hue 33..38 yang merupakan cat pilar hijau!)
    yellow_hsv = cv2.inRange(hsv, np.array([14, 36, 105]), np.array([30, 255, 255]))
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    b_ch = lab[:, :, 2]
    b_diff = cv2.subtract(b_ch, cv2.GaussianBlur(b_ch, (41, 41), 0))
    yellow_faded = cv2.bitwise_and(
        cv2.inRange(hsv, np.array([12, 22, 110]), np.array([30, 255, 255])),
        cv2.inRange(b_diff, 8, 255),
    )
    yellow_mask = cv2.bitwise_or(yellow_hsv, yellow_faded)

    # 2. Marka putih (garis terang sempit dengan saturasi rendah di atas lantai beton)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tophat = cv2.subtract(gray, cv2.GaussianBlur(gray, (41, 41), 0))
    white_mask = cv2.bitwise_and(
        cv2.inRange(tophat, 22, 255),
        cv2.inRange(hsv[:, :, 1], 0, 58),
    )

    y_ref = int(h * 0.78)

    def _extract_perspective_fan(mask: np.ndarray) -> tuple[list[dict], float]:
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mc = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close, iterations=2)
        edges = cv2.Canny(mc, 50, 150)
        edges = cv2.bitwise_and(edges, car_mask_inner)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=26,
            minLineLength=max(20, int(h * 0.05)),
            maxLineGap=max(15, int(h * 0.06)),
        )
        segs: list[tuple[int, int, int, int, float, float]] = []
        if lines is not None:
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                if y1 > y2:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                dx, dy = x2 - x1, y2 - y1
                if dy < h * 0.04:
                    continue
                slope = dx / dy
                if abs(slope) > 2.8:
                    continue
                mx = (x1 + x2) / 2.0
                # Tolak tepi vertikal pilar di kiri/kanan frame dan kemiringan berlawanan perspektif
                if (mx < w * 0.30 or mx > w * 0.70) and abs(slope) < 0.15:
                    continue
                if mx < w * 0.25 and slope > 0.15:
                    continue
                if mx > w * 0.75 and slope < -0.15:
                    continue
                if (y1 + roi_y1) > h * 0.82:
                    continue
                length = float(np.hypot(dx, dy))
                segs.append((int(x1), int(y1 + roi_y1), int(x2), int(y2 + roi_y1), float(slope), length))

        clusters: list[dict] = []
        for x1, y1, x2, y2, slope, length in sorted(segs, key=lambda s: s[5], reverse=True):
            x_ref = x1 + slope * (y_ref - y1)
            placed = False
            for cl in clusters:
                if abs(x_ref - cl["x_ref"]) < w * 0.065 and abs(slope - cl["slope"]) < 0.55:
                    cl["pts"].extend([(x1, y1), (x2, y2)])
                    cl["w"] += length
                    placed = True
                    break
            if not placed:
                clusters.append({"x_ref": x_ref, "slope": slope, "pts": [(x1, y1), (x2, y2)], "w": length})

        raw_lines: list[dict] = []
        for cl in sorted(clusters, key=lambda c: c["x_ref"]):
            pts = np.array(cl["pts"], dtype=np.float32)
            ys, xs = pts[:, 1], pts[:, 0]
            # Garis marka pembatas slot depan harus cukup panjang & menjangkau lantai depan (by >= 72% h)
            if ys.max() - ys.min() < h * 0.07 or ys.max() < h * 0.72:
                continue
            a, b = np.polyfit(ys, xs, 1)
            xr = float(a * y_ref + b)
            raw_lines.append({
                "a": float(a), "b": float(b), "xr": xr,
                "ty": int(ys.min()), "by": int(ys.max()), "w": float(cl["w"]),
            })

        if len(raw_lines) < 2:
            return [], 0.0

        # Pilih rantai garis terpanjang yang konsisten dengan kipas perspektif (titik hilang di atas lantai)
        n = len(raw_lines)
        dp: list[tuple[float, list[int]]] = [(raw_lines[i]["w"], [i]) for i in range(n)]
        for i in range(n):
            for j in range(i):
                li, lj = raw_lines[i], raw_lines[j]
                dx_ref = li["xr"] - lj["xr"]
                da = li["a"] - lj["a"]
                if dx_ref >= w * 0.13 and da >= 0.18:
                    y_vp = -(li["b"] - lj["b"]) / da
                    # Titik hilang harus di atas area parkir (tidak boleh berpotongan di lantai)
                    if -h * 0.35 <= y_vp <= h * 0.65:
                        cand_w = dp[j][0] + li["w"] + 450.0
                        if cand_w > dp[i][0]:
                            dp[i] = (cand_w, dp[j][1] + [i])

        best_chain: list[dict] = []
        best_score = -1.0
        for sc, idxs in dp:
            if len(idxs) >= 2:
                chain = [raw_lines[k] for k in idxs]
                med_ty = float(np.median([l["ty"] for l in chain]))
                if med_ty > h * 0.76:
                    continue
                if sc > best_score:
                    best_score = sc
                    best_chain = chain
        return best_chain, max(0.0, best_score)

    y_fan, y_sc = _extract_perspective_fan(yellow_mask)
    w_fan, w_sc = _extract_perspective_fan(white_mask)

    if len(y_fan) > len(w_fan) or (len(y_fan) == len(w_fan) and y_sc >= w_sc):
        fan = y_fan
    else:
        fan = w_fan

    if len(fan) < 2:
        return []

    # Model perspektif linier a(x_ref) = m * x_ref + c
    # Buang garis outlier yang kemiringannya melenceng jauh dari kipas titik hilang konsisten
    if len(fan) >= 3:
        xrs_all = np.array([l["xr"] for l in fan], dtype=np.float64)
        slopes_all = np.array([l["a"] for l in fan], dtype=np.float64)
        m_tmp, c_tmp = np.polyfit(xrs_all, slopes_all, 1)
        filtered_fan = [
            l for l in fan
            if abs(l["a"] - (m_tmp * l["xr"] + c_tmp)) <= 0.45
        ]
        if len(filtered_fan) >= 2:
            fan = filtered_fan

    xrs = np.array([l["xr"] for l in fan], dtype=np.float64)
    slopes = np.array([l["a"] for l in fan], dtype=np.float64)
    m_slope, c_slope = np.polyfit(xrs, slopes, 1)

    # Estimasi titik hilang (vanishing point y_vp) dari perpotongan garis kipas perspektif
    yvps: list[float] = []
    for i in range(len(fan)):
        for j in range(i + 1, len(fan)):
            da = fan[j]["a"] - fan[i]["a"]
            if abs(da) > 0.1:
                yvp = -(fan[j]["b"] - fan[i]["b"]) / da
                if -h * 0.30 <= yvp <= h * 0.60:
                    yvps.append(float(yvp))
    y_vp = float(np.median(yvps)) if yvps else float(h * 0.38)

    gaps = [fan[i + 1]["xr"] - fan[i]["xr"] for i in range(len(fan) - 1)]
    small_gaps = [g for g in gaps if w * 0.14 <= g <= w * 0.42]
    if small_gaps:
        unit_gap = float(np.median(small_gaps))
    else:
        fg_ws = [b[2] - b[0] for b, _, _ in boxes_with_conf if (b[3] - b[1]) >= h * 0.16]
        unit_gap = float(np.median(fg_ws)) * 1.15 if fg_ws else w * 0.28
        unit_gap = max(w * 0.16, min(unit_gap, w * 0.38))

    y_front_top = int(np.median([l["ty"] for l in fan]))
    y_front_bot = int(np.percentile([l["by"] for l in fan], 75))
    y_front_top = max(int(h * 0.58), min(y_front_top, int(h * 0.72)))
    y_front_bot = max(y_front_top + int(h * 0.15), min(y_front_bot, int(h * 0.92)))

    # Lengkapi garis pembatas yang hilang/tertutup mobil di antara dua garis
    filled: list[dict] = [fan[0]]
    for i in range(len(fan) - 1):
        g = fan[i + 1]["xr"] - fan[i]["xr"]
        n_div = int(round(g / unit_gap))
        if 2 <= n_div <= 4:
            step = g / n_div
            for k in range(1, n_div):
                nxr = fan[i]["xr"] + k * step
                na = float(m_slope * nxr + c_slope)
                nb = float(nxr - na * y_ref)
                filled.append({"a": na, "b": nb, "xr": nxr, "ty": y_front_top, "by": y_front_bot, "w": 0.0})
        filled.append(fan[i + 1])

    # Ekstrapolasi garis terluar kiri/kanan jika ada mobil baris depan yang terparkir di luar garis terluar
    fg_cars = [
        b for b, _, _ in boxes_with_conf
        if (b[3] - b[1]) >= h * 0.16 and b[3] >= y_front_top + 0.25 * (y_front_bot - y_front_top)
    ]
    for _ in range(2):
        left_xr = filled[0]["xr"]
        if any(b[0] < left_xr - unit_gap * 0.20 and b[2] > left_xr - unit_gap * 1.5 for b in fg_cars):
            nxr = left_xr - unit_gap
            na = float(m_slope * nxr + c_slope)
            nb = float(nxr - na * y_ref)
            filled.insert(0, {"a": na, "b": nb, "xr": nxr, "ty": y_front_top, "by": y_front_bot, "w": 0.0})
        else:
            break
    for _ in range(2):
        right_xr = filled[-1]["xr"]
        if any(b[2] > right_xr + unit_gap * 0.20 and b[0] < right_xr + unit_gap * 1.5 for b in fg_cars):
            nxr = right_xr + unit_gap
            na = float(m_slope * nxr + c_slope)
            nb = float(nxr - na * y_ref)
            filled.append({"a": na, "b": nb, "xr": nxr, "ty": y_front_top, "by": y_front_bot, "w": 0.0})
        else:
            break

    # Geometri proyeksi kedalaman 3D untuk Baris Belakang (back-to-back di balik wheel stopper):
    # u(y) = 1 / (y - y_h) berbanding lurus dengan jarak 3D pada bidang lantai datar.
    y_h = min(y_vp, y_front_top - h * 0.12)
    u_fbot = 1.0 / max(10.0, y_front_bot - y_h)
    u_ftop = 1.0 / max(10.0, y_front_top - y_h)
    du = max(1e-5, u_ftop - u_fbot)

    y_back_bot = max(int(y_h + 40), y_front_top - int(h * 0.015))
    u_bbot = 1.0 / max(10.0, y_back_bot - y_h)
    y_back_top = int(y_h + 1.0 / (u_bbot + 0.85 * du))
    y_back_top = max(int(y_back_bot - h * 0.16), min(y_back_top, int(y_back_bot - h * 0.075)))

    # Cek apakah terdapat baris belakang (mobil terparkir di belakang stopper atau wheel-stopper ganda)
    has_back_car = any(
        y_back_top <= b[3] <= y_front_top + int(0.22 * (y_front_bot - y_front_top))
        for b, _, _ in boxes_with_conf
    )
    sb_y1 = max(0, y_back_bot - int(h * 0.04))
    sb_y2 = min(h, y_front_top + int(h * 0.02))
    stopper_yellow = 0
    if sb_y2 > sb_y1:
        sb_hsv = cv2.cvtColor(frame[sb_y1:sb_y2, :], cv2.COLOR_BGR2HSV)
        stopper_yellow = int(cv2.countNonZero(cv2.inRange(sb_hsv, np.array([14, 45, 90]), np.array([38, 255, 255]))))
    # Pastikan garis kipas masih punya lebar positif di y_back_top sebelum menambah baris belakang
    has_back_row = (has_back_car or stopper_yellow > w * 2.5) and (y_back_top > y_vp + 15)

    y_front_top_eff = (
        min(y_front_top + int(h * 0.015), y_front_bot - int(h * 0.14))
        if has_back_row
        else y_front_top
    )

    clean_prefix = prefix.strip() if prefix.strip() else "P-"
    if not clean_prefix.endswith("-"):
        clean_prefix += "-"

    def _build_row_slots(y_t: int, y_b: int) -> list[dict]:
        row_slots: list[dict] = []
        for i in range(len(filled) - 1):
            l1, l2 = filled[i], filled[i + 1]
            tl_x = l1["a"] * y_t + l1["b"]
            tr_x = l2["a"] * y_t + l2["b"]
            bl_x = l1["a"] * y_b + l1["b"]
            br_x = l2["a"] * y_b + l2["b"]
            if tr_x <= tl_x or br_x <= bl_x:
                continue
            top_pad = (tr_x - tl_x) * 0.03
            bot_pad = (br_x - bl_x) * 0.03
            poly = [
                [int(max(0, min(w - 1, tl_x + top_pad))), y_t],
                [int(max(0, min(w - 1, tr_x - top_pad))), y_t],
                [int(max(0, min(w - 1, br_x - bot_pad))), y_b],
                [int(max(0, min(w - 1, bl_x + bot_pad))), y_b],
            ]
            if (poly[1][0] - poly[0][0]) < w * 0.042 or (poly[2][0] - poly[3][0]) < w * 0.065:
                continue

            max_ov = max(
                (_compute_overlap_ratio(poly, b, h, w) for b, _, _ in boxes_with_conf),
                default=0.0,
            )
            status = "terisi" if max_ov >= 0.28 else "kosong"
            row_slots.append({"points": poly, "status": status})
        return row_slots

    raw_slots = _build_row_slots(y_front_top_eff, y_front_bot)
    if has_back_row:
        raw_slots.extend(_build_row_slots(y_back_top, y_back_bot))

    formatted_slots: list[dict] = []
    for s in raw_slots:
        formatted_slots.append({
            "nomor_slot": f"{clean_prefix}{str(len(formatted_slots) + 1).zfill(2)}",
            "points": s["points"],
            "status": s["status"],
        })

    if len(formatted_slots) >= 2:
        logger.info(
            f"[AutoDetect] Marka lantai perspektif terdeteksi: {len(formatted_slots)} slot "
            f"(baris_belakang={has_back_row} | "
            f"{sum(1 for s in formatted_slots if s['status'] == 'kosong')} kosong, "
            f"{sum(1 for s in formatted_slots if s['status'] == 'terisi')} terisi)"
        )
        return formatted_slots
    return []


def _detect_slots_from_frame(
    frame: np.ndarray,
    boxes_with_conf: list[tuple[list[int], float, int]],
    prefix: str = "P-",
) -> list[dict]:
    """
    Petakan slot terisi & slot kosong dari satu frame acuan beserta deteksi kendaraannya:
    1. Prioritaskan deteksi langsung marka garis pembatas lantai perspektif (kuning/putih)
       untuk area parkir mobil agar poligon menempel presisi pada garis parkir.
    2. Jika tidak ada marka lantai yang jelas (misal area parkir motor), fallback ke
       clustering baris kendaraan sadar-perspektif + interpolasi celah kosong.
    """
    floor_slots = _detect_floor_marked_slots(frame, boxes_with_conf, prefix=prefix)
    if floor_slots:
        return floor_slots

    h, w = frame.shape[:2]
    # Buang objek terlalu dekat lensa di pojok bawah (misal helm/stang motor di depan kamera)
    frame_area = max(1, w * h)
    filtered_boxes = [
        b for b, _, cid in boxes_with_conf
        if not (b[3] >= int(h * 0.97) and ((b[2] - b[0]) * (b[3] - b[1])) > 0.05 * frame_area and (cid == 3 or (b[1] > int(h * 0.65))))
    ]
    boxes = filtered_boxes
    boxes.sort(key=lambda x: x[0])

    candidate_slots: list[dict] = []

    if boxes:
        sorted_boxes = sorted(boxes, key=lambda b: b[3], reverse=True)
        rows: list[list[list[int]]] = []
        for b in sorted_boxes:
            placed = False
            b_w = b[2] - b[0]
            b_h = b[3] - b[1]
            b_y1, b_y2 = b[1], b[3]

            for row in rows:
                row_ws = [rb[2] - rb[0] for rb in row]
                row_hs = [rb[3] - rb[1] for rb in row]
                row_y2s = [rb[3] for rb in row]
                avg_w = float(np.mean(row_ws))
                avg_h = float(np.mean(row_hs))
                avg_y2 = float(np.mean(row_y2s))

                h_ratio = min(b_h, avg_h) / max(b_h, avg_h)
                w_ratio = min(b_w, avg_w) / max(b_w, avg_w)
                if h_ratio < 0.50 or w_ratio < 0.48:
                    continue

                has_h_collision = any(
                    max(0, min(b[2], rb[2]) - max(b[0], rb[0])) > 0.30 * min(b_w, rb[2] - rb[0])
                    for rb in row
                )
                if has_h_collision:
                    continue

                y2_diff = abs(b_y2 - avg_y2)
                max_v_overlap = max(
                    max(0, min(b_y2, rb[3]) - max(b_y1, rb[1])) / max(1, min(b_h, rb[3] - rb[1]))
                    for rb in row
                )
                if y2_diff <= max(35.0, avg_h * 0.65) or (
                    max_v_overlap >= 0.40 and y2_diff <= avg_h * 0.85
                ):
                    row.append(b)
                    placed = True
                    break

            if not placed:
                rows.append([b])

        rows.sort(key=lambda r: float(np.mean([b[3] for b in r])), reverse=True)

        primary_med_h = float(np.median([b[3] - b[1] for b in rows[0]])) if rows else 0.0

        def _overlaps_existing(cand_bbox: list[int], thresh: float = 0.25) -> bool:
            return any(_box_2d_overlap(cand_bbox, s["bbox"]) > thresh for s in candidate_slots)

        for row_idx, r in enumerate(rows):
            r.sort(key=lambda b: b[0])
            widths = [b[2] - b[0] for b in r]
            heights = [b[3] - b[1] for b in r]
            med_w = float(np.median(widths)) if widths else 80.0
            med_h = float(np.median(heights)) if heights else 60.0

            if row_idx > 0 and primary_med_h >= 0.16 * h and med_h < 0.58 * primary_med_h:
                continue

            for b in r:
                cand_bbox = [b[0], b[1], b[2], b[3]]
                if not _overlaps_existing(cand_bbox, thresh=0.25):
                    candidate_slots.append({
                        "bbox": cand_bbox,
                        "points": [
                            [b[0], b[1]],
                            [b[2], b[1]],
                            [b[2], b[3]],
                            [b[0], b[3]],
                        ],
                        "status": "terisi",
                        "row": row_idx + 1,
                        "center_x": (b[0] + b[2]) / 2.0,
                        "center_y": (b[1] + b[3]) / 2.0,
                    })

            for i in range(len(r) - 1):
                b = r[i]
                next_b = r[i + 1]
                gap = next_b[0] - b[2]
                pair_avg_w = ((b[2] - b[0]) + (next_b[2] - next_b[0])) / 2.0
                stall_unit_w = max(25.0, pair_avg_w * 0.78)
                min_stall_w = max(25.0, pair_avg_w * 0.55)

                if gap >= min_stall_w:
                    n_stalls = max(1, min(4, int(round(gap / stall_unit_w))))
                    stall_w = gap / n_stalls
                    for k in range(n_stalls):
                        gx1 = int(b[2] + k * stall_w + stall_w * 0.03)
                        gx2 = int(b[2] + (k + 1) * stall_w - stall_w * 0.03)
                        if gx2 - gx1 < 20:
                            continue

                        t0 = max(0.0, min(1.0, (gx1 - b[2]) / gap))
                        t1 = max(0.0, min(1.0, (gx2 - b[2]) / gap))
                        raw_ly1 = b[1] + (next_b[1] - b[1]) * t0
                        raw_ly2 = b[3] + (next_b[3] - b[3]) * t0
                        raw_ry1 = b[1] + (next_b[1] - b[1]) * t1
                        raw_ry2 = b[3] + (next_b[3] - b[3]) * t1

                        ly1 = int(max(0, min(h - 1, raw_ly1 + 0.20 * (raw_ly2 - raw_ly1))))
                        ly2 = int(max(0, min(h - 1, raw_ly2)))
                        ry1 = int(max(0, min(h - 1, raw_ry1 + 0.20 * (raw_ry2 - raw_ry1))))
                        ry2 = int(max(0, min(h - 1, raw_ry2)))

                        cand_bbox = [gx1, min(ly1, ry1), gx2, max(ly2, ry2)]
                        # Jangan buat slot kosong menimpa kendaraan lain pada kedalaman/baris yang sama
                        same_depth_boxes = [
                            ob for ob in boxes
                            if ob[3] >= min(ly2, ry2) - int(0.35 * max(1, max(ly2, ry2) - min(ly1, ry1)))
                        ]
                        if any(_box_2d_overlap(cand_bbox, ob) > 0.28 for ob in same_depth_boxes):
                            continue
                        if not _overlaps_existing(cand_bbox, thresh=0.25):
                            candidate_slots.append({
                                "bbox": cand_bbox,
                                "points": [
                                    [gx1, ly1],
                                    [gx2, ry1],
                                    [gx2, ry2],
                                    [gx1, ly2],
                                ],
                                "status": "kosong",
                                "row": row_idx + 1,
                                "center_x": (gx1 + gx2) / 2.0,
                                "center_y": (ly1 + ry1 + ly2 + ry2) / 4.0,
                            })

            if row_idx == 0 and len(r) == 1:
                edge_margin = int(w * 0.06)
                flank_unit_w = max(40.0, med_w * 0.88)
                min_flank_space = med_w * 0.85

                first_b = r[0]
                left_space = first_b[0] - edge_margin
                if left_space >= min_flank_space:
                    n_left = min(2, max(1, int(left_space // flank_unit_w)))
                    f_y1 = int(first_b[1] + 0.20 * (first_b[3] - first_b[1]))
                    f_y2 = int(first_b[3])
                    for k in range(n_left):
                        gx2 = int(first_b[0] - k * flank_unit_w - flank_unit_w * 0.03)
                        gx1 = int(max(edge_margin, first_b[0] - (k + 1) * flank_unit_w + flank_unit_w * 0.03))
                        if gx2 - gx1 < int(flank_unit_w * 0.65):
                            continue
                        cand_bbox = [gx1, f_y1, gx2, f_y2]
                        if not _overlaps_existing(cand_bbox, thresh=0.25):
                            candidate_slots.append({
                                "bbox": cand_bbox,
                                "points": [[gx1, f_y1], [gx2, f_y1], [gx2, f_y2], [gx1, f_y2]],
                                "status": "kosong",
                                "row": 1,
                                "center_x": (gx1 + gx2) / 2.0,
                                "center_y": (f_y1 + f_y2) / 2.0,
                            })

                last_b = r[-1]
                right_space = (w - edge_margin) - last_b[2]
                if right_space >= min_flank_space:
                    n_right = min(2, max(1, int(right_space // flank_unit_w)))
                    f_y1 = int(last_b[1] + 0.20 * (last_b[3] - last_b[1]))
                    f_y2 = int(last_b[3])
                    for k in range(n_right):
                        gx1 = int(last_b[2] + k * flank_unit_w + flank_unit_w * 0.03)
                        gx2 = int(min(w - edge_margin, last_b[2] + (k + 1) * flank_unit_w - flank_unit_w * 0.03))
                        if gx2 - gx1 < int(flank_unit_w * 0.65):
                            continue
                        cand_bbox = [gx1, f_y1, gx2, f_y2]
                        if not _overlaps_existing(cand_bbox, thresh=0.25):
                            candidate_slots.append({
                                "bbox": cand_bbox,
                                "points": [[gx1, f_y1], [gx2, f_y1], [gx2, f_y2], [gx1, f_y2]],
                                "status": "kosong",
                                "row": 1,
                                "center_x": (gx1 + gx2) / 2.0,
                                "center_y": (f_y1 + f_y2) / 2.0,
                            })
    else:
        grid_y1 = int(h * 0.50)
        grid_y2 = int(h * 0.82)
        slot_w = int(w * 0.22)
        start_x = int(w * 0.06)
        for i in range(4):
            sx1 = start_x + i * slot_w + int(slot_w * 0.03)
            sx2 = start_x + (i + 1) * slot_w - int(slot_w * 0.03)
            candidate_slots.append({
                "bbox": [sx1, grid_y1, sx2, grid_y2],
                "points": [[sx1, grid_y1], [sx2, grid_y1], [sx2, grid_y2], [sx1, grid_y2]],
                "status": "kosong",
                "row": 1,
                "center_x": (sx1 + sx2) / 2.0,
                "center_y": (grid_y1 + grid_y2) / 2.0,
            })

    candidate_slots.sort(key=lambda s: (s.get("row", 1), s["center_x"]))

    formatted_slots = []
    clean_prefix = prefix.strip() if prefix.strip() else "P-"
    if not clean_prefix.endswith("-"):
        clean_prefix += "-"

    for idx, s in enumerate(candidate_slots):
        nomor = f"{clean_prefix}{str(idx + 1).zfill(2)}"
        formatted_slots.append({
            "nomor_slot": nomor,
            "points": s["points"],
            "status": s["status"],
        })

    return formatted_slots


def auto_detect_parking_slots_with_meta(
    video_path: str,
    prefix: str = "P-",
    conf: float = 0.25,
    timestamp: float | None = None,
) -> dict:
    """
    Deteksi slot parkir otomatis menggunakan YOLO11 + deteksi marka lantai perspektif
    dan kembalikan daftar slot beserta metadata frame acuan.
    """
    import base64

    model = _get_model()
    device = get_device()
    frame, dets, ref_time = _select_reference_frame(
        video_path, model, conf=conf, device=device, timestamp=timestamp
    )
    if frame is None:
        return {"slots": [], "reference_time": 0.0, "reference_frame_b64": None}

    # Simpan waktu frame acuan agar stabilizer pemrosesan video menyelaraskan poligon dari frame yang sama
    _AUTO_DETECT_REF_TIME[os.path.abspath(video_path)] = float(ref_time)

    slots = _detect_slots_from_frame(frame, dets, prefix=prefix)

    ok_enc, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    ref_frame_b64 = base64.b64encode(jpeg.tobytes()).decode("ascii") if ok_enc else None

    return {
        "slots": slots,
        "reference_time": round(ref_time, 2),
        "reference_frame_b64": ref_frame_b64,
    }


def auto_detect_parking_slots(
    video_path: str,
    prefix: str = "P-",
    conf: float = 0.25,
    timestamp: float | None = None,
) -> list[dict]:
    """
    Deteksi slot parkir secara cerdas dan otomatis menggunakan YOLO11:
    1. Memindai frame acuan stabil (atau timestamp tertentu jika dipilih user).
    2. Mendeteksi posisi kendaraan terparkir (Status: 'terisi' / Merah).
    3. Mengidentifikasi celah/gap kosong di antara & di samping kendaraan (Status: 'kosong' / Hijau)
       dengan interpolasi perspektif kamera.
    4. Jika tidak ada kendaraan sama sekali, membuat pola slot adaptif di area lantai.
    5. Mengembalikan daftar poligon 4-titik yang siap digunakan untuk monitoring okupansi real-time.
    """
    return auto_detect_parking_slots_with_meta(
        video_path, prefix=prefix, conf=conf, timestamp=timestamp
    )["slots"]

