import cv2
import pickle
import numpy as np
import dlib
import face_recognition_models
from database import mark_attendance
import os
import time

ENCODINGS_FILE = "trainer/encodings.pickle"

_CASCADE  = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
_detector = dlib.get_frontal_face_detector()
_sp       = dlib.shape_predictor(
    face_recognition_models.pose_predictor_five_point_model_location())
_facerec  = dlib.face_recognition_model_v1(
    face_recognition_models.face_recognition_model_location())


def _beep():
    try:
        import winsound
        winsound.Beep(1000, 300)
        winsound.Beep(1200, 200)
    except Exception:
        pass


def _safe_reverse(folder_name):
    parts        = folder_name.split("_", 1)
    student_id   = parts[0].replace("-", "/")
    student_name = parts[1].replace("_", " ") if len(parts) > 1 else folder_name
    return student_id, student_name


def load_encodings():
    if not os.path.exists(ENCODINGS_FILE):
        return None
    with open(ENCODINGS_FILE, "rb") as f:
        return pickle.load(f)


def start_recognition(ui_callback=None):
    """Opens OpenCV window with green box scanning — all overlays inside the window."""
    data = load_encodings()
    if data is None or not data["encodings"]:
        return False

    known_encs  = np.array(data["encodings"])
    known_names = data["names"]

    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        return False

    cam.set(cv2.CAP_PROP_FRAME_WIDTH,  800)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 560)

    WIN = "Attendance — Face Recognition  |  Press Q to quit"

    frame_count        = 0
    face_in_box_since  = None
    attendance_marked  = False
    marked_name        = ""
    marked_time        = ""
    show_success_until = 0
    last_face_rect     = None
    last_recognized    = None

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        disp  = frame.copy()

        # ── Guide box dimensions ───────────────────────────────────────────────
        box_w, box_h = 240, 300
        bx1 = (w - box_w) // 2
        by1 = (h - box_h) // 2 + 10
        bx2 = bx1 + box_w
        by2 = by1 + box_h

        # ── Run recognition every 3rd frame ───────────────────────────────────
        frame_count += 1
        if frame_count % 3 == 0:
            rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            dets = _detector(rgb, 1)

            last_face_rect  = None
            last_recognized = None

            for det in dets:
                cx = (det.left() + det.right()) // 2
                cy = (det.top() + det.bottom()) // 2

                # Only process face inside the guide box
                if not (bx1 < cx < bx2 and by1 < cy < by2):
                    continue

                last_face_rect = det
                shape = _sp(rgb, det)
                enc   = np.array(_facerec.compute_face_descriptor(rgb, shape))
                dists = np.linalg.norm(known_encs - enc, axis=1)
                best  = int(np.argmin(dists))

                if dists[best] < 0.55:
                    raw  = known_names[best]
                    sid, sname = _safe_reverse(raw)
                    last_recognized = (sid, sname)

                    if face_in_box_since is None:
                        face_in_box_since = time.time()

                    held = time.time() - face_in_box_since
                    if held >= 2.0 and not attendance_marked:
                        status, d, t       = mark_attendance(sid, sname)
                        attendance_marked  = True
                        marked_name        = sname
                        marked_time        = t
                        show_success_until = time.time() + 5.0
                        _beep()
                        if ui_callback:
                            ui_callback(sid, sname, status)
                else:
                    face_in_box_since = None

            if last_face_rect is None:
                face_in_box_since = None

        # ══ DRAW OVERLAYS ══════════════════════════════════════════════════════

        now = time.time()

        # ── Top bar ────────────────────────────────────────────────────────────
        cv2.rectangle(disp, (0, 0), (w, 90), (15, 22, 41), -1)

        if now < show_success_until:
            # SUCCESS
            cv2.putText(disp, "ATTENDANCE MARKED  ✓",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 120), 2)
            cv2.putText(disp, f"{marked_name}   {marked_time}",
                        (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 180), 2)

        elif last_recognized and face_in_box_since:
            held      = now - face_in_box_since
            remaining = max(0.0, 2.0 - held)
            pct       = min(100, int(held / 2.0 * 100))
            cv2.putText(disp, f"Scanning...  {pct}%   Hold still  {remaining:.1f}s",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 220, 220), 2)
            cv2.putText(disp, f"Detected: {last_recognized[1]}",
                        (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (200, 255, 200), 2)
            # Scan progress bar under top bar
            bar_filled = int(pct / 100 * w)
            cv2.rectangle(disp, (0, 89), (bar_filled, 97), (0, 210, 80), -1)
            cv2.rectangle(disp, (bar_filled, 89), (w, 97), (40, 40, 40), -1)

        elif last_face_rect:
            cv2.putText(disp, "Face detected — not recognized",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (0, 140, 255), 2)
            cv2.putText(disp, "Make sure you are registered and model is trained",
                        (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
        else:
            cv2.putText(disp, "Place your face inside the GREEN BOX",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.82, (255, 255, 255), 2)
            cv2.putText(disp, "Hold still for 2 seconds to mark attendance",
                        (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (160, 160, 160), 1)

        # ── Guide box color ────────────────────────────────────────────────────
        if now < show_success_until:
            box_color = (0, 255, 120)
        elif last_recognized:
            box_color = (0, 220, 80)
        elif last_face_rect:
            box_color = (0, 140, 255)
        else:
            box_color = (80, 160, 255)

        # Draw guide box
        cv2.rectangle(disp, (bx1, by1), (bx2, by2), box_color, 3)

        # Corner accents
        cl = 26
        for (px, py, dx, dy) in [
            (bx1, by1,  1,  1), (bx2, by1, -1,  1),
            (bx1, by2,  1, -1), (bx2, by2, -1, -1)
        ]:
            cv2.line(disp, (px, py), (px + dx*cl, py), box_color, 5)
            cv2.line(disp, (px, py), (px, py + dy*cl), box_color, 5)

        # ── SUCCESS: 100% PRESENT overlay ─────────────────────────────────────
        if now < show_success_until:
            ov = disp.copy()
            cv2.rectangle(ov, (bx1, by1), (bx2, by2), (0, 180, 80), -1)
            cv2.addWeighted(ov, 0.3, disp, 0.7, 0, disp)
            cv2.putText(disp, "100%",
                        (bx1 + 30, by1 + box_h//2 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 120), 5)
            cv2.putText(disp, "PRESENT",
                        (bx1 + 38, by1 + box_h//2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2)

        # ── Face detection box ─────────────────────────────────────────────────
        elif last_face_rect:
            cv2.rectangle(disp,
                          (last_face_rect.left(), last_face_rect.top()),
                          (last_face_rect.right(), last_face_rect.bottom()),
                          (0, 200, 255), 2)

        # ── Bottom bar ─────────────────────────────────────────────────────────
        cv2.rectangle(disp, (0, h-24), (w, h), (20, 20, 20), -1)
        cv2.putText(disp, "Press Q to close",
                    (14, h-7), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (160, 160, 160), 1)

        cv2.imshow(WIN, disp)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()
    return True