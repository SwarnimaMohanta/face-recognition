import cv2
import os
import time

DATASET_DIR = "dataset"

_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Only 3 steps — front, left, right
STEPS = [
    ("front", "STEP 1/3  —  FRONT",      "Look STRAIGHT at the camera",     3),
    ("left",  "STEP 2/3  —  LEFT SIDE",  "Turn your face slowly to the LEFT", 3),
    ("right", "STEP 3/3  —  RIGHT SIDE", "Turn your face slowly to the RIGHT", 3),
]

TOTAL = sum(s[3] for s in STEPS)  # 9


def _safe(text):
    return (text.replace("/", "-").replace("\\", "-")
                .replace(":", "-").replace(" ", "_"))


def detect_face(frame):
    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray  = cv2.equalizeHist(gray)
    faces = _CASCADE.detectMultiScale(gray, 1.1, 6, minSize=(80, 80))
    if len(faces) == 0:
        faces = _CASCADE.detectMultiScale(gray, 1.05, 3, minSize=(50, 50))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def generate_dataset(student_id, name, ui_callback=None):
    folder_name = f"{_safe(student_id)}_{_safe(name)}"
    base_dir    = os.path.join(DATASET_DIR, folder_name)

    for sf in ["front", "left", "right"]:
        os.makedirs(os.path.join(base_dir, sf), exist_ok=True)

    WIN = "Face Capture"
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Warm up
    for _ in range(20):
        cap.read()

    total_saved = 0

    for (subfolder, step_title, step_hint, num_photos) in STEPS:
        save_dir    = os.path.join(base_dir, subfolder)
        saved       = 0
        ready_since = None

        while saved < num_photos:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w  = frame.shape[:2]
            disp  = frame.copy()

            # Guide box
            box_w, box_h = 240, 300
            bx1 = (w - box_w) // 2
            by1 = (h - box_h) // 2
            bx2 = bx1 + box_w
            by2 = by1 + box_h

            face        = detect_face(frame)
            face_in_box = False

            if face is not None:
                fx, fy, fw, fh = face
                fcx = fx + fw // 2
                fcy = fy + fh // 2
                face_in_box = bx1 < fcx < bx2 and by1 < fcy < by2

            # Top bar
            cv2.rectangle(disp, (0, 0), (w, 90), (15, 22, 41), -1)
            cv2.putText(disp, step_title,
                        (18, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (255, 255, 255), 2)

            if face_in_box:
                if ready_since is None:
                    ready_since = time.time()
                remaining = 5.0 - (time.time() - ready_since)

                if remaining > 0:
                    cv2.putText(disp, f"Hold still...  {remaining:.1f}s",
                                (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 220), 2)
                else:
                    # Save full frame
                    if frame.shape[2] == 4:
                        frame_save = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    else:
                        frame_save = frame.copy()

                    fname = f"{subfolder}_{saved:02d}.jpg"
                    cv2.imwrite(os.path.join(save_dir, fname), frame_save,
                                [cv2.IMWRITE_JPEG_QUALITY, 95])

                    saved       += 1
                    total_saved += 1
                    ready_since  = None

                    if ui_callback:
                        ui_callback(int(total_saved / TOTAL * 100))

                    # Flash
                    flash = disp.copy()
                    cv2.rectangle(flash, (0, 0), (w, h), (255, 255, 255), -1)
                    cv2.addWeighted(flash, 0.4, disp, 0.6, 0, disp)
                    cv2.putText(disp, f"✓  Photo {saved}/{num_photos} saved!",
                                (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 100), 2)
                    cv2.imshow(WIN, disp)
                    cv2.waitKey(600)
                    continue
            else:
                ready_since = None
                if face is None:
                    cv2.putText(disp, "No face — move closer / better lighting",
                                (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 140, 255), 2)
                else:
                    cv2.putText(disp, step_hint + "  — center face in box",
                                (18, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 140, 255), 2)

            # Guide box
            box_color = (0, 220, 80) if face_in_box else (80, 160, 255)
            cv2.rectangle(disp, (bx1, by1), (bx2, by2), box_color, 3)
            cl = 26
            for (px, py, dx, dy) in [
                (bx1, by1, 1, 1), (bx2, by1, -1, 1),
                (bx1, by2, 1, -1), (bx2, by2, -1, -1)
            ]:
                cv2.line(disp, (px, py), (px+dx*cl, py), box_color, 4)
                cv2.line(disp, (px, py), (px, py+dy*cl), box_color, 4)

            if face is not None:
                fx, fy, fw2, fh2 = face
                cv2.rectangle(disp, (fx, fy), (fx+fw2, fy+fh2), (0, 200, 255), 2)

            # Progress bar
            cv2.rectangle(disp, (0, h-22), (w, h), (25, 25, 25), -1)
            filled = int(total_saved / TOTAL * w)
            cv2.rectangle(disp, (0, h-22), (filled, h), (0, 210, 80), -1)
            cv2.putText(disp,
                        f"Total: {total_saved}/{TOTAL}   This step: {saved}/{num_photos}   Q = quit",
                        (12, h-6), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)

            cv2.imshow(WIN, disp)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                cap.release()
                cv2.destroyAllWindows()
                if ui_callback:
                    ui_callback(100)
                return total_saved > 0

    # Done screen
    ret, frame = cap.read()
    if ret:
        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        dark  = frame.copy()
        cv2.rectangle(dark, (0, 0), (w, h), (10, 50, 10), -1)
        cv2.addWeighted(dark, 0.72, frame, 0.28, 0, frame)
        cv2.putText(frame, f"All done!  {total_saved} photos saved for {name}",
                    (20, h//2 - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.88, (0, 255, 120), 2)
        cv2.putText(frame, "Go back to the app  ->  click  Train AI Model",
                    (20, h//2 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
        cv2.imshow(WIN, frame)
        cv2.waitKey(3000)

    cap.release()
    cv2.destroyAllWindows()

    if ui_callback:
        ui_callback(100)

    return total_saved > 0