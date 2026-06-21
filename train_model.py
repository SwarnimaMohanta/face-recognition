import os
import pickle
import cv2
import numpy as np
from PIL import Image as PILImage
import dlib

DATASET_DIR    = "dataset"
TRAINER_DIR    = "trainer"
ENCODINGS_FILE = os.path.join(TRAINER_DIR, "encodings.pickle")
TRAIN_FOLDERS  = ["front", "left", "right"]

# Load dlib models via face_recognition_models paths
import face_recognition_models
SP_PATH  = face_recognition_models.pose_predictor_five_point_model_location()
REC_PATH = face_recognition_models.face_recognition_model_location()

detector  = dlib.get_frontal_face_detector()
sp        = dlib.shape_predictor(SP_PATH)
facerec   = dlib.face_recognition_model_v1(REC_PATH)

_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def _encode_image(img_path):
    """
    Use dlib directly — completely bypasses face_recognition wrapper.
    dlib accepts dlib.uint8 image type via dlib.load_rgb_image().
    """
    try:
        # dlib.load_rgb_image returns dlib array — convert to numpy for this build
        img_dlib = dlib.load_rgb_image(img_path)
        img      = np.array(img_dlib, dtype=np.uint8)
        img      = np.ascontiguousarray(img)

        # Detect faces
        dets = detector(img, 1)

        if len(dets) == 0:
            dets = detector(img, 2)

        if len(dets) == 0:
            # Try OpenCV to find face rect, convert to dlib rect
            bgr   = cv2.imread(img_path, cv2.IMREAD_COLOR)
            gray  = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            faces = _CASCADE.detectMultiScale(gray, 1.05, 3, minSize=(50,50))
            if len(faces) == 0:
                print(f"  [skip] no face: {os.path.basename(img_path)}")
                return None
            x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
            dets = [dlib.rectangle(int(x), int(y), int(x+w), int(y+h))]

        # Use largest detection
        det   = max(dets, key=lambda d: d.width() * d.height())
        shape = sp(img, det)
        enc   = facerec.compute_face_descriptor(img, shape)
        enc   = np.array(enc, dtype=np.float64)
        print(f"  [✓] {os.path.basename(img_path)}")
        return enc

    except Exception as e:
        print(f"  [error] {os.path.basename(img_path)}: {e}")
        return None


def train_system(ui_callback=None):
    os.makedirs(TRAINER_DIR, exist_ok=True)

    if not os.path.exists(DATASET_DIR):
        return False, "dataset/ folder not found."

    student_folders = [
        d for d in os.listdir(DATASET_DIR)
        if os.path.isdir(os.path.join(DATASET_DIR, d))
    ]
    if not student_folders:
        return False, "No student folders found in dataset/."

    print(f"[Train] {len(student_folders)} student(s): {student_folders}")

    known_encodings = []
    known_names     = []

    for i, folder in enumerate(student_folders):
        count = 0
        print(f"[Train] → {folder}")

        for sub in TRAIN_FOLDERS:
            sub_dir = os.path.join(DATASET_DIR, folder, sub)
            if not os.path.exists(sub_dir):
                continue
            for img_name in sorted(os.listdir(sub_dir)):
                if not img_name.lower().endswith((".jpg",".jpeg",".png")):
                    continue
                enc = _encode_image(os.path.join(sub_dir, img_name))
                if enc is not None:
                    known_encodings.append(enc)
                    known_names.append(folder)
                    count += 1

        print(f"         {count} encodings saved")
        if ui_callback:
            ui_callback(int(((i+1) / len(student_folders)) * 100))

    if not known_encodings:
        return False, "No faces could be encoded."

    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    msg = f"Trained {len(known_encodings)} encodings for {len(student_folders)} student(s)."
    print(f"[Train] SUCCESS: {msg}")
    if ui_callback:
        ui_callback(100)
    return True, msg


def train_new_student(folder_name, ui_callback=None):
    """
    Incrementally train only one new student.
    Loads existing encodings, adds new student's encodings, saves back.
    folder_name: e.g. "BWU-BTA-23-448_Swarnima_Mohanta"
    """
    os.makedirs(TRAINER_DIR, exist_ok=True)

    student_dir = os.path.join(DATASET_DIR, folder_name)
    if not os.path.exists(student_dir):
        return False, f"Dataset folder not found: {folder_name}"

    # Load existing encodings if pickle exists
    if os.path.exists(ENCODINGS_FILE):
        with open(ENCODINGS_FILE, "rb") as f:
            data = pickle.load(f)
        known_encodings = list(data.get("encodings", []))
        known_names     = list(data.get("names", []))

        # Remove old entries for this student (in case of re-train)
        filtered = [(e, n) for e, n in zip(known_encodings, known_names)
                    if n != folder_name]
        known_encodings = [e for e, _ in filtered]
        known_names     = [n for _, n in filtered]
    else:
        known_encodings = []
        known_names     = []

    print(f"[Train] Incremental: adding {folder_name}")
    count = 0

    for sub in TRAIN_FOLDERS:
        sub_dir = os.path.join(student_dir, sub)
        if not os.path.exists(sub_dir):
            continue
        for img_name in sorted(os.listdir(sub_dir)):
            if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            enc = _encode_image(os.path.join(sub_dir, img_name))
            if enc is not None:
                known_encodings.append(enc)
                known_names.append(folder_name)
                count += 1

    if count == 0:
        return False, "No faces could be encoded for this student."

    with open(ENCODINGS_FILE, "wb") as f:
        pickle.dump({"encodings": known_encodings, "names": known_names}, f)

    msg = f"Added {count} encodings for {folder_name}. Total in model: {len(known_encodings)}."
    print(f"[Train] SUCCESS: {msg}")
    if ui_callback:
        ui_callback(100)
    return True, msg