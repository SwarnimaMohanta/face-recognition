import cv2
import numpy as np

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    _USE_NEW_API = True
except Exception:
    _USE_NEW_API = False

_landmarker = None
_landmarker_tried = False


def _get_face_mesh_new():
    import urllib.request, os, tempfile
    model_path = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
    if not os.path.exists(model_path):
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        try:
            urllib.request.urlretrieve(url, model_path)
        except Exception:
            return None
    try:
        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        return mp_vision.FaceLandmarker.create_from_options(options)
    except Exception:
        return None


def _get_landmarker():
    global _landmarker, _landmarker_tried
    if not _landmarker_tried:
        _landmarker_tried = True
        if _USE_NEW_API:
            _landmarker = _get_face_mesh_new()
    return _landmarker


def _landmarks_new_api(frame, landmarker):
    try:
        import mediapipe as mp
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        lm = result.face_landmarks[0]
        return [(p.x, p.y, p.z) for p in lm]
    except Exception:
        return None


def _landmarks_fallback(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
    if len(faces) == 0:
        return None

    h, w = frame.shape[:2]
    x, y, fw, fh = faces[0]
    fx  = x / w;  fy  = y / h
    fx2 = (x + fw) / w; fy2 = (y + fh) / h
    cx  = (fx + fx2) / 2; cy = (fy + fy2) / 2

    lm = [(cx, cy, 0.0)] * 468
    lm[1]   = (cx,        cy,        0.0)
    lm[10]  = (cx,        fy,        0.0)
    lm[33]  = (fx + 0.1,  cy - 0.05, 0.0)
    lm[263] = (fx2 - 0.1, cy - 0.05, 0.0)
    lm[234] = (fx,        cy,        0.0)
    lm[454] = (fx2,       cy,        0.0)
    return lm


def _get_landmarks(frame):
    landmarker = _get_landmarker()
    if landmarker is not None:
        return _landmarks_new_api(frame, landmarker)
    return _landmarks_fallback(frame)


def get_head_pose(frame):
    lm = _get_landmarks(frame)
    if lm is None:
        return "front"
    h, w = frame.shape[:2]
    nose_x  = lm[1][0] * w
    left_x  = lm[33][0] * w
    right_x = lm[263][0] * w
    offset  = nose_x - (left_x + right_x) / 2
    if offset < -15:
        return "right"
    elif offset > 15:
        return "left"
    return "front"


def has_glasses(frame):
    lm = _get_landmarks(frame)
    if lm is None:
        return False
    h, w = frame.shape[:2]
    left_x  = int(lm[33][0] * w);  left_y  = int(lm[33][1] * h)
    right_x = int(lm[263][0] * w); right_y = int(lm[263][1] * h)
    pad = 20
    y1 = max(0, min(left_y, right_y) - pad)
    y2 = min(h, max(left_y, right_y) + pad)
    x1 = max(0, left_x - pad)
    x2 = min(w, right_x + pad)
    if x2 <= x1 or y2 <= y1:
        return False
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    return np.sum(edges > 0) / (edges.size + 1e-5) > 0.08


def has_cap(frame):
    lm = _get_landmarks(frame)
    if lm is None:
        return False
    h, w = frame.shape[:2]
    fore_y  = int(lm[10][1] * h)
    nose_y  = int(lm[1][1] * h)
    face_x1 = int(lm[234][0] * w)
    face_x2 = int(lm[454][0] * w)
    pad = abs(face_x2 - face_x1) // 4
    x1 = max(0, min(face_x1, face_x2) - pad)
    x2 = min(w, max(face_x1, face_x2) + pad)
    y1 = max(0, fore_y - abs(nose_y - fore_y) // 2)
    y2 = fore_y
    if x2 <= x1 or y2 <= y1:
        return False
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    return hsv[:, :, 1].mean() < 40


def analyze_frame(frame):
    return {
        "pose":    get_head_pose(frame),
        "glasses": "glasses"    if has_glasses(frame) else "no_glasses",
        "cap":     "cap"        if has_cap(frame)     else "no_cap",
    }