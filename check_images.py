"""
Run this script to diagnose why training fails.
It will show you exactly what's in each image.
Run: py check_images.py
"""
import cv2
import os
import numpy as np
from PIL import Image as PILImage

DATASET_DIR = "dataset"

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

for student in os.listdir(DATASET_DIR):
    student_dir = os.path.join(DATASET_DIR, student)
    if not os.path.isdir(student_dir):
        continue
    for sub in os.listdir(student_dir):
        sub_dir = os.path.join(student_dir, sub)
        if not os.path.isdir(sub_dir):
            continue
        for img_name in os.listdir(sub_dir):
            if not img_name.lower().endswith((".jpg",".jpeg",".png")):
                continue
            path = os.path.join(sub_dir, img_name)
            
            # Check file size
            size = os.path.getsize(path)
            
            # Load with PIL
            pil = PILImage.open(path).convert("RGB")
            arr = np.array(pil, dtype=np.uint8)
            
            # Try OpenCV face detect
            gray  = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
            faces_strict = cascade.detectMultiScale(gray, 1.1, 5, minSize=(30,30))
            faces_loose  = cascade.detectMultiScale(gray, 1.05, 2, minSize=(20,20))
            
            print(f"{student}/{sub}/{img_name}")
            print(f"  size={size} bytes  shape={arr.shape}  dtype={arr.dtype}")
            print(f"  faces (strict)={len(faces_strict)}  faces (loose)={len(faces_loose)}")
            print()