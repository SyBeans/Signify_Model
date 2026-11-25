"""
extract_rafdb.py — v2 (RAF-DB tuned filter)
Extracts RAF-DB (Basic Emotion) using the same pipeline as FER2025,
but with thresholds loosened for RAF-DB's pre-cropped/pre-aligned format.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '8'

import numpy as np
import cv2
import mediapipe as mp
from tqdm import tqdm
import random
import glob

# ============================================
# CONFIG
# ============================================
RAFDB_PATH = os.path.expanduser("~/Signify/Signify_Model/datasets/RAF-DB/datasets")
OUTPUT_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/rafdb_extracted")

IMG_SIZE = 48
NUM_LANDMARKS = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2

RAF_TO_FER = {
    "6": 0, # Angry
    "3": 1, # Disgust
    "2": 2, # Fear
    "4": 3, # Happy
    "7": 4, # Neutral
    "5": 5, # Sad
    "1": 6, # Surprise
}

TRAIN_CAPS = {
    0: 1000, # Angry
    1: 800,  # Disgust
    2: 500,  # Fear
    3: 2000, # Happy
    4: 2500, # Neutral
    5: 2500, # Sad
    6: 1500, # Surprise
}

os.makedirs(OUTPUT_PATH, exist_ok=True)
SEED = 42
random.seed(SEED)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1,
    refine_landmarks=False, min_detection_confidence=0.3
)

# ============================================
# QUALITY FILTER — LOOSENED FOR RAF-DB
# ============================================
MIN_LANDMARKS = 400       # was 450
MIN_FACE_SIZE = 0.05      # was 0.15 — RAF face might be pre-cropped small
MAX_FACE_SIZE = 1.10      # was 0.90 — RAF face FILLS frame (allow >0.9)
MIN_ASPECT    = 0.5       # was 0.6
MAX_ASPECT    = 2.0       # was 1.6
MIN_BLUR_VAR  = 5         # was 30 — RAF compressed JPEGs have low Laplacian
MIN_BRIGHT    = 0.05      # was 0.15
MAX_BRIGHT    = 0.95      # was 0.85

def passes_quality(gray_full, face_w, face_h, num_landmarks):
    if num_landmarks < MIN_LANDMARKS: return False
    if face_w < MIN_FACE_SIZE or face_h < MIN_FACE_SIZE: return False
    if face_w > MAX_FACE_SIZE or face_h > MAX_FACE_SIZE: return False
    aspect = face_w / max(face_h, 1e-6)
    if aspect < MIN_ASPECT or aspect > MAX_ASPECT: return False
    if gray_full.size > 0:
        if cv2.Laplacian(gray_full, cv2.CV_64F).var() < MIN_BLUR_VAR: return False
    mb = gray_full.mean() / 255.0
    if mb < MIN_BRIGHT or mb > MAX_BRIGHT: return False
    return True

def extract_both(image_bgr):
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)
    if not results.multi_face_landmarks:
        return None, None

    lm = results.multi_face_landmarks[0]
    xs = [p.x for p in lm.landmark]
    ys = [p.y for p in lm.landmark]
    face_w = max(xs) - min(xs)
    face_h = max(ys) - min(ys)
    gray_full = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    if not passes_quality(gray_full, face_w, face_h, len(lm.landmark)):
        return None, None

    coords = np.array([[p.x, p.y] for p in lm.landmark], dtype=np.float32)
    lm_vec = coords.flatten()

    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2
    size = max(face_w, face_h) * 1.55

    y0 = max(0.0, cy - size * 0.65); y1 = min(1.0, cy + size * 0.35)
    x0 = max(0.0, cx - size * 0.50); x1 = min(1.0, cx + size * 0.50)

    px1, py1 = int(x0 * w), int(y0 * h)
    px2, py2 = int(x1 * w), int(y1 * h)
    if px2 <= px1 or py2 <= py1: return None, None

    crop = image_bgr[py1:py2, px1:px2]
    if crop.size == 0: return None, None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return gray, lm_vec

def process_split(split_name):
    print(f"\n📦 Processing RAF-DB {split_name.upper()}")
    split_path = os.path.join(RAFDB_PATH, split_name)

    X_list, L_list, y_list = [], [], []

    for raf_id, fer_id in RAF_TO_FER.items():
        folder = os.path.join(split_path, raf_id)
        if not os.path.isdir(folder):
            print(f"⚠️ Missing folder: {folder}")
            continue

        images = glob.glob(os.path.join(folder, "*.jpg")) + glob.glob(os.path.join(folder, "*.png"))
        random.shuffle(images)

        cap = TRAIN_CAPS.get(fer_id, 99999) if split_name == "train" else 99999

        count = 0
        skipped = 0
        pbar = tqdm(total=min(len(images), cap), desc=f"Class {fer_id}")

        for img_path in images:
            if count >= cap: break

            img = cv2.imread(img_path)
            if img is None: continue

            crop, lm_vec = extract_both(img)
            if crop is None:
                skipped += 1
                continue

            X_list.append(crop)
            L_list.append(lm_vec)
            y_list.append(fer_id)
            count += 1
            pbar.update(1)
        pbar.close()
        pass_pct = count / max(count + skipped, 1) * 100
        print(f"  ✅ FER ID {fer_id}: {count} saved, {skipped} rejected  ({pass_pct:.1f}% pass)")

    return np.array(X_list, dtype=np.uint8), np.array(L_list, dtype=np.float32), np.array(y_list, dtype=np.int32)

X_train, L_train, y_train = process_split("train")
X_test, L_test, y_test = process_split("test")
face_mesh.close()

X_train = X_train.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32) / 255.0
X_test = X_test.reshape(-1, IMG_SIZE, IMG_SIZE, 1).astype(np.float32) / 255.0

from sklearn.model_selection import train_test_split
X_tr, X_val, L_tr, L_val, y_tr, y_val = train_test_split(
    X_train, L_train, y_train, test_size=0.1, random_state=SEED, stratify=y_train
)

print(f"\n✅ Final RAF-DB Splits:")
print(f"  Train: X={X_tr.shape}, L={L_tr.shape}")
print(f"  Val:   X={X_val.shape}, L={L_val.shape}")
print(f"  Test:  X={X_test.shape}, L={L_test.shape}")
print(f"\n  7-class train distribution:")
names = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']
for i, n in enumerate(names):
    cnt = int((y_tr == i).sum())
    print(f"    {n:<10}: {cnt:>5}")

np.save(f"{OUTPUT_PATH}/X_train.npy", X_tr)
np.save(f"{OUTPUT_PATH}/L_train.npy", L_tr)
np.save(f"{OUTPUT_PATH}/y_train.npy", y_tr)
np.save(f"{OUTPUT_PATH}/X_val.npy", X_val)
np.save(f"{OUTPUT_PATH}/L_val.npy", L_val)
np.save(f"{OUTPUT_PATH}/y_val.npy", y_val)
np.save(f"{OUTPUT_PATH}/X_test.npy", X_test)
np.save(f"{OUTPUT_PATH}/L_test.npy", L_test)
np.save(f"{OUTPUT_PATH}/y_test.npy", y_test)

print(f"\n✅ Saved to {OUTPUT_PATH}")