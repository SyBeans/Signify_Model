"""
test_webcam_combined.py  (v5 sign + v12.4 emotion + ghost-hand filter)
Runs BOTH Sign and Emotion. Alternates MediaPipe (Hands on even frames, Face on odd).
Mirrors the Signify mobile app logic so what you see here = what the phone does:
  - Sign model v5 (BiLSTM, 106 classes = FSL-105 + REST at ID 105), input (30, 252)
  - REST: blocks only when it wins 6/6 votes; 4-5/6 is ignored; never added to the sentence
  - Confidence >= 45%, 6-vote window (4 needed), 1s cooldown, same word twice in a row blocked
  - Ghost-hand filter on the 2nd hand (distance, size, size-ratio, 3-frame confirm)
  - Emotion v12.4 (3 inputs: 48x48 image, 936 landmarks, 26 engineered; 4 outputs),
    aspect-ratio fix, raw softmax (no post-softmax re-weighting)

Usage:
  python test_webcam_combined.py
  python test_webcam_combined.py --sign-model models/hand_v5/sign_model_v5.h5 \
        --sign-labels models/hand_v5/labels_v5.json \
        --emotion-model models/face_fer2025_hybrid_v12_4b/best.weights.h5
  python test_webcam_combined.py --no-ghost-filter     # compare against the old behaviour
Keys: Q = quit, C = clear sentence
"""

import argparse
import json
import os
import time
from collections import Counter, deque

import cv2
import numpy as np
import mediapipe as mp
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, regularizers

keras.config.enable_unsafe_deserialization()

# ============================================
# ARGUMENTS
# ============================================
parser = argparse.ArgumentParser()
parser.add_argument("--sign-model", default="models/hand_v5/sign_model_v5.tflite",
                    help="sign_model_v5.tflite (fast, same as the phone) or sign_model_v5.h5 (Keras)")
parser.add_argument("--sign-threads", type=int, default=4,
                    help="CPU threads for the TFLite sign model (phone uses 4)")
parser.add_argument("--sign-labels", default="models/hand_v5/labels_v5.json",
                    help="labels_v5.json (106 names, REST last). Falls back to labels.csv + REST.")
parser.add_argument("--labels-csv", default="datasets/FSL/labels.csv")
parser.add_argument("--emotion-model",
                    default="models/face_fer2025_hybrid_v12_4b/best.weights.h5",
                    help="v12.4 best.weights.h5 or emotion_v12_4.keras")
parser.add_argument("--rest-votes", type=int, default=6,
                    help="Votes REST needs to block. 6 = app behaviour (default); 4 = old v5.2 test behaviour")
parser.add_argument("--no-ghost-filter", action="store_true",
                    help="Disable the ghost-hand filter (old behaviour, for comparison)")
parser.add_argument("--no-aspect-fix", action="store_true",
                    help="Disable the emotion aspect-ratio fix (old behaviour, for comparison)")
args = parser.parse_args()

# ============================================
# CONFIGURATION
# ============================================
# Sign config (matches the app)
NUM_FRAMES = 30
HAND_FEATURES = 63
MAX_HANDS = 2
SIGN_CONF_THRESHOLD = 45          # % (app: conf >= 0.45)
BUFFER_SECONDS = 4.0
MIN_FRAMES_TO_PREDICT = 8
MOTION_START_THRESHOLD = 0.015
MOTION_HISTORY_LEN = 10
PREDICT_EVERY_N_FRAMES = 2
VOTE_WINDOW = 6
STABLE_VOTE_COUNT = 4
REST_BLOCK_VOTES = args.rest_votes  # 6 = app (4-5/6 ignored); 4 = v5.2 test
COOLDOWN_SECONDS = 1.0
HAND_DROP_DELAY = 6
HAND_DETECTION_CONFIDENCE = 0.45  # app value (was 0.5 here)

# Ghost-hand filter (same values as the app's translate_screen.dart)
GHOST_MIN_DIST = 0.12
GHOST_MIN_SPAN = 0.03
GHOST_MIN_RATIO = 0.5
GHOST_MAX_RATIO = 2.0
GHOST_CONFIRM_FRAMES = 3

# Emotion config (v12.4)
IMG_SIZE = 48
NUM_LANDMARKS = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2
ENGINEERED_DIM = 26
EMOTION_SMOOTHING_LEN = 8
EMOTION_CONF_THRESHOLD = 0.40
EMOTION_CLASS_NAMES = ["Positive", "Negative", "Surprise", "Neutral"]
EMOTION_COLORS = {
    "Positive": (0, 255, 0), "Negative": (0, 0, 255),
    "Surprise": (255, 255, 0), "Neutral": (200, 200, 200),
}
# 7 emotions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) -> 4 groups
GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
G_NP = np.zeros((7, 4), dtype=np.float32)
G_NP[np.arange(7), GROUP_MAP] = 1.0

# FPS optimisation
EMOTION_EVERY_N_FRAMES = 10

# Window (same as test_webcam_signs_v5_2: large, resizable)
WINDOW_NAME = 'Signify v5 + v12.4 Combined'
WINDOW_W = 1280
WINDOW_H = 960

# ============================================
# REBUILD v12.4 ARCHITECTURE (v12.3 trunk + 7-class head merged to 4)
# ============================================
def se_block(x, ratio=8):
    ch = x.shape[-1]
    s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(ch // ratio, 4), activation='relu')(s)
    s = layers.Dense(ch, activation='sigmoid')(s)
    s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])

def residual_conv_block(x, filters, stride=1, drop=0.0):
    shortcut = x
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride,
                                 padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Conv2D(filters, 3, strides=stride, padding='same',
                      use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x); x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = se_block(x)
    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)
    if drop > 0:
        x = layers.Dropout(drop)(x)
    return x

def residual_mlp_block(x, units, drop=0.3):
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h); h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x); x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h])
    x = layers.Activation('relu')(x)
    return x

def build_v12_4():
    """Returns (train_model -> 7-class probs, deploy_model -> 4-class probs). Layers are shared."""
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    xi = layers.Conv2D(32, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 32,  drop=0.10)
    xi = residual_conv_block(xi, 64,  stride=2, drop=0.15)
    xi = residual_conv_block(xi, 128, stride=2, drop=0.20)
    xi = residual_conv_block(xi, 256, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(128, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.4)(xi)

    lm_input  = layers.Input(shape=(RAW_LANDMARK_DIM,), name='landmarks')
    eng_input = layers.Input(shape=(ENGINEERED_DIM,),   name='engineered')

    lm = layers.Reshape((NUM_LANDMARKS, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(
        lambda t: tf.reduce_mean(t, axis=1, keepdims=True),
        output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(
        lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6,
        output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(
        lambda i: i[0] / i[1],
        output_shape=(NUM_LANDMARKS, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((RAW_LANDMARK_DIM,), name='lm_flat')(normed)

    lm_combined = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])

    xl = residual_mlp_block(lm_combined, 512, drop=0.30)
    xl = residual_mlp_block(xl,           256, drop=0.30)
    xl = residual_mlp_block(xl,           128, drop=0.25)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(128, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    feat = layers.Dropout(0.4)(combined)

    inputs = [img_input, lm_input, eng_input]
    p7 = layers.Dense(7, activation='softmax', name='head7')(feat)
    group4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                          kernel_initializer=keras.initializers.Constant(G_NP))
    p4 = group4(p7)

    train_model = models.Model(inputs, p7, name='emotion_v12_4_train')
    deploy_model = models.Model(inputs, p4, name='emotion_v12_4')
    return train_model, deploy_model

# ============================================
# ENGINEERED FEATURES (identical to precompute_engineered_v13.py)
# ============================================
def engineered_features_numpy(L_936):
    """L_936: (1, 936) or (936,) raw landmarks → (1, 26) features.
    MUST match precompute_engineered_v13.py EXACTLY."""
    if L_936.ndim == 1:
        L_936 = L_936.reshape(1, -1)
    lm = L_936.reshape(-1, NUM_LANDMARKS, 2).astype(np.float32)

    center = lm.mean(axis=1, keepdims=True)
    c = lm - center
    max_d = np.linalg.norm(c, axis=-1).max(axis=1, keepdims=True)[..., None] + 1e-6
    n = c / max_d

    def dist(a, b):
        return np.linalg.norm(n[:, a] - n[:, b], axis=-1) + 1e-6
    def y(i):
        return n[:, i, 1]

    left_ear_num  = dist(159, 145);  left_ear_den = dist(33, 133)
    right_ear_num = dist(386, 374);  right_ear_den = dist(362, 263)
    left_ear  = left_ear_num  / left_ear_den
    right_ear = right_ear_num / right_ear_den
    mouth_h = dist(13, 14); mouth_w = dist(61, 291)
    mar = mouth_h / mouth_w

    mouth_center_y = (y(13) + y(14)) / 2.0
    corners_avg    = (y(61) + y(291)) / 2.0
    mouth_curve    = mouth_center_y - corners_avg

    lb_above = y(159) - y(105)
    rb_above = y(386) - y(334)
    face_aspect = dist(10, 152) / dist(234, 454)

    eye_avg_y    = (y(159) + y(386)) / 2.0
    nose_vs_eyes = y(1) - eye_avg_y

    feats = np.stack([
        left_ear, right_ear, mar, mouth_curve,
        dist(61, 133), dist(291, 362), dist(105, 159), dist(334, 386), dist(107, 336),
        lb_above, rb_above, face_aspect,
        dist(1, 13), dist(152, 14), dist(172, 397), dist(93, 323),
        nose_vs_eyes,
        np.abs(left_ear - right_ear),
        np.abs(y(61) - y(291)),
        np.abs(lb_above - rb_above),
        left_ear_den / right_ear_den,
        corners_avg - y(1),
        (dist(107, 1) + dist(336, 1)) / 2.0,
        mouth_w, mouth_h, left_ear_den,
    ], axis=-1).astype(np.float32)
    return feats   # (1, 26)

# ============================================
# LOAD MODELS
# ============================================
print("=" * 60)
print("Loading Sign Model (v5)...")
if not os.path.exists(args.sign_model):
    alt = args.sign_model.rsplit(".", 1)[0] + (".h5" if args.sign_model.endswith(".tflite") else ".tflite")
    if os.path.exists(alt):
        print(f"   {args.sign_model} not found, using {alt}")
        args.sign_model = alt
    else:
        raise FileNotFoundError(f"Sign model not found: {args.sign_model}")

if args.sign_model.endswith(".tflite"):
    _interp = tf.lite.Interpreter(model_path=args.sign_model, num_threads=args.sign_threads)
    _interp.allocate_tensors()
    _in = _interp.get_input_details()[0]
    _out = _interp.get_output_details()[0]
    n_out = int(_out['shape'][-1])

    def sign_predict(x):
        """x: (30, 252) float32 -> probabilities (n_classes,)"""
        _interp.set_tensor(_in['index'], x.reshape(1, NUM_FRAMES, -1).astype(np.float32))
        _interp.invoke()
        return _interp.get_tensor(_out['index'])[0]
    sign_backend = f"TFLite ({args.sign_threads} threads)"
else:
    _keras_sign = keras.models.load_model(args.sign_model, compile=False)
    n_out = int(_keras_sign.output_shape[-1])

    def sign_predict(x):
        return _keras_sign(x.reshape(1, NUM_FRAMES, -1).astype(np.float32), training=False).numpy()[0]
    sign_backend = "Keras"
print(f"   Sign backend: {sign_backend}")

if os.path.exists(args.sign_labels):
    with open(args.sign_labels, encoding="utf-8") as f:
        label_names = json.load(f)
else:
    print(f"   {args.sign_labels} not found, using {args.labels_csv} + REST")
    label_names = pd.read_csv(args.labels_csv)['label'].tolist()
    if "REST" not in label_names:
        label_names.append("REST")
assert len(label_names) == n_out, (
    f"Label count ({len(label_names)}) != model outputs ({n_out}). "
    f"Use labels_v5.json from the same training run.")
assert label_names[-1] == "REST", "REST must be the last label (ID 105)"
print(f"Sign Model Loaded! Signs: {len(label_names)} (REST at ID {label_names.index('REST')})")

print("Loading Emotion Model (v12.4)...")
if not os.path.exists(args.emotion_model):
    raise FileNotFoundError(
        f"Emotion model not found: {args.emotion_model}\n"
        f"Use --emotion-model to point at best.weights.h5 or emotion_v12_4.keras")
train_model, emotion_model = build_v12_4()
if args.emotion_model.endswith(".weights.h5"):
    train_model.load_weights(args.emotion_model)     # training checkpoint (7-class model)
else:
    emotion_model.load_weights(args.emotion_model)   # emotion_v12_4.keras (4-output deploy)
print(f"Emotion Model Loaded! Classes: {EMOTION_CLASS_NAMES}")
print(f"Ghost filter: {'OFF' if args.no_ghost_filter else 'ON'}   "
      f"Emotion aspect fix: {'OFF' if args.no_aspect_fix else 'ON'}")
print("=" * 60)

# ============================================
# MEDIAPIPE SETUP
# ============================================
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False, max_num_hands=MAX_HANDS,
    min_detection_confidence=HAND_DETECTION_CONFIDENCE, min_tracking_confidence=0.5
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, max_num_faces=1,
    refine_landmarks=False, min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# ============================================
# GHOST-HAND FILTER (same logic as the mobile app)
# ============================================
def hand_span(hl):
    a, b = hl.landmark[0], hl.landmark[9]
    return float(np.hypot(a.x - b.x, a.y - b.y))


class GhostFilter:
    """1st hand is always trusted. A 2nd hand must be far enough, big enough,
    similar in size, and seen GHOST_CONFIRM_FRAMES frames in a row."""

    def __init__(self):
        self.rejected = 0
        self.reset()

    def reset(self):
        self.ok_streak = 0
        self.miss_streak = 0
        self.active = False

    def apply(self, multi):
        if not multi:
            self.reset()
            return []
        valid = [multi[0]]
        if len(multi) >= 2:
            h0, h1 = multi[0], multi[1]
            w0, w1 = h0.landmark[0], h1.landmark[0]
            dist = float(np.hypot(w0.x - w1.x, w0.y - w1.y))
            s0, s1 = hand_span(h0), hand_span(h1)
            ratio = (s1 / s0) if (s0 > 0 and s1 > 0) else 0.0
            ok = (dist > GHOST_MIN_DIST and s1 > GHOST_MIN_SPAN
                  and GHOST_MIN_RATIO < ratio < GHOST_MAX_RATIO)
            if ok:
                self.ok_streak += 1
                self.miss_streak = 0
            else:
                self.miss_streak += 1
                self.ok_streak = 0
            if not self.active and self.ok_streak >= GHOST_CONFIRM_FRAMES:
                self.active = True
            if self.active and self.miss_streak >= GHOST_CONFIRM_FRAMES:
                self.active = False
            if self.active and dist > GHOST_MIN_DIST:
                valid.append(h1)
            else:
                self.rejected += 1
        else:
            self.miss_streak += 1
            self.ok_streak = 0
            if self.miss_streak >= GHOST_CONFIRM_FRAMES:
                self.active = False
        return valid


def old_filter(multi):
    """Previous behaviour: 2nd hand kept if wrist distance > 0.12."""
    if not multi:
        return []
    valid = [multi[0]]
    if len(multi) >= 2:
        w0, w1 = multi[0].landmark[0], multi[1].landmark[0]
        if np.hypot(w0.x - w1.x, w0.y - w1.y) > GHOST_MIN_DIST:
            valid.append(multi[1])
    return valid


ghost_filter = GhostFilter()

# ============================================
# TIME-BASED SIGN STREAMER
# ============================================
class SignStreamer:
    def __init__(self):
        self.frames_buffer = deque()
        self.last_positions = None
        self.motion_history = deque(maxlen=MOTION_HISTORY_LEN)
        self.no_hand_frames = 0
        self.predict_counter = 0
        self.active = False
        self.last_motion = 0.0
        self.cooldown_until = 0.0

    def reset(self):
        self.frames_buffer.clear()
        self.last_positions = None
        self.motion_history.clear()
        self.no_hand_frames = 0
        self.predict_counter = 0
        self.active = False
        self.cooldown_until = 0.0

    def _trim_old(self):
        now = time.time()
        while self.frames_buffer and (now - self.frames_buffer[0][0]) > BUFFER_SECONDS:
            self.frames_buffer.popleft()

    def _resample_to_model(self):
        if len(self.frames_buffer) < MIN_FRAMES_TO_PREDICT:
            return None
        ts_arr = np.array([ts for ts, _ in self.frames_buffer], dtype=np.float64)
        pos_arr = np.array([pos for _, pos in self.frames_buffer], dtype=np.float32)
        t_min, t_max = ts_arr[0], ts_arr[-1]
        if t_max <= t_min:
            return None
        target_ts = np.linspace(t_min, t_max, NUM_FRAMES)
        indices = np.searchsorted(ts_arr, target_ts)
        indices = np.clip(indices, 0, len(ts_arr) - 1)
        sampled = pos_arr[indices]
        velocities = np.zeros_like(sampled)
        velocities[1:] = sampled[1:] - sampled[:-1]
        return np.concatenate([sampled, velocities], axis=1)

    def update(self, valid_hand_landmarks):
        self._trim_old()
        if not valid_hand_landmarks:
            self.no_hand_frames += 1
            if self.no_hand_frames >= HAND_DROP_DELAY:
                self.active = False
                self.frames_buffer.clear()
                self.motion_history.clear()
                self.last_positions = None
                self.predict_counter = 0
            return None

        self.no_hand_frames = 0
        hand1 = [c for lm in valid_hand_landmarks[0].landmark for c in (lm.x, lm.y, lm.z)]
        hand2 = ([c for lm in valid_hand_landmarks[1].landmark for c in (lm.x, lm.y, lm.z)]
                 if len(valid_hand_landmarks) >= 2 else [0.0] * HAND_FEATURES)
        positions = hand1 + hand2

        motion = 0.0
        if self.last_positions is not None:
            motion = float(np.linalg.norm(np.array(positions) - np.array(self.last_positions)))
        self.last_positions = positions
        self.last_motion = motion
        self.motion_history.append(motion)

        if not any(m > MOTION_START_THRESHOLD for m in self.motion_history):
            self.active = False
            self.frames_buffer.clear()
            return None

        self.active = True
        self.frames_buffer.append((time.time(), positions))

        if time.time() < self.cooldown_until:
            return None

        self.predict_counter += 1
        if self.predict_counter % PREDICT_EVERY_N_FRAMES != 0:
            return None

        return self._resample_to_model()

# ============================================
# EMOTION EXTRACTION (v12.4, aspect-ratio fix)
# ============================================
def extract_all(image_bgr, face_landmarks):
    """Return (img_in, lm_in, eng_in) or (None, None, None).
    Landmarks and crop box are built in an isotropic space (y scaled by h/w),
    matching the square training images and the app."""
    h, w = image_bgr.shape[:2]
    if args.no_aspect_fix:
        aspect, y_px = 1.0, float(h)
    else:
        aspect, y_px = h / float(w), float(w)

    xs = np.array([p.x for p in face_landmarks.landmark], dtype=np.float32)
    ys = np.array([p.y for p in face_landmarks.landmark], dtype=np.float32) * aspect
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    cx, cy = (x_min + x_max) / 2, (y_min + y_max) / 2
    size = max(x_max - x_min, y_max - y_min) * 1.55

    y0 = max(0.0, cy - size * 0.65); y1 = min(aspect, cy + size * 0.35)
    x0 = max(0.0, cx - size * 0.50); x1 = min(1.0, cx + size * 0.50)
    px1, px2 = int(x0 * w), int(x1 * w)
    py1, py2 = int(y0 * y_px), int(y1 * y_px)
    if px2 <= px1 or py2 <= py1:
        return None, None, None
    crop = image_bgr[py1:py2, px1:px2]
    if crop.size == 0:
        return None, None, None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    img_in = (gray.astype(np.float32) / 255.0).reshape(1, IMG_SIZE, IMG_SIZE, 1)

    lm_vec = np.stack([xs, ys], axis=1).astype(np.float32).flatten()
    lm_in = lm_vec.reshape(1, RAW_LANDMARK_DIM)
    eng_in = engineered_features_numpy(lm_vec)
    return img_in, lm_in, eng_in

# ============================================
# STATE VARIABLES
# ============================================
streamer = SignStreamer()
vote_buffer = []
sentence_words = []
current_display = "Ready..."
sign_conf = 0.0
last_commit_info = ""
rest_blocked_count = 0
rest_status = ""
rest_confidence = 0.0
sign_ms = 0.0
REST_ID = label_names.index("REST")

emotion_buffer = deque(maxlen=EMOTION_SMOOTHING_LEN)
current_emotion = "Waiting..."
emotion_conf = 0.0
emotion_probs = np.zeros(4)

fps = 0.0
fps_frames = 0
fps_last_time = time.time()

frame_count = 0
cached_valid_hands = []
cached_first_face = None
emotion_frame_counter = 0

# ============================================
# WEBCAM & MAIN LOOP
# ============================================
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Camera resolution: {actual_w} x {actual_h}")

if actual_w < 640 or actual_h < 480:
    print("Trying 1280x720 fallback...")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"   Now: {actual_w} x {actual_h}")

# Large resizable window
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_NAME, WINDOW_W, WINDOW_H)

print("\nWebcam ready! Press 'Q' to quit, 'C' to clear.")
print(f"   Sign: {len(label_names)} classes, conf >= {SIGN_CONF_THRESHOLD}%, REST blocks at {REST_BLOCK_VOTES}/{VOTE_WINDOW}")
print(f"   Window: {WINDOW_W}x{WINDOW_H} (resizable)")
print("=" * 60)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    frame_count += 1

    # ── ALTERNATING MEDIAPIPE INFERENCE ──
    # Even frames: Process Hands. Odd frames: Process Face.
    if frame_count % 2 == 0:
        results_hands = hands.process(rgb)
        if args.no_ghost_filter:
            cached_valid_hands = old_filter(results_hands.multi_hand_landmarks)
        else:
            cached_valid_hands = ghost_filter.apply(results_hands.multi_hand_landmarks)
    else:
        results_face = face_mesh.process(rgb)
        if results_face.multi_face_landmarks:
            cached_first_face = results_face.multi_face_landmarks[0]
        else:
            cached_first_face = None

    # ── SIGN INFERENCE ──
    sign_data = streamer.update(cached_valid_hands)
    if sign_data is not None:
        t_sign = time.time()
        prediction = sign_predict(np.asarray(sign_data, dtype=np.float32))
        sign_ms = (time.time() - t_sign) * 1000.0
        predicted_class = int(np.argmax(prediction))
        conf = float(prediction[predicted_class] * 100)

        rest_confidence = float(prediction[REST_ID] * 100)
        current_display = label_names[predicted_class]
        sign_conf = conf

        if conf >= SIGN_CONF_THRESHOLD:
            vote_buffer.append(predicted_class)
            if len(vote_buffer) > VOTE_WINDOW:
                vote_buffer.pop(0)
            if len(vote_buffer) >= VOTE_WINDOW:
                counts = Counter(vote_buffer)
                winner, votes = counts.most_common(1)[0]
                if votes >= STABLE_VOTE_COUNT:
                    word = label_names[winner]
                    if word == "REST":
                        if votes >= REST_BLOCK_VOTES:
                            rest_blocked_count += 1
                            rest_status = f"REST BLOCKED ({votes}/{VOTE_WINDOW})"
                            vote_buffer.clear()
                            streamer.cooldown_until = time.time() + COOLDOWN_SECONDS
                            print(f"REST blocked ({votes}/{VOTE_WINDOW})")
                        else:
                            rest_status = f"REST weak ({votes}/{VOTE_WINDOW}) ignored"
                    elif not sentence_words or sentence_words[-1] != word:
                        sentence_words.append(word)
                        current_display = word
                        streamer.cooldown_until = time.time() + COOLDOWN_SECONDS
                        vote_buffer.clear()
                        rest_status = ""
                        last_commit_info = f"{word} ({conf:.0f}%) [{votes}/{VOTE_WINDOW}]"
                        print(f"Committed: {word}")

    # ── EMOTION INFERENCE (before drawing, so the crop has no overlay dots) ──
    emotion_frame_counter += 1
    if cached_first_face and emotion_frame_counter % EMOTION_EVERY_N_FRAMES == 0:
        img_in, lm_in, eng_in = extract_all(frame, cached_first_face)
        if img_in is not None:
            probs = emotion_model([img_in, lm_in, eng_in], training=False).numpy()[0]
            emotion_probs = probs
            top_prob = float(probs.max())
            if top_prob >= EMOTION_CONF_THRESHOLD:
                pred_idx = int(np.argmax(probs))
                emotion_conf = top_prob * 100
                emotion_buffer.append(EMOTION_CLASS_NAMES[pred_idx])
                current_emotion = Counter(emotion_buffer).most_common(1)[0][0]
    elif not cached_first_face:
        emotion_buffer.clear()

    # ── DRAWING MINIMALIST HANDS (Fingertips + Wrist Only) ──
    if cached_valid_hands:
        for hand_landmarks in cached_valid_hands:
            for idx, lm in enumerate(hand_landmarks.landmark):
                if idx in [0, 4, 8, 12, 16, 20]:  # Wrist + 5 fingertips
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
                    cv2.circle(frame, (cx, cy), 3, (255, 255, 255), -1)

    # ── DRAWING 5-POINT FACE HUD (DOTS ONLY) ──
    if cached_first_face:
        color = EMOTION_COLORS.get(current_emotion, (255, 255, 255))
        landmarks = cached_first_face.landmark
        # 10 = Forehead, 234 = Left Cheek, 152 = Chin, 454 = Right Cheek, 1 = Nose
        for pt_idx in [10, 234, 152, 454, 1]:
            pt = landmarks[pt_idx]
            cx, cy = int(pt.x * w), int(pt.y * h)
            cv2.circle(frame, (cx, cy), 5, color, -1)
            cv2.circle(frame, (cx, cy), 2, (255, 255, 255), -1)

    # ── FPS ──
    fps_frames += 1
    now = time.time()
    if now - fps_last_time >= 0.5:
        fps = fps_frames / (now - fps_last_time)
        fps_frames = 0
        fps_last_time = now

    # ============================================
    # UI OVERLAY
    # ============================================
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.45, frame, 0.55, 0)

    # LEFT: SIGN
    status_text = "SIGNING" if streamer.active else "READY"
    status_color = (0, 255, 0) if streamer.active else (0, 200, 255)
    if not cached_valid_hands:
        status_text, status_color = "NO HAND", (0, 0, 255)

    display_color = (0, 0, 255) if current_display == "REST" else (0, 255, 255)

    cv2.putText(frame, f"SIGN: {current_display}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, display_color, 2)
    cv2.putText(frame, f"Conf: {sign_conf:.0f}%  {status_text}", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)
    cv2.putText(frame, f"Buf: {len(streamer.frames_buffer)}  Votes: {len(vote_buffer)}/{VOTE_WINDOW}  REST: {rest_confidence:.0f}%  Sign: {sign_ms:.0f}ms  Hands: {len(cached_valid_hands)}", (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    if rest_status:
        cv2.putText(frame, rest_status, (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 165, 255), 1)
    elif last_commit_info:
        cv2.putText(frame, last_commit_info, (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100, 255, 100), 1)

    # RIGHT: EMOTION
    if current_emotion in EMOTION_CLASS_NAMES:
        emo_color = EMOTION_COLORS[current_emotion]
        cv2.putText(frame, f"EMO: {current_emotion.upper()}", (w - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, emo_color, 2)
        cv2.putText(frame, f"{emotion_conf:.0f}%", (w - 200, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        for i, cname in enumerate(EMOTION_CLASS_NAMES):
            bar_len = int(emotion_probs[i] * 50)
            cv2.rectangle(frame, (w - 200, 68 + i * 10), (w - 200 + bar_len, 75 + i * 10), EMOTION_COLORS[cname], -1)
            cv2.putText(frame, f"{cname[:3]} {emotion_probs[i]*100:.0f}", (w - 145, 76 + i * 10), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
    else:
        cv2.putText(frame, "EMO: WAIT", (w - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    # FPS (+ ghost counter)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w // 2 - 30, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    if not args.no_ghost_filter:
        cv2.putText(frame, f"ghost rejected: {ghost_filter.rejected}", (w // 2 - 60, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 255), 1)

    # SENTENCE
    if sentence_words:
        sentence_str = " ".join(sentence_words[-8:])
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (0, h - 35), (w, h), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay2, 0.5, frame, 0.5, 0)
        cv2.putText(frame, f"Sent: {sentence_str}", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    if key == ord('c'):
        sentence_words = []
        vote_buffer = []
        current_display = "Cleared"
        last_commit_info = ""
        rest_status = ""
        rest_blocked_count = 0

cap.release()
cv2.destroyAllWindows()
hands.close()
face_mesh.close()
print("\nTest complete!")
print(f"   Total REST blocks: {rest_blocked_count}")
print(f"   Ghost 2nd hands rejected: {ghost_filter.rejected}")
print(f"   Final sentence: {' '.join(sentence_words)}")