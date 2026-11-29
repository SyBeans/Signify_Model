"""
fine_tune_v12_4.py
v12.4 = v12.3 warm start, with three fixes aimed at Negative on the phone:

  1. Engineered features (E) are RECOMPUTED from the augmented landmarks.
     (v12.2 jittered L but fed the clean precomputed E, so the model learned to
      trust E. On the phone E comes from noisy 240p landmarks -> out of distribution.)
  2. Degradation augmentation: low-res down/up-scale, noise, contrast, brightness,
     landmark jitter (random strength) + small rotation.
  3. 7-class head merged into 4 classes INSIDE the model:
         p7 = softmax(head7)      p4 = p7 @ G   (G = fixed 7x4 group matrix)
     Negative = Angry + Disgust + Fear + Sad, so it is no longer one blurry logit.
     Deployed model still has 4 outputs -> Flutter app unchanged.
     head7 is initialised from the v12.3 head, so epoch 0 reproduces v12.3.

Optional: real phone data (Signify_Team_Capture) in PHONE_PATH:
     X.npy (N,48,48,1) float 0-1 | L.npy (N,936) | y.npy (N,) 7-class ids
     (0 Angry, 1 Disgust, 2 Fear, 3 Happy, 4 Neutral, 5 Sad, 6 Surprise)
   15% is held out and reported separately. The rest is oversampled PHONE_REPEAT x.

Saves to models/face_fer2025_hybrid_v12_4b/  (v12.2, v12.3 and the first v12.4 run untouched)

Safe to interrupt: best.weights.h5 is rewritten whenever val improves.
Check epoch 1: val_acc4 should stay near 0.85-0.86. If it drops below ~0.84, the augmentation
is still too strong - stop and lower the AUG_* / JITTER_* constants.

Usage:  python fine_tune_v12_4.py
        python fine_tune_v12_4.py --resume   # continue from best.weights.h5 after an interruption
                                              # (lower LR, fewer epochs; old best is kept as best_prev.weights.h5)
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '8'
os.environ['TF_NUM_INTRAOP_THREADS'] = '8'
os.environ['TF_NUM_INTEROP_THREADS'] = '8'

import sys
import shutil
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks, regularizers

keras.config.enable_unsafe_deserialization()

# ============================================
# CONFIG
# ============================================
DATA_PATH   = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer2025_v13_balanced")
PHONE_PATH  = os.path.expanduser("~/Signify/Signify_Model/landmarks/phone_capture")   # optional
BASE_MODEL  = "models/face_fer2025_hybrid_v12_3/emotion_v12_3_best.keras"             # read-only
MODELS_PATH = "models/face_fer2025_hybrid_v12_4b"                                     # NEW folder (v12_4 epoch-3 run kept)

IMG_SIZE = 48
NUM_LANDMARKS = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2
ENGINEERED_DIM = 26

BATCH_SIZE = 256
EPOCHS     = 15
BASE_LR    = 5e-5          # same as v12.3 (first v12.4 run used 1e-4 and epoch 1 fell from 86.5% to 81.9%)
MIN_LR_FRAC = 0.1
PATIENCE   = 5
SEED       = 42

LABEL_SMOOTH = 0.05
AUX7_WEIGHT  = 0.5                       # weight of the 7-class loss next to the 4-class loss
CLASS_W4     = np.array([1.0, 1.45, 1.05, 1.0], dtype=np.float32)  # Positive, Negative, Surprise, Neutral (1.45 = v12.3's known-good value)
RESUME_LR     = 2.5e-5                    # used with --resume
RESUME_EPOCHS = 8                        # used with --resume
PHONE_REPEAT = 5
PHONE_HOLDOUT = 0.15

# --- augmentation strength (MILD: first v12.4 run used 0.5 / 24 / 0.5 / 0.03 / 0.001-0.008
#     and cost ~8 points of Negative on clean FER) ---
AUG_DEG_PROB  = 0.25                     # chance of low-res down/up-scale
AUG_DEG_MIN   = 32                       # smallest intermediate size (48 = no degradation)
AUG_NOISE_PROB = 0.25                    # chance of pixel noise
AUG_NOISE_MAX = 0.02                     # max pixel-noise std
AUG_BRIGHT    = 0.10
AUG_CONTRAST  = (0.9, 1.1)
JITTER_MIN, JITTER_MAX = 0.0003, 0.003   # landmark noise std (image-normalised units)
MAX_ROT = 0.08                           # radians

CLASSES7    = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CLASS_NAMES = ["Positive", "Negative", "Surprise", "Neutral"]
NUM_CLASSES = 4
GROUP_MAP   = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
G_NP = np.zeros((7, 4), dtype=np.float32)
G_NP[np.arange(7), GROUP_MAP] = 1.0
G_TF = tf.constant(G_NP)
NEG_SUBS = {0: "Angry", 1: "Disgust", 2: "Fear", 5: "Sad"}


# ============================================
# ENGINEERED FEATURES — numpy (identical to precompute_engineered_v13.py)
# ============================================
def engineered_features_numpy(L_936):
    lm = L_936.reshape(-1, NUM_LANDMARKS, 2).astype(np.float32)
    center = lm.mean(axis=1, keepdims=True)
    c = lm - center
    max_d = np.linalg.norm(c, axis=-1).max(axis=1, keepdims=True)[..., None] + 1e-6
    n = c / max_d

    def dist(a, b):
        return np.linalg.norm(n[:, a] - n[:, b], axis=-1) + 1e-6
    def y(i):
        return n[:, i, 1]

    left_ear_num = dist(159, 145);  left_ear_den = dist(33, 133)
    right_ear_num = dist(386, 374); right_ear_den = dist(362, 263)
    left_ear = left_ear_num / left_ear_den
    right_ear = right_ear_num / right_ear_den
    mouth_h = dist(13, 14); mouth_w = dist(61, 291)
    mar = mouth_h / mouth_w
    mouth_center_y = (y(13) + y(14)) / 2.0
    corners_avg = (y(61) + y(291)) / 2.0
    mouth_curve = mouth_center_y - corners_avg
    lb_above = y(159) - y(105)
    rb_above = y(386) - y(334)
    face_aspect = dist(10, 152) / dist(234, 454)
    eye_avg_y = (y(159) + y(386)) / 2.0
    nose_vs_eyes = y(1) - eye_avg_y

    return np.stack([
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


# ============================================
# ENGINEERED FEATURES — TensorFlow, one sample (468,2) -> (26,)
# Same op order as the numpy version (checked at startup).
# ============================================
def engineered_tf(coords):
    center = tf.reduce_mean(coords, axis=0, keepdims=True)
    c = coords - center
    max_d = tf.reduce_max(tf.norm(c, axis=-1)) + 1e-6
    n = c / max_d

    def dist(a, b):
        return tf.norm(n[a] - n[b]) + 1e-6
    def y(i):
        return n[i, 1]

    left_ear_num = dist(159, 145);  left_ear_den = dist(33, 133)
    right_ear_num = dist(386, 374); right_ear_den = dist(362, 263)
    left_ear = left_ear_num / left_ear_den
    right_ear = right_ear_num / right_ear_den
    mouth_h = dist(13, 14); mouth_w = dist(61, 291)
    mar = mouth_h / mouth_w
    mouth_center_y = (y(13) + y(14)) / 2.0
    corners_avg = (y(61) + y(291)) / 2.0
    mouth_curve = mouth_center_y - corners_avg
    lb_above = y(159) - y(105)
    rb_above = y(386) - y(334)
    face_aspect = dist(10, 152) / dist(234, 454)
    eye_avg_y = (y(159) + y(386)) / 2.0
    nose_vs_eyes = y(1) - eye_avg_y

    return tf.stack([
        left_ear, right_ear, mar, mouth_curve,
        dist(61, 133), dist(291, 362), dist(105, 159), dist(334, 386), dist(107, 336),
        lb_above, rb_above, face_aspect,
        dist(1, 13), dist(152, 14), dist(172, 397), dist(93, 323),
        nose_vs_eyes,
        tf.abs(left_ear - right_ear),
        tf.abs(y(61) - y(291)),
        tf.abs(lb_above - rb_above),
        left_ear_den / right_ear_den,
        corners_avg - y(1),
        (dist(107, 1) + dist(336, 1)) / 2.0,
        mouth_w, mouth_h, left_ear_den,
    ], axis=0)


# ============================================
# MODEL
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


def build_all(load_base=True):
    """Returns (train_model, deploy_model).
       train_model : inputs -> p7 (7-class softmax)
       deploy_model: inputs -> p4 (4-class, = p7 @ G)   <- export this one
    Layers are shared, so training train_model trains deploy_model.
    Build order of the shared trunk is identical to v12.2/v12.3 so the v12.3
    weights load cleanly."""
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

    lm_input = layers.Input(shape=(RAW_LANDMARK_DIM,), name='landmarks')
    eng_input = layers.Input(shape=(ENGINEERED_DIM,), name='engineered')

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

    # legacy 4-class head (only used to load v12.3 weights)
    legacy_dense = layers.Dense(NUM_CLASSES, activation='softmax')
    legacy = models.Model(inputs, legacy_dense(feat), name='legacy_v12_3')
    if load_base:
        if not os.path.exists(BASE_MODEL):
            raise FileNotFoundError(f"v12.3 base not found: {BASE_MODEL}")
        legacy.load_weights(BASE_MODEL)

    # new 7-class head, initialised so that grouped output == legacy output
    head7 = layers.Dense(7, activation='softmax', name='head7')
    p7 = head7(feat)
    K4, b4 = legacy_dense.get_weights()
    K7 = K4[:, GROUP_MAP]
    b7 = b4[GROUP_MAP].copy()
    b7[GROUP_MAP == 1] -= np.log(4.0)          # 4 Negative sub-classes share Negative's mass
    head7.set_weights([K7, b7])

    group4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                          kernel_initializer=keras.initializers.Constant(G_NP))
    p4 = group4(p7)

    train_model = models.Model(inputs, p7, name='emotion_v12_4_train')
    deploy_model = models.Model(inputs, p4, name='emotion_v12_4')
    return train_model, deploy_model


# ============================================
# LOSS / METRIC
# ============================================
def grouped_loss(y_true, y_pred):
    """y_true: 7-class one-hot. 4-class CE on grouped probs + AUX7_WEIGHT * 7-class CE."""
    eps = 1e-7
    y7 = y_true * (1.0 - LABEL_SMOOTH) + LABEL_SMOOTH / 7.0
    p4 = tf.matmul(y_pred, G_TF)
    y4 = tf.matmul(y_true, G_TF) * (1.0 - LABEL_SMOOTH) + LABEL_SMOOTH / 4.0
    ce7 = -tf.reduce_sum(y7 * tf.math.log(y_pred + eps), axis=-1)
    ce4 = -tf.reduce_sum(y4 * tf.math.log(p4 + eps), axis=-1)
    return ce4 + AUX7_WEIGHT * ce7


def acc4(y_true, y_pred):
    p4 = tf.matmul(y_pred, G_TF)
    y4 = tf.matmul(y_true, G_TF)
    return tf.cast(tf.equal(tf.argmax(p4, -1), tf.argmax(y4, -1)), tf.float32)


# ============================================
# AUGMENTATION (E recomputed from augmented landmarks)
# ============================================
def augment(inputs, y, w):
    img, lm, _ = inputs

    # --- image ---
    img = tf.image.random_flip_left_right(img)          # as v12.2 (landmarks not flipped)
    do_deg = tf.random.uniform([]) < AUG_DEG_PROB
    s = tf.random.uniform([], AUG_DEG_MIN, IMG_SIZE, dtype=tf.int32)
    small = tf.image.resize(img, tf.stack([s, s]), method='bilinear', antialias=True)
    degraded = tf.image.resize(small, [IMG_SIZE, IMG_SIZE], method='bilinear')
    img = tf.where(do_deg, degraded, img)
    noise_on = tf.cast(tf.random.uniform([]) < AUG_NOISE_PROB, tf.float32)
    img = img + tf.random.normal(tf.shape(img), stddev=tf.random.uniform([], 0.0, AUG_NOISE_MAX)) * noise_on
    img = tf.image.random_brightness(img, AUG_BRIGHT)
    img = tf.image.random_contrast(img, AUG_CONTRAST[0], AUG_CONTRAST[1])
    img = tf.image.resize_with_crop_or_pad(img, IMG_SIZE + 4, IMG_SIZE + 4)
    img = tf.image.random_crop(img, size=[IMG_SIZE, IMG_SIZE, 1])
    img = tf.clip_by_value(img, 0.0, 1.0)

    # --- landmarks ---
    coords = tf.reshape(lm, [NUM_LANDMARKS, 2])
    std = tf.random.uniform([], JITTER_MIN, JITTER_MAX)
    coords = coords + tf.random.normal(tf.shape(coords), stddev=std)
    rot_on = tf.cast(tf.random.uniform([]) < 0.5, tf.float32)
    angle = tf.random.uniform([], -MAX_ROT, MAX_ROT) * rot_on
    cos_a, sin_a = tf.cos(angle), tf.sin(angle)
    cx = tf.reduce_mean(coords[:, 0]); cy = tf.reduce_mean(coords[:, 1])
    x_c = coords[:, 0] - cx; y_c = coords[:, 1] - cy
    coords = tf.stack([cos_a * x_c - sin_a * y_c + cx,
                       sin_a * x_c + cos_a * y_c + cy], axis=1)

    eng = engineered_tf(coords)
    return (img, tf.reshape(coords, [RAW_LANDMARK_DIM]), eng), y, w


def make_train_ds(X, L, E, y7_cat, w):
    ds = tf.data.Dataset.from_tensor_slices(((X, L, E), y7_cat, w))
    ds = ds.shuffle(min(len(X), 8000), seed=SEED)
    ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def make_val_ds(X, L, E, y7_cat):
    ds = tf.data.Dataset.from_tensor_slices(((X, L, E), y7_cat))
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


# ============================================
# EVAL HELPERS
# ============================================
def evaluate(deploy, X, L, E, y7, title):
    from sklearn.metrics import classification_report
    p4 = deploy.predict([X, L, E], batch_size=256, verbose=0)
    pred = np.argmax(p4, axis=1)
    y4 = GROUP_MAP[y7]
    acc = (pred == y4).mean() * 100
    print(f"\n===== {title}  |  overall {acc:.2f}%  (n={len(y7)}) =====")
    present = sorted(set(y4.tolist()))
    print(classification_report(y4, pred, labels=present,
                                target_names=[CLASS_NAMES[i] for i in present],
                                digits=4, zero_division=0))
    for i in present:
        m = y4 == i
        print(f"  {CLASS_NAMES[i]:<10} -> {(pred[m] == i).mean() * 100:.2f}%  ({int(m.sum())})")
    print("  Negative sub-emotions (counted correct if predicted Negative):")
    for sid, name in NEG_SUBS.items():
        m = y7 == sid
        if m.sum() == 0:
            continue
        print(f"    {name:<8} -> {(pred[m] == 1).mean() * 100:.2f}%  ({int(m.sum())})")
    return pred, p4


def sanity_check_features(L, E_disk):
    idx = np.arange(min(64, len(L)))
    e_np = engineered_features_numpy(L[idx])
    e_tf = np.stack([engineered_tf(tf.constant(l.reshape(NUM_LANDMARKS, 2))).numpy() for l in L[idx]])
    d_np = np.abs(e_np - e_tf).max()
    d_disk = np.abs(e_np - E_disk[idx]).max()
    print(f"  feature check: |numpy - tf| max = {d_np:.2e} | |numpy - E on disk| max = {d_disk:.2e}")
    if d_np > 1e-3:
        raise SystemExit("TF engineered features differ from numpy — aborting (would feed OOD features).")
    if d_disk > 1e-3:
        print("  WARNING: E on disk differs from numpy recompute — check precompute_engineered_v13.py")


# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    os.makedirs(MODELS_PATH, exist_ok=True)
    np.random.seed(SEED); tf.random.set_seed(SEED); random.seed(SEED)

    print("=" * 60); print("SAFETY"); print("=" * 60)
    if os.path.abspath(BASE_MODEL).startswith(os.path.abspath(MODELS_PATH)):
        raise SystemExit("BASE_MODEL is inside MODELS_PATH — aborting.")
    print(f"  base (read-only): {BASE_MODEL}\n  output          : {MODELS_PATH}/")

    RESUME = "--resume" in sys.argv
    best_path = f"{MODELS_PATH}/best.weights.h5"
    if RESUME:
        EPOCHS = RESUME_EPOCHS
        BASE_LR = RESUME_LR

    # --- model first (keeps layer auto-names identical to v12.3) ---
    print("\nBuilding model + loading v12.3 weights")
    train_model, deploy_model = build_all(load_base=not RESUME)
    if RESUME:
        if not os.path.exists(best_path):
            raise SystemExit(f"--resume needs {best_path}")
        shutil.copy(best_path, best_path.replace(".weights.h5", "_prev.weights.h5"))
        train_model.load_weights(best_path)
        print(f"RESUMED from {best_path}  (backup: best_prev.weights.h5) | lr={BASE_LR}, epochs={EPOCHS}")

    # --- data ---
    print("\nLoading v13 data")
    X_train = np.load(f"{DATA_PATH}/X_train.npy").astype(np.float32)
    L_train = np.load(f"{DATA_PATH}/L_train.npy").astype(np.float32)
    E_train = np.load(f"{DATA_PATH}/E_train.npy").astype(np.float32)
    y_train = np.load(f"{DATA_PATH}/y_train.npy").astype(np.int32)
    X_val = np.load(f"{DATA_PATH}/X_val.npy").astype(np.float32)
    L_val = np.load(f"{DATA_PATH}/L_val.npy").astype(np.float32)
    E_val = np.load(f"{DATA_PATH}/E_val.npy").astype(np.float32)
    y_val = np.load(f"{DATA_PATH}/y_val.npy").astype(np.int32)
    X_test = np.load(f"{DATA_PATH}/X_test.npy").astype(np.float32)
    L_test = np.load(f"{DATA_PATH}/L_test.npy").astype(np.float32)
    E_test = np.load(f"{DATA_PATH}/E_test.npy").astype(np.float32)
    y_test = np.load(f"{DATA_PATH}/y_test.npy").astype(np.int32)
    print(f"  Train {X_train.shape} | Val {X_val.shape} | Test {X_test.shape}")

    sanity_check_features(L_train, E_train)

    # --- optional phone data ---
    phone_val = None
    if os.path.exists(f"{PHONE_PATH}/X.npy"):
        Xp = np.load(f"{PHONE_PATH}/X.npy").astype(np.float32)
        Lp = np.load(f"{PHONE_PATH}/L.npy").astype(np.float32)
        yp = np.load(f"{PHONE_PATH}/y.npy").astype(np.int32)
        Ep = engineered_features_numpy(Lp)
        perm = np.random.permutation(len(Xp))
        n_val = int(len(Xp) * PHONE_HOLDOUT)
        vi, ti = perm[:n_val], perm[n_val:]
        phone_val = (Xp[vi], Lp[vi], Ep[vi], yp[vi])
        X_train = np.concatenate([X_train] + [Xp[ti]] * PHONE_REPEAT)
        L_train = np.concatenate([L_train] + [Lp[ti]] * PHONE_REPEAT)
        E_train = np.concatenate([E_train] + [Ep[ti]] * PHONE_REPEAT)
        y_train = np.concatenate([y_train] + [yp[ti]] * PHONE_REPEAT)
        print(f"  Phone data: {len(ti)} train (x{PHONE_REPEAT}), {n_val} held out")
    else:
        print(f"  No phone data at {PHONE_PATH} — training on FER only")

    y_train_cat = keras.utils.to_categorical(y_train, 7).astype(np.float32)
    y_val_cat = keras.utils.to_categorical(y_val, 7).astype(np.float32)
    w_train = CLASS_W4[GROUP_MAP[y_train]]

    train_ds = make_train_ds(X_train, L_train, E_train, y_train_cat, w_train)
    val_ds = make_val_ds(X_val, L_val, E_val, y_val_cat)

    # --- warm-start check: grouped model must reproduce v12.3 ---
    n_chk = 4000
    p = deploy_model.predict([X_val[:n_chk], L_val[:n_chk], E_val[:n_chk]], batch_size=256, verbose=0)
    warm = (np.argmax(p, 1) == GROUP_MAP[y_val[:n_chk]]).mean()
    print(f"\nStart val acc (first {n_chk}): {warm * 100:.2f}%  (fresh run: should be ~v12.3's 85-86%)")
    if warm < 0.80:
        raise SystemExit("Start accuracy too low — weights failed to load correctly.")

    # --- compile ---
    steps_per_epoch = len(X_train) // BATCH_SIZE
    lr = keras.optimizers.schedules.CosineDecay(BASE_LR, EPOCHS * steps_per_epoch, alpha=MIN_LR_FRAC)
    train_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=grouped_loss,
        metrics=[acc4],
    )

    cbs = [
        callbacks.ModelCheckpoint(best_path, monitor='val_acc4', mode='max',
                                  save_best_only=True, save_weights_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_acc4', mode='max', patience=PATIENCE, verbose=1),
    ]

    print("\n" + "=" * 60)
    print(f"TRAINING v12.4  (epochs={EPOCHS}, lr={BASE_LR}, steps/epoch={steps_per_epoch})")
    print("=" * 60)
    train_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cbs, verbose=1)

    if os.path.exists(best_path):
        train_model.load_weights(best_path)
        print("Restored best checkpoint.")

    # --- eval ---
    print("\n" + "=" * 60); print("EVALUATING v12.4 (single pass = what the app uses)"); print("=" * 60)
    pred, p4 = evaluate(deploy_model, X_test, L_test, E_test, y_test, "FER test")
    if phone_val is not None:
        evaluate(deploy_model, *phone_val, "PHONE held-out")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(GROUP_MAP[y_test], pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title("v12.4 single-pass"); plt.tight_layout()
    plt.savefig(f"{MODELS_PATH}/cm_v12_4.png", dpi=150); plt.close()

    deploy_model.save(f"{MODELS_PATH}/emotion_v12_4.keras")
    np.save(f"{MODELS_PATH}/test_probs_v12_4.npy", p4)
    print(f"\nSaved: {MODELS_PATH}/emotion_v12_4.keras  (4-output, same 3 inputs as v12.3)")
    print("v12.2 and v12.3 untouched.")
    print("Next: rebuild with build_all(load_base=False)[1], load_weights(emotion_v12_4.keras), export TFLite.")