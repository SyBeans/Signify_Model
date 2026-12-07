"""
train_v12_5_lite.py
Lightweight Mobile-Optimized Emotion Model.

This script trains a smaller architecture (~1M params vs 3M) from scratch.
Adjustments for better learning:
  - Lower Dropout (0.2 instead of 0.4) so the small model isn't suffocated.
  - Eased Augmentation (0.25 instead of 0.40) so it learns patterns faster.
  - Lower AUX7_WEIGHT (0.2) so it focuses on the main 4 classes.
  - More Epochs (50) and Patience (10) to allow full convergence.

Saves to: models/face_fer2025_hybrid_v12_5_lite/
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
MODELS_PATH = "models/face_fer2025_hybrid_v12_5_lite"

IMG_SIZE = 48
NUM_LANDMARKS = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2
ENGINEERED_DIM = 26

BATCH_SIZE = 256
EPOCHS     = 50          # Increased from 35
BASE_LR    = 1e-3        
MIN_LR_FRAC = 0.1
PATIENCE   = 10          # Increased from 8
SEED       = 42

LABEL_SMOOTH = 0.05
AUX7_WEIGHT  = 0.2       # Reduced from 0.5 to focus on 4-class task
CLASS_W4     = np.array([1.0, 1.45, 1.05, 1.0], dtype=np.float32) 

# --- Degradation augmentation (EASED for small model) ---
AUG_DEG_PROB  = 0.25     # Reduced from 0.40
AUG_DEG_MIN   = 32                       
AUG_NOISE_PROB = 0.25    # Reduced from 0.40
AUG_NOISE_MAX = 0.03                     
AUG_BRIGHT    = 0.10
AUG_CONTRAST  = (0.9, 1.1)
JITTER_MIN, JITTER_MAX = 0.0005, 0.005   
MAX_ROT = 0.08                           

CLASSES7    = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
CLASS_NAMES = ["Positive", "Negative", "Surprise", "Neutral"]
NUM_CLASSES = 4
GROUP_MAP   = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
G_NP = np.zeros((7, 4), dtype=np.float32)
G_NP[np.arange(7), GROUP_MAP] = 1.0
G_TF = tf.constant(G_NP)
NEG_SUBS = {0: "Angry", 1: "Disgust", 2: "Fear", 5: "Sad"}

# ============================================
# ENGINEERED FEATURES — numpy
# ============================================
def engineered_features_numpy(L_936):
    lm = L_936.reshape(-1, NUM_LANDMARKS, 2).astype(np.float32)
    center = lm.mean(axis=1, keepdims=True)
    c = lm - center
    max_d = np.linalg.norm(c, axis=-1).max(axis=1, keepdims=True)[..., None] + 1e-6
    n = c / max_d

    def dist(a, b): return np.linalg.norm(n[:, a] - n[:, b], axis=-1) + 1e-6
    def y(i): return n[:, i, 1]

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
# ENGINEERED FEATURES — TensorFlow
# ============================================
def engineered_tf(coords):
    center = tf.reduce_mean(coords, axis=0, keepdims=True)
    c = coords - center
    max_d = tf.reduce_max(tf.norm(c, axis=-1)) + 1e-6
    n = c / max_d

    def dist(a, b): return tf.norm(n[a] - n[b]) + 1e-6
    def y(i): return n[i, 1]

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
# MODEL (LITE ARCHITECTURE)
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

def residual_mlp_block(x, units, drop=0.2):
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h); h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x); x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h])
    x = layers.Activation('relu')(x)
    return x

def build_all():
    # --- 1. LITE IMAGE BRANCH ---
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    
    xi = layers.Conv2D(16, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 16,  drop=0.10)
    xi = residual_conv_block(xi, 32,  stride=2, drop=0.15)
    xi = residual_conv_block(xi, 64,  stride=2, drop=0.20)
    xi = residual_conv_block(xi, 128, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    
    # SMALLER Dense + LOWER DROPOUT (0.2)
    xi = layers.Dense(64, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.2)(xi)

    # --- 2. LITE LANDMARK BRANCH ---
    lm_input = layers.Input(shape=(RAW_LANDMARK_DIM,), name='landmarks')
    eng_input = layers.Input(shape=(ENGINEERED_DIM,), name='engineered')

    lm = layers.Reshape((NUM_LANDMARKS, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1, keepdims=True), output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6, output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(lambda i: i[0] / i[1], output_shape=(NUM_LANDMARKS, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((RAW_LANDMARK_DIM,), name='lm_flat')(normed)

    lm_combined = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])
    
    # SMALLER MLP + LOWER DROPOUT (0.2)
    xl = residual_mlp_block(lm_combined, 256, drop=0.2)
    xl = residual_mlp_block(xl,           128, drop=0.2)
    xl = residual_mlp_block(xl,            64, drop=0.2)

    # --- 3. FUSION ---
    combined = layers.Concatenate()([xi, xl])
    
    combined = layers.Dense(64, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    feat = layers.Dropout(0.2)(combined) # LOWER DROPOUT (0.2)

    inputs = [img_input, lm_input, eng_input]

    # 7-class head (trained from scratch)
    head7 = layers.Dense(7, activation='softmax', name='head7')
    p7 = head7(feat)

    group4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                          kernel_initializer=keras.initializers.Constant(G_NP))
    p4 = group4(p7)

    train_model = models.Model(inputs, p7, name='emotion_v12_5_lite_train')
    deploy_model = models.Model(inputs, p4, name='emotion_v12_5_lite')
    return train_model, deploy_model

# ============================================
# LOSS / METRIC / AUGMENTATION
# ============================================
def grouped_loss(y_true, y_pred):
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

def augment(inputs, y, w):
    img, lm, _ = inputs
    img = tf.image.random_flip_left_right(img)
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

    coords = tf.reshape(lm, [NUM_LANDMARKS, 2])
    std = tf.random.uniform([], JITTER_MIN, JITTER_MAX)
    coords = coords + tf.random.normal(tf.shape(coords), stddev=std)
    rot_on = tf.cast(tf.random.uniform([]) < 0.5, tf.float32)
    angle = tf.random.uniform([], -MAX_ROT, MAX_ROT) * rot_on
    cos_a, sin_a = tf.cos(angle), tf.sin(angle)
    cx = tf.reduce_mean(coords[:, 0]); cy = tf.reduce_mean(coords[:, 1])
    x_c = coords[:, 0] - cx; y_c = coords[:, 1] - cy
    coords = tf.stack([cos_a * x_c - sin_a * y_c + cx, sin_a * x_c + cos_a * y_c + cy], axis=1)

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
        if m.sum() == 0: continue
        print(f"    {name:<8} -> {(pred[m] == 1).mean() * 100:.2f}%  ({int(m.sum())})")
    return pred, p4

# ============================================
# MAIN
# ============================================
if __name__ == "__main__":
    os.makedirs(MODELS_PATH, exist_ok=True)
    np.random.seed(SEED); tf.random.set_seed(SEED); random.seed(SEED)

    print("\nBuilding LITE model from scratch")
    train_model, deploy_model = build_all()
    print(f"Total Parameters: {train_model.count_params():,} (v12.3 was 2,985,664)")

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

    y_train_cat = keras.utils.to_categorical(y_train, 7).astype(np.float32)
    y_val_cat = keras.utils.to_categorical(y_val, 7).astype(np.float32)
    w_train = CLASS_W4[GROUP_MAP[y_train]]

    train_ds = make_train_ds(X_train, L_train, E_train, y_train_cat, w_train)
    val_ds = make_val_ds(X_val, L_val, E_val, y_val_cat)

    steps_per_epoch = len(X_train) // BATCH_SIZE
    lr = keras.optimizers.schedules.CosineDecay(BASE_LR, EPOCHS * steps_per_epoch, alpha=MIN_LR_FRAC)
    train_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
        loss=grouped_loss,
        metrics=[acc4],
    )

    best_path = f"{MODELS_PATH}/best.weights.h5"
    cbs = [
        callbacks.ModelCheckpoint(best_path, monitor='val_acc4', mode='max',
                                  save_best_only=True, save_weights_only=True, verbose=1),
        callbacks.EarlyStopping(monitor='val_acc4', mode='max', patience=PATIENCE, verbose=1),
    ]

    print("\n" + "=" * 60)
    print(f"TRAINING v12.5 LITE (epochs={EPOCHS}, lr={BASE_LR}, steps/epoch={steps_per_epoch})")
    print("=" * 60)
    train_model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=cbs, verbose=1)

    if os.path.exists(best_path):
        train_model.load_weights(best_path)

    print("\n" + "=" * 60); print("EVALUATING v12.5 LITE"); print("=" * 60)
    pred, p4 = evaluate(deploy_model, X_test, L_test, E_test, y_test, "FER test")

    deploy_model.save(f"{MODELS_PATH}/emotion_v12_5_lite.keras")
    print(f"\nSaved: {MODELS_PATH}/emotion_v12_5_lite.keras")