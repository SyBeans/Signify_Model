"""
finetune_rafdb.py — FINAL (weight 1.45, full diagnostics)
Base: v12.3 (86.33%, Neg 81.25%, Sad 76.5%)
Weight: 1.45 (same as v12.3 — trust what worked)
Data: merged FER+RAF (135,958 train, +1,607 Sad for webcam Neg boost)
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '8'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks, regularizers
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import random

tf.config.threading.set_inter_op_parallelism_threads(8)
tf.config.threading.set_intra_op_parallelism_threads(8)
keras.config.enable_unsafe_deserialization()

DATA_PATH   = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer_raf_merged")
BASE_MODEL  = "models/face_fer2025_hybrid_v12_3/emotion_v12_3_best.keras"
MODELS_PATH = "models/face_fer2025_hybrid_v13_rafdb"
os.makedirs(MODELS_PATH, exist_ok=True)

BATCH_SIZE = 256
EPOCHS = 15
BASE_LR = 5e-5
SEED = 42

CLASS_NAMES = ["Positive", "Negative", "Surprise", "Neutral"]
NUM_CLASSES = 4

np.random.seed(SEED); tf.random.set_seed(SEED); random.seed(SEED)

# ============================================
# ARCHITECTURE (identical to v12.2/v12.3)
# ============================================
def se_block(x, ratio=8):
    ch = x.shape[-1]; s = layers.GlobalAveragePooling2D()(x)
    s = layers.Dense(max(ch // ratio, 4), activation='relu')(s)
    s = layers.Dense(ch, activation='sigmoid')(s); s = layers.Reshape((1, 1, ch))(s)
    return layers.Multiply()([x, s])

def residual_conv_block(x, filters, stride=1, drop=0.0):
    shortcut = x
    if stride != 1 or x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x); x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x); x = se_block(x)
    x = layers.Add()([x, shortcut]); x = layers.Activation('relu')(x)
    if drop > 0: x = layers.Dropout(drop)(x)
    return x

def residual_mlp_block(x, units, drop=0.3):
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h); h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x); x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h]); x = layers.Activation('relu')(x)
    return x

def build_model():
    img_input = layers.Input(shape=(48, 48, 1), name="image")
    xi = layers.Conv2D(32, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 32, drop=0.10)
    xi = residual_conv_block(xi, 64, stride=2, drop=0.15)
    xi = residual_conv_block(xi, 128, stride=2, drop=0.20)
    xi = residual_conv_block(xi, 256, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(128, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.4)(xi)

    lm_input  = layers.Input(shape=(936,), name='landmarks')
    eng_input = layers.Input(shape=(26,), name='engineered')

    lm = layers.Reshape((468, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1, keepdims=True), output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6, output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(lambda i: i[0] / i[1], output_shape=(468, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((936,), name='lm_flat')(normed)

    lm_combined = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])
    xl = residual_mlp_block(lm_combined, 512, drop=0.30)
    xl = residual_mlp_block(xl, 256, drop=0.30)
    xl = residual_mlp_block(xl, 128, drop=0.25)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(128, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    combined = layers.Dropout(0.4)(combined)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(combined)
    return models.Model(inputs=[img_input, lm_input, eng_input], outputs=out)

# ============================================
# LOAD DATA
# ============================================
print("=" * 60); print("📥 Loading merged FER+RAF"); print("=" * 60)

X_train = np.load(f"{DATA_PATH}/X_train.npy").astype(np.float32)
L_train = np.load(f"{DATA_PATH}/L_train.npy").astype(np.float32)
E_train = np.load(f"{DATA_PATH}/E_train.npy").astype(np.float32)
y_train = np.load(f"{DATA_PATH}/y_train.npy")

X_val = np.load(f"{DATA_PATH}/X_val.npy").astype(np.float32)
L_val = np.load(f"{DATA_PATH}/L_val.npy").astype(np.float32)
E_val = np.load(f"{DATA_PATH}/E_val.npy").astype(np.float32)
y_val = np.load(f"{DATA_PATH}/y_val.npy")

X_test = np.load(f"{DATA_PATH}/X_test.npy").astype(np.float32)
L_test = np.load(f"{DATA_PATH}/L_test.npy").astype(np.float32)
E_test = np.load(f"{DATA_PATH}/E_test.npy").astype(np.float32)
y_test = np.load(f"{DATA_PATH}/y_test.npy")

# Try to load 7-class for Sad breakdown (optional — script works without)
y7_test = None
y7_path = f"{DATA_PATH}/y7_test.npy"
if os.path.exists(y7_path):
    y7_test = np.load(y7_path)
    print(f"✅ Loaded y7_test.npy — Sad sub-emotion breakdown available")
else:
    print(f"⚠️  y7_test.npy missing — will skip Sad breakdown")

print(f"Train: {X_train.shape} | 4-class: {np.bincount(y_train, minlength=4)}")
print(f"Val:   {X_val.shape}")
print(f"Test:  {X_test.shape}")

y_train_cat = keras.utils.to_categorical(y_train, NUM_CLASSES).astype(np.float32)
y_val_cat = keras.utils.to_categorical(y_val, NUM_CLASSES).astype(np.float32)

train_ds = tf.data.Dataset.from_tensor_slices(((X_train, L_train, E_train), y_train_cat)).shuffle(8000, seed=SEED).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices(((X_val, L_val, E_val), y_val_cat)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ============================================
# BUILD + LOAD v12.3
# ============================================
print(f"\n🔨 Building + loading v12.3")
model = build_model()
model.load_weights(BASE_MODEL)
print(f"✅ Base = v12.3 (86.33% | Neg 81.25% | Sad 76.5%)")

# ============================================
# COMPILE — 1.45 (same as v12.3, trusted)
# ============================================
class_weights = {0: 1.0, 1: 1.45, 2: 1.05, 3: 1.0}
print(f"\n📊 Class weights: {class_weights}")
print(f"   Negative 1.45 — same as v12.3 (validated)")
print(f"   + RAF-DB diverse data (+1,607 Sad for webcam Neg boost)")

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=BASE_LR, weight_decay=1e-4),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

# ============================================
# TRAIN
# ============================================
callbacks_list = [
    callbacks.ModelCheckpoint(f"{MODELS_PATH}/emotion_v13_raf_best.keras",
                              monitor='val_accuracy', save_best_only=True, verbose=1),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=4,
                            restore_best_weights=True, verbose=1),
]

print("\n" + "=" * 60); print(f"🚀 Fine-tuning (LR={BASE_LR}, {EPOCHS} epochs)"); print("=" * 60)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS,
          class_weight=class_weights, callbacks=callbacks_list, verbose=1)

# ============================================
# TEST EVALUATION
# ============================================
print("\n" + "=" * 60); print("📊 EVALUATING"); print("=" * 60)

def predict_tta(X, L, E, batch=128):
    p1 = model.predict([X, L, E], batch_size=batch, verbose=0)
    Xf = X[:, :, ::-1, :]
    p2 = model.predict([Xf, L, E], batch_size=batch, verbose=0)
    return (p1 + p2) / 2.0

p_single = model.predict([X_test, L_test, E_test], batch_size=256, verbose=0)
pred_single = np.argmax(p_single, axis=1)
acc_single = (pred_single == y_test).mean() * 100

y_prob = predict_tta(X_test, L_test, E_test)
y_pred = np.argmax(y_prob, axis=1)
acc_tta = (y_pred == y_test).mean() * 100

print(f"\n✅ Single-pass: {acc_single:.2f}%")
print(f"✅ TTA:         {acc_tta:.2f}%")

print("\n📋 Classification Report (TTA):")
print(classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4))

print("📊 Per-Class (TTA):")
for i, name in enumerate(CLASS_NAMES):
    mask = y_test == i
    cls_acc = (y_pred[mask] == i).mean() * 100
    verdict = "✅" if cls_acc >= 0.80 else ("⚠️" if cls_acc >= 0.65 else "❌")
    print(f"  {verdict} {name:<10} → {cls_acc:.2f}%")

# Sad sub-emotion (only if y7_test loaded)
if y7_test is not None:
    NEG_SUBS = {0: "Angry", 1: "Disgust", 2: "Fear", 5: "Sad"}
    print("\n📊 Negative sub-emotion (v12.3 baseline: Angry 82.2, Disgust 87.9, Fear 78.4, Sad 76.5):")
    for sub_id, sub_name in NEG_SUBS.items():
        mask = (y7_test == sub_id)
        n = int(mask.sum())
        if n == 0: continue
        correct = int((y_pred[mask] == 1).sum())
        acc = correct / n * 100
        verdict = "✅" if acc >= 0.80 else ("⚠️" if acc >= 0.65 else "❌")
        delta = acc - {"Angry": 82.2, "Disgust": 87.9, "Fear": 78.4, "Sad": 76.5}[sub_name]
        sign = "+" if delta >= 0 else ""
        print(f"  {verdict} {sub_name:<10} → {acc:.2f}%  ({correct}/{n})  [{sign}{delta:.1f}% vs v12.3]")

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title(f'v13-RAF | TTA acc={acc_tta:.2f}%')
plt.tight_layout()
plt.savefig(f"{MODELS_PATH}/cm_v13_raf.png", dpi=150)
plt.close()

model.save(f"{MODELS_PATH}/emotion_v13_raf.keras")
np.save(f"{MODELS_PATH}/test_probs_v13_raf.npy", y_prob)

# ============================================
# FINAL COMPARISON
# ============================================
neg_acc = (y_pred[y_test == 1] == 1).mean() * 100
sad_acc = (y_pred[y7_test == 5] == 1).mean() * 100 if y7_test is not None else 0.0

print("\n" + "=" * 60)
print("📊 FINAL COMPARISON")
print("=" * 60)
print(f"  {'Model':<12} | {'Overall':<10} | {'Negative':<10} | {'Sad':<8}")
print("-" * 50)
print(f"  {'v12.3':<12} | {'86.33%':<10} | {'81.25%':<10} | {'76.50%'}")
print(f"  {'v13-RAF':<12} | {f'{acc_tta:.2f}%':<10} | {f'{neg_acc:.2f}%':<10} | {f'{sad_acc:.2f}%' if y7_test is not None else 'N/A'}")
print("=" * 60)

if acc_tta >= 86.0:
    print("✅ Deploy v13-RAF (also test webcam Neg)")
else:
    print("⚠️ v12.3 wins on test — but check webcam anyway (domain gap fix)")

print(f"\n📁 Saved: {MODELS_PATH}/emotion_v13_raf.keras")
print(f"📌 Webcam test: python train/test_webcam_v12_2.py --model {MODELS_PATH}/emotion_v13_raf_best.keras")