"""
train_emotion_small.py
Makes a LIGHTER version of the v12.4 emotion model by knowledge distillation:
  teacher = your trained v12.4 (frozen)          -> its soft predictions are the extra target
  student = same design, fewer channels / units   -> trained on the same data + same augmentation

The student has the SAME 3 inputs (image, landmarks, engineered) and the SAME 4 outputs
[Positive, Negative, Surprise, Neutral], so the Flutter app does not change - only the .tflite file.

Put this file in the SAME folder as fine_tune_v12_4.py (it imports the data code, the
engineered-feature code, the augmentation and the loss from there, so nothing can drift).

    python train_emotion_small.py --variant half      # ~1.0M params (teacher 3.0M), try this first
    python train_emotion_small.py --variant quarter   # ~0.76M params, fastest

Output (your v12.4 files are never touched):
    models/face_emotion_small_<variant>/best_student.weights.h5
    models/face_emotion_small_<variant>/emotion_small_<variant>.keras
    convert/output/emotion_model_small_<variant>.tflite
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import time
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks, regularizers
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

BASE = os.path.expanduser("~/Signify/Signify_Model")
HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(BASE, "train"), BASE):
    if d not in sys.path:
        sys.path.insert(0, d)
try:
    import fine_tune_v12_4 as ft          # data code, features, augmentation, loss (no training on import)
except ImportError:
    raise SystemExit("Put train_emotion_small.py in the same folder as fine_tune_v12_4.py")

# ============================================
# CONFIG
# ============================================
TEACHER_CKPT = f"{BASE}/models/face_fer2025_hybrid_v12_4b/best.weights.h5"        # 7-class training checkpoint
TEACHER_FULL = f"{BASE}/models/face_fer2025_hybrid_v12_4b/emotion_v12_4.keras"    # 4-output deploy model
DATA_PATH = ft.DATA_PATH

STUDENTS = {
    # image channels (stem, b1, b2, b3, b4) | landmark MLP units | fusion width
    "half":    dict(ch=(16, 16, 32, 64, 128), mlp=(256, 128, 64), fuse=64),
    "quarter": dict(ch=(8, 8, 16, 32, 64),    mlp=(256, 128, 64), fuse=64),
}

EPOCHS = 60
BASE_LR = 1e-3            # student is trained from scratch (the teacher was only fine-tuned at 5e-5)
MIN_LR_FRAC = 0.01
PATIENCE = 12
ALPHA = 0.5               # weight of the hard-label loss; (1 - ALPHA) goes to copying the teacher
TEMP = 2.0                # softening of the teacher's predictions
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="half", choices=list(STUDENTS))
ap.add_argument("--epochs", type=int, default=EPOCHS)
ap.add_argument("--alpha", type=float, default=ALPHA)
ap.add_argument("--temp", type=float, default=TEMP)
args = ap.parse_args()

OUT = f"{BASE}/models/face_emotion_small_{args.variant}"
TFLITE_OUT = f"{BASE}/convert/output/emotion_model_small_{args.variant}.tflite"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(TFLITE_OUT), exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

IMG, NL, RAW, ENG = ft.IMG_SIZE, ft.NUM_LANDMARKS, ft.RAW_LANDMARK_DIM, ft.ENGINEERED_DIM
G_TF = ft.G_TF


# ============================================
# STUDENT MODEL (same inputs/outputs/preprocessing as v12.4, smaller)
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
        shortcut = layers.Conv2D(filters, 1, strides=stride, padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    x = layers.Conv2D(filters, 3, strides=stride, padding='same', use_bias=False,
                      kernel_regularizer=regularizers.l2(1e-4))(x)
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
    return layers.Activation('relu')(x)


def build_student(ch, mlp, fuse):
    """Returns (train_model: inputs -> p7, deploy_model: inputs -> p4)."""
    img_input = layers.Input(shape=(IMG, IMG, 1), name="image")
    xi = layers.Conv2D(ch[0], 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, ch[1], drop=0.10)
    xi = residual_conv_block(xi, ch[2], stride=2, drop=0.15)
    xi = residual_conv_block(xi, ch[3], stride=2, drop=0.20)
    xi = residual_conv_block(xi, ch[4], stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(fuse, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.4)(xi)

    lm_input = layers.Input(shape=(RAW,), name='landmarks')
    eng_input = layers.Input(shape=(ENG,), name='engineered')
    lm = layers.Reshape((NL, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1, keepdims=True),
                           output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(
        lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6,
        output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(lambda i: i[0] / i[1], output_shape=(NL, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((RAW,), name='lm_flat')(normed)
    xl = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])
    for u in mlp:
        xl = residual_mlp_block(xl, u, drop=0.30)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(fuse, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    feat = layers.Dropout(0.4)(combined)

    inputs = [img_input, lm_input, eng_input]
    p7 = layers.Dense(7, activation='softmax', name='head7')(feat)
    p4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                      kernel_initializer=keras.initializers.Constant(ft.G_NP))(p7)
    return (models.Model(inputs, p7, name='student_p7'),
            models.Model(inputs, p4, name='student_p4'))


# ============================================
# TEACHER (frozen v12.4)
# ============================================
def load_teacher():
    t_train, t_deploy = ft.build_all(load_base=False)
    for cand in (TEACHER_CKPT, TEACHER_FULL):
        if not os.path.exists(cand):
            print(f"  teacher file missing: {cand}"); continue
        try:
            if cand.endswith(".weights.h5"):
                t_train.load_weights(cand)
            else:
                t_deploy.load_weights(cand)
            print(f"  teacher weights loaded from {os.path.basename(cand)}")
            t_train.trainable = False
            return t_train, t_deploy
        except Exception as e:
            print(f"  load failed ({os.path.basename(cand)}): {e}")
    raise SystemExit("Could not load the v12.4 teacher weights")


# ============================================
# DISTILLATION LOSS / METRIC
# model output = concat[student_p7 (7), teacher_p7 (7)]
# ============================================
def make_kd_loss(alpha, temp):
    def kd_loss(y_true, y_pred):
        eps = 1e-7
        s = y_pred[:, :7]
        t = tf.stop_gradient(y_pred[:, 7:])
        hard = ft.grouped_loss(y_true, s)                       # same loss v12.4 was trained with
        ps = tf.nn.softmax(tf.math.log(s + eps) / temp)
        pt = tf.nn.softmax(tf.math.log(t + eps) / temp)
        kl = tf.reduce_sum(pt * (tf.math.log(pt + eps) - tf.math.log(ps + eps)), axis=-1) * temp * temp
        return alpha * hard + (1.0 - alpha) * kl
    return kd_loss


def acc4_student(y_true, y_pred):
    return ft.acc4(y_true, y_pred[:, :7])


class SaveBestStudent(callbacks.Callback):
    def __init__(self, student_train, path):
        super().__init__()
        self.student, self.path, self.best = student_train, path, -1.0

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get("val_acc4_student", -1.0)
        if v > self.best:
            self.best = v
            self.student.save_weights(self.path)
            print(f"  -> best student val_acc4 {v:.4f} saved", flush=True)


# ============================================
# EVAL / EXPORT HELPERS
# ============================================
def make_degraded(X, L, seed=7):
    """Phone-like test copy: low-res face (48 -> 28 -> 48), pixel noise, landmark jitter."""
    rng = np.random.default_rng(seed)
    small = tf.image.resize(tf.constant(X), [28, 28], method='bilinear', antialias=True)
    Xd = tf.image.resize(small, [IMG, IMG], method='bilinear').numpy()
    Xd = np.clip(Xd + rng.normal(0, 0.02, Xd.shape), 0, 1).astype(np.float32)
    Ld = (L + rng.normal(0, 0.003, L.shape)).astype(np.float32)
    return Xd, Ld, ft.engineered_features_numpy(Ld)


def predict4(deploy, X, L, E):
    return deploy.predict([X, L, E], batch_size=256, verbose=0)


def to_tflite(deploy, path):
    @tf.function
    def serve(img, lm, eng):
        return deploy([img, lm, eng], training=False)
    concrete = serve.get_concrete_function(
        tf.TensorSpec([1, IMG, IMG, 1], tf.float32, name='image'),
        tf.TensorSpec([1, RAW], tf.float32, name='landmarks'),
        tf.TensorSpec([1, ENG], tf.float32, name='engineered'))
    frozen = convert_variables_to_constants_v2(concrete)
    conv = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    blob = conv.convert()
    with open(path, "wb") as f:
        f.write(blob)
    return blob


def tflite_run(blob, X, L, E, n, time_runs=100):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    ins = it.get_input_details()
    idx = {k: next(d['index'] for d in ins if k in d['name'].lower())
           for k in ('image', 'landmark', 'engineered')}
    out_idx = it.get_output_details()[0]['index']
    preds = []
    for i in range(n):
        it.set_tensor(idx['image'], X[i:i + 1]); it.set_tensor(idx['landmark'], L[i:i + 1])
        it.set_tensor(idx['engineered'], E[i:i + 1]); it.invoke()
        preds.append(int(np.argmax(it.get_tensor(out_idx)[0])))
    for _ in range(10):
        it.invoke()
    t0 = time.perf_counter()
    for _ in range(time_runs):
        it.invoke()
    return np.array(preds), (time.perf_counter() - t0) / time_runs * 1000


# ============================================
# MAIN
# ============================================
print("=" * 60)
print(f"EMOTION DISTILLATION  student={args.variant}  {STUDENTS[args.variant]}")
print("=" * 60)

print("\nLoading teacher (v12.4)")
teacher_train, teacher_deploy = load_teacher()

print("\nLoading data")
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
print(f"  train {X_train.shape}  val {X_val.shape}  test {X_test.shape}")

y_train_cat = keras.utils.to_categorical(y_train, 7).astype(np.float32)
y_val_cat = keras.utils.to_categorical(y_val, 7).astype(np.float32)
w_train = ft.CLASS_W4[ft.GROUP_MAP[y_train]]

# teacher baseline on the same test sets (this is the bar the student must reach)
y4_test = ft.GROUP_MAP[y_test]
t_p4 = predict4(teacher_deploy, X_test, L_test, E_test)
t_acc = float((t_p4.argmax(1) == y4_test).mean())
Xd, Ld, Ed = make_degraded(X_test, L_test)
t_pd = predict4(teacher_deploy, Xd, Ld, Ed)
t_acc_d = float((t_pd.argmax(1) == y4_test).mean())
t_neg = float((t_p4.argmax(1)[y4_test == 1] == 1).mean())
print(f"  teacher: FER test {t_acc * 100:.2f}%   degraded test {t_acc_d * 100:.2f}%   Negative {t_neg * 100:.2f}%")
if t_acc < 0.80:
    raise SystemExit("Teacher accuracy too low - weights did not load correctly.")

# student + distillation wrapper
student_train, student_deploy = build_student(**STUDENTS[args.variant])
print(f"\nstudent params: {student_deploy.count_params():,}   teacher params: {teacher_deploy.count_params():,}")

in_img = layers.Input(shape=(IMG, IMG, 1), name="image")
in_lm = layers.Input(shape=(RAW,), name="landmarks")
in_eng = layers.Input(shape=(ENG,), name="engineered")
ins = [in_img, in_lm, in_eng]
s_out = student_train(ins)
t_out = teacher_train(ins, training=False)
wrapper = models.Model(ins, layers.Concatenate()([s_out, t_out]), name="distill")

train_ds = ft.make_train_ds(X_train, L_train, E_train, y_train_cat, w_train)
val_ds = ft.make_val_ds(X_val, L_val, E_val, y_val_cat)
steps = len(X_train) // ft.BATCH_SIZE
lr = keras.optimizers.schedules.CosineDecay(BASE_LR, args.epochs * steps, alpha=MIN_LR_FRAC)
wrapper.compile(optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4),
                loss=make_kd_loss(args.alpha, args.temp), metrics=[acc4_student])

best_path = f"{OUT}/best_student.weights.h5"
cbs = [SaveBestStudent(student_train, best_path),
       callbacks.EarlyStopping(monitor="val_acc4_student", mode="max", patience=PATIENCE, verbose=1)]

print("\n" + "=" * 60)
print(f"TRAINING  (epochs={args.epochs}, lr={BASE_LR}, steps/epoch={steps}, alpha={args.alpha}, T={args.temp})")
print("=" * 60)
wrapper.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=cbs, verbose=1)

student_train.load_weights(best_path)
print("\nRestored best student weights")

# ---- compare ----
s_p4 = predict4(student_deploy, X_test, L_test, E_test)
s_acc = float((s_p4.argmax(1) == y4_test).mean())
s_pd = predict4(student_deploy, Xd, Ld, Ed)
s_acc_d = float((s_pd.argmax(1) == y4_test).mean())
s_neg = float((s_p4.argmax(1)[y4_test == 1] == 1).mean())
agree = float((s_p4.argmax(1) == t_p4.argmax(1)).mean())
ft.evaluate(student_deploy, X_test, L_test, E_test, y_test, f"STUDENT {args.variant} - FER test")

student_deploy.save(f"{OUT}/emotion_small_{args.variant}.keras")

# ---- export + verify TFLite ----
print("\n" + "=" * 60); print("EXPORT TFLite"); print("=" * 60)
n_chk = min(300, len(X_test))
s_blob = to_tflite(student_deploy, TFLITE_OUT)
s_tfl, s_ms = tflite_run(s_blob, X_test, L_test, E_test, n_chk)
s_match = float((s_tfl == s_p4.argmax(1)[:n_chk]).mean())
t_blob = to_tflite(teacher_deploy, os.path.join(OUT, "teacher_reference.tflite"))   # same-PC timing reference
_, t_ms = tflite_run(t_blob, X_test, L_test, E_test, 5)
os.remove(os.path.join(OUT, "teacher_reference.tflite"))

res = dict(variant=args.variant, student_params=int(student_deploy.count_params()),
           teacher_params=int(teacher_deploy.count_params()),
           student_fer=s_acc, teacher_fer=t_acc, student_degraded=s_acc_d, teacher_degraded=t_acc_d,
           student_negative=s_neg, teacher_negative=t_neg, agreement=agree,
           tflite_mb=len(s_blob) / 1e6, tflite_match_keras=s_match,
           student_ms_pc=s_ms, teacher_ms_pc=t_ms)
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)

print("\n" + "=" * 60)
print("COMPARISON  (single pass, what the app uses)")
print("=" * 60)
print(f"  {'':<26}{'teacher v12.4':>15}{'student ' + args.variant:>16}")
print(f"  {'parameters':<26}{teacher_deploy.count_params():>15,}{student_deploy.count_params():>16,}")
print(f"  {'FER test accuracy':<26}{t_acc * 100:>14.2f}%{s_acc * 100:>15.2f}%")
print(f"  {'Negative accuracy':<26}{t_neg * 100:>14.2f}%{s_neg * 100:>15.2f}%")
print(f"  {'degraded test (far/blurry)':<26}{t_acc_d * 100:>14.2f}%{s_acc_d * 100:>15.2f}%")
print(f"  {'speed on this PC (ms)':<26}{t_ms:>15.2f}{s_ms:>16.2f}   ({t_ms / s_ms:.1f}x faster)")
print(f"  student agrees with teacher on {agree * 100:.1f}% of test faces")
print(f"  TFLite: {len(s_blob) / 1e6:.2f} MB, matches Keras on {s_match * 100:.1f}% -> {TFLITE_OUT}")
ok = s_match >= 0.98
print("\n" + ("OK: TFLite conversion correct" if ok else "CHECK: TFLite differs from Keras - paste this output"))
print("Accept the student only if FER and degraded accuracy are within ~1 point of the teacher.")