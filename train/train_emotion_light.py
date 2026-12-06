"""
train_emotion_light.py
A NEW lightweight emotion model, trained FROM SCRATCH - no teacher, no distillation.
It combines, in one script, everything that made v12.2 and v12.4 good:

  from v12.2   : the from-scratch recipe  (80 epochs, AdamW, LR 5e-4 with 2 warm-up epochs then
                 cosine down to 1e-5, batch 256, label smoothing 0.05, patience 15) and the
                 architecture family (residual conv + SE image branch, landmark normalisation,
                 residual MLP on landmarks + 26 engineered features)
  from v12.4   : the training tricks - degradation augmentation (low-res, noise, contrast,
                 brightness, crop, rotation, landmark jitter) with the engineered features
                 RECOMPUTED from the jittered landmarks, the 7-class head merged into 4 classes
                 inside the model, the class weights [1.0, 1.45, 1.05, 1.0] and the 7+4 class loss
  new          : smaller networks (the "variants" below) so it runs faster on the phone

v12.4 is only a REFERENCE: it is loaded at the end to print a side-by-side comparison. It never
teaches the new model. Same 3 inputs (image, landmarks, engineered) and same 4 outputs
[Positive, Negative, Surprise, Neutral], so the Flutter app does not change - only the .tflite.

Put this file in the SAME folder as fine_tune_v12_4.py (data code, augmentation, features and loss
are imported from it, so they can never drift from what v12.4 used).

    python train_emotion_light.py --variant lm        # landmarks + engineered only (no image branch)
    python train_emotion_light.py --variant quarter   # smallest image model
    python train_emotion_light.py --variant half
    python train_emotion_light.py --variant mid
    python train_emotion_light.py --variant big       # closest to v12.4's size

Long runs: it is safe to stop (Ctrl+C / reboot) and continue:
    python train_emotion_light.py --variant mid --resume
Stopped early and want the result from the best weights so far:
    python train_emotion_light.py --variant mid --export-only

Smaller files (fp16 = half size, int8 = quarter size) from the finished model, no retraining:
    python train_emotion_light.py --variant big --export-only --quantize

Output (your v12.2 / v12.3 / v12.4 files are never touched):
    models/face_emotion_light_<variant>/{best.weights.h5, last.weights.h5, state.json,
                                         emotion_light_<variant>.keras, results.json}
    convert/output/emotion_model_light_<variant>.tflite
    convert/output/emotion_model_light_<variant>_fp16.tflite      (with --quantize)
    convert/output/emotion_model_light_<variant>_dynint8.tflite   (with --quantize)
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
    raise SystemExit("Put train_emotion_light.py in the same folder as fine_tune_v12_4.py")

# ============================================
# CONFIG
# ============================================
REF_CKPT = f"{BASE}/models/face_fer2025_hybrid_v12_4b/best.weights.h5"        # v12.4 (reference only)
REF_FULL = f"{BASE}/models/face_fer2025_hybrid_v12_4b/emotion_v12_4.keras"
DATA_PATH = ft.DATA_PATH

VARIANTS = {
    # image channels (stem, b1, b2, b3, b4) | landmark MLP units | fusion width | image branch?
    "lm":      dict(ch=None,                    mlp=(512, 256, 128), fuse=128, use_image=False),
    "quarter": dict(ch=(8, 8, 16, 32, 64),      mlp=(256, 128, 64),  fuse=64,  use_image=True),
    "half":    dict(ch=(16, 16, 32, 64, 128),   mlp=(256, 128, 64),  fuse=64,  use_image=True),
    "mid":     dict(ch=(16, 16, 32, 64, 128),   mlp=(512, 256, 128), fuse=128, use_image=True),
    "big":     dict(ch=(24, 24, 48, 96, 192),   mlp=(512, 256, 128), fuse=128, use_image=True),
}

# v12.2 from-scratch recipe
EPOCHS = 80
BASE_LR = 5e-4
MIN_LR = 1e-5
WARMUP_EPOCHS = 2
WEIGHT_DECAY = 1e-4
PATIENCE = 15
SEED = 42
MLP_DROPS = (0.30, 0.30, 0.25)            # v12.2: 512 -> 0.30, 256 -> 0.30, 128 -> 0.25

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="mid", choices=list(VARIANTS))
ap.add_argument("--epochs", type=int, default=EPOCHS)
ap.add_argument("--drop-scale", type=float, default=1.0,
                help="multiply every dropout rate (e.g. 0.5 if a small model under-fits)")
ap.add_argument("--resume", action="store_true", help="continue an interrupted run")
ap.add_argument("--export-only", action="store_true",
                help="skip training: load best.weights.h5, compare with v12.4, export TFLite")
ap.add_argument("--quantize", action="store_true",
                help="after the normal export, also make fp16 and int8-weight TFLite files and compare them")
args = ap.parse_args()
cfg = VARIANTS[args.variant]

OUT = f"{BASE}/models/face_emotion_light_{args.variant}"
TFLITE_OUT = f"{BASE}/convert/output/emotion_model_light_{args.variant}.tflite"
BEST = f"{OUT}/best.weights.h5"
LAST = f"{OUT}/last.weights.h5"
STATE = f"{OUT}/state.json"
os.makedirs(OUT, exist_ok=True)
os.makedirs(os.path.dirname(TFLITE_OUT), exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

IMG, NL, RAW, ENG = ft.IMG_SIZE, ft.NUM_LANDMARKS, ft.RAW_LANDMARK_DIM, ft.ENGINEERED_DIM


# ============================================
# MODEL (v12.2 architecture family, configurable width)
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


def build_light(ch, mlp, fuse, use_image, drop_scale=1.0):
    """Returns (train_model: inputs -> p7, deploy_model: inputs -> p4). Always 3 inputs."""
    ds = drop_scale
    img_input = layers.Input(shape=(IMG, IMG, 1), name="image")
    lm_input = layers.Input(shape=(RAW,), name='landmarks')
    eng_input = layers.Input(shape=(ENG,), name='engineered')

    if use_image:
        xi = layers.Conv2D(ch[0], 3, padding='same', use_bias=False)(img_input)
        xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
        xi = residual_conv_block(xi, ch[1], drop=0.10 * ds)
        xi = residual_conv_block(xi, ch[2], stride=2, drop=0.15 * ds)
        xi = residual_conv_block(xi, ch[3], stride=2, drop=0.20 * ds)
        xi = residual_conv_block(xi, ch[4], stride=2, drop=0.25 * ds)
        xi = layers.GlobalAveragePooling2D()(xi)
        xi = layers.Dense(fuse, use_bias=False)(xi)
        xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
        xi = layers.Dropout(0.4 * ds)(xi)
    else:
        # image input is kept (so the app still feeds 3 inputs) but multiplied by 0: it costs nothing
        xi = layers.Lambda(lambda t: 0.0 * tf.reduce_mean(t, axis=[1, 2, 3])[:, None],
                           output_shape=(1,), name='image_unused')(img_input)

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
    for u, dr in zip(mlp, MLP_DROPS):
        xl = residual_mlp_block(xl, u, drop=dr * ds)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(fuse, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    feat = layers.Dropout(0.4 * ds)(combined)

    inputs = [img_input, lm_input, eng_input]
    p7 = layers.Dense(7, activation='softmax', name='head7')(feat)
    p4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                      kernel_initializer=keras.initializers.Constant(ft.G_NP))(p7)
    return (models.Model(inputs, p7, name=f'light_{args.variant}_p7'),
            models.Model(inputs, p4, name=f'light_{args.variant}_p4'))


# ============================================
# TRAINING HELPERS
# ============================================
class WarmupCosine(keras.optimizers.schedules.LearningRateSchedule):
    """v12.2 schedule. `offset` lets a resumed run continue from the right point."""
    def __init__(self, base_lr, warmup, total, min_lr=1e-5, offset=0):
        super().__init__()
        self.base_lr, self.warmup = float(base_lr), float(warmup)
        self.total, self.min_lr, self.offset = float(total), float(min_lr), float(offset)

    def __call__(self, step):
        step = tf.cast(step, tf.float32) + self.offset
        warmup = tf.cast(self.warmup, tf.float32)
        total = tf.cast(self.total, tf.float32)
        warmup_lr = self.base_lr * (step / warmup)
        progress = tf.clip_by_value((step - warmup) / (total - warmup), 0.0, 1.0)
        cosine_lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + tf.cos(np.pi * progress))
        return tf.where(step < warmup, warmup_lr, cosine_lr)

    def get_config(self):
        return {"base_lr": self.base_lr, "warmup": self.warmup, "total": self.total,
                "min_lr": self.min_lr, "offset": self.offset}


class LogLR(callbacks.Callback):
    """Shows learning_rate on the end-of-epoch line (the schedule changes it every step)."""
    def __init__(self, schedule):
        super().__init__()
        self.schedule = schedule

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["learning_rate"] = float(keras.ops.convert_to_numpy(
                self.schedule(self.model.optimizer.iterations)))


class BestAndLast(callbacks.Callback):
    """ModelCheckpoint-style messages + best.weights.h5 + last.weights.h5 + state.json (for --resume)."""
    def __init__(self, first_epoch, best):
        super().__init__()
        self.first_epoch, self.best = first_epoch, best

    def on_epoch_end(self, epoch, logs=None):
        v = (logs or {}).get("val_acc4")
        if v is None:
            return
        ep = self.first_epoch + epoch + 1
        if self.best is None or v > self.best:
            prev = "None" if self.best is None else f"{self.best:.5f}"
            print(f"\nEpoch {ep}: val_acc4 improved from {prev} to {v:.5f}, saving model to {BEST}", flush=True)
            self.best = float(v)
            self.model.save_weights(BEST)
            print(f"Epoch {ep}: finished saving model to {BEST}", flush=True)
        else:
            print(f"\nEpoch {ep}: val_acc4 did not improve from {self.best:.5f}", flush=True)
        self.model.save_weights(LAST)
        json.dump({"epoch": ep, "best": self.best}, open(STATE, "w"))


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
    try:
        idx = [next(d['index'] for d in ins if k in d['name'].lower())
               for k in ('image', 'landmark', 'engineered')]
    except StopIteration:
        idx = [d['index'] for d in ins]
    out_idx = it.get_output_details()[0]['index']
    preds = []
    for i in range(n):
        it.set_tensor(idx[0], X[i:i + 1]); it.set_tensor(idx[1], L[i:i + 1])
        it.set_tensor(idx[2], E[i:i + 1]); it.invoke()
        preds.append(int(np.argmax(it.get_tensor(out_idx)[0])))
    for _ in range(10):
        it.invoke()
    t0 = time.perf_counter()
    for _ in range(time_runs):
        it.invoke()
    return np.array(preds), (time.perf_counter() - t0) / time_runs * 1000


def convert_quant(deploy, mode):
    """mode: 'fp16' (16-bit weights) or 'dynint8' (8-bit weights, float math). Inputs/outputs stay float32."""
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
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if mode == "fp16":
        conv.target_spec.supported_types = [tf.float16]
    return conv.convert()


def tflite_predict_all(blob, X, L, E):
    it = tf.lite.Interpreter(model_content=blob)
    it.allocate_tensors()
    ins = it.get_input_details()
    try:
        idx = [next(d['index'] for d in ins if k in d['name'].lower())
               for k in ('image', 'landmark', 'engineered')]
    except StopIteration:
        idx = [d['index'] for d in ins]
    out_idx = it.get_output_details()[0]['index']
    preds = np.empty(len(X), dtype=np.int32)
    for i in range(len(X)):
        it.set_tensor(idx[0], X[i:i + 1]); it.set_tensor(idx[1], L[i:i + 1])
        it.set_tensor(idx[2], E[i:i + 1]); it.invoke()
        preds[i] = int(np.argmax(it.get_tensor(out_idx)[0]))
    return preds


def load_reference():
    """v12.4 as a REFERENCE for the comparison table only (never used for training)."""
    try:
        r_train, r_deploy = ft.build_all(load_base=False)
        for cand in (REF_CKPT, REF_FULL):
            if not os.path.exists(cand):
                continue
            try:
                if cand.endswith(".weights.h5"):
                    r_train.load_weights(cand)
                else:
                    r_deploy.load_weights(cand)
                print(f"  reference v12.4 loaded from {os.path.basename(cand)}")
                return r_deploy
            except Exception as e:
                print(f"  reference load failed ({os.path.basename(cand)}): {e}")
    except Exception as e:
        print(f"  reference model could not be built: {e}")
    print("  (no v12.4 reference available - the comparison table will show the new model only)")
    return None


# ============================================
# MAIN
# ============================================
print("=" * 60)
print(f"LIGHT EMOTION MODEL  variant={args.variant}  {cfg}")
print("=" * 60)

train_model, deploy_model = build_light(cfg["ch"], cfg["mlp"], cfg["fuse"], cfg["use_image"], args.drop_scale)
print(f"params: {deploy_model.count_params():,}")

print("\nLoading data (FER2025 v13 balanced)")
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
ft.sanity_check_features(L_train, E_train)

if not args.export_only:
    y_train_cat = keras.utils.to_categorical(y_train, 7).astype(np.float32)
    y_val_cat = keras.utils.to_categorical(y_val, 7).astype(np.float32)
    w_train = ft.CLASS_W4[ft.GROUP_MAP[y_train]]
    train_ds = ft.make_train_ds(X_train, L_train, E_train, y_train_cat, w_train)
    val_ds = ft.make_val_ds(X_val, L_val, E_val, y_val_cat)
    steps = len(X_train) // ft.BATCH_SIZE

    done, best_val = 0, None
    if args.resume:
        if not (os.path.exists(LAST) and os.path.exists(STATE)):
            raise SystemExit(f"--resume needs {LAST} and {STATE} (from an earlier run of this variant)")
        st = json.load(open(STATE))
        done, best_val = int(st["epoch"]), st.get("best")
        train_model.load_weights(LAST)
        print(f"\nRESUMED after epoch {done} (best val_acc4 so far {best_val})")
        print("  (Adam's momentum restarts; the learning-rate schedule continues from the same point)")
    elif os.path.exists(STATE):
        raise SystemExit(f"{STATE} exists - a run of this variant already started. "
                         "Use --resume to continue it, or delete the folder to start over.")

    total_steps = args.epochs * steps
    warmup_steps = max(1, min(WARMUP_EPOCHS * steps, total_steps // 2))
    lr = WarmupCosine(BASE_LR, warmup_steps, total_steps, MIN_LR, offset=done * steps)
    train_model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=lr, weight_decay=WEIGHT_DECAY),
        loss=ft.grouped_loss, metrics=[ft.acc4])

    print("\n" + "=" * 60)
    print(f"TRAINING  epochs {done + 1}..{args.epochs}  lr {BASE_LR} (warm-up {WARMUP_EPOCHS} ep, cosine -> {MIN_LR})"
          f"  steps/epoch {steps}  batch {ft.BATCH_SIZE}")
    print("=" * 60)
    if args.epochs - done > 0:
        train_model.fit(
            train_ds, validation_data=val_ds, epochs=args.epochs - done,
            callbacks=[LogLR(lr), BestAndLast(done, best_val),
                       callbacks.EarlyStopping(monitor="val_acc4", mode="max", patience=PATIENCE, verbose=1)],
            verbose=1)
    else:
        print("Nothing left to train for this --epochs value.")

if not os.path.exists(BEST):
    raise SystemExit(f"No saved weights found: {BEST}")
train_model.load_weights(BEST)
print("\nLoaded best weights")

# ---- evaluate the new model, then compare with the v12.4 reference ----
y4_test = ft.GROUP_MAP[y_test]
n_p4 = predict4(deploy_model, X_test, L_test, E_test)
n_acc = float((n_p4.argmax(1) == y4_test).mean())
Xd, Ld, Ed = make_degraded(X_test, L_test)
n_acc_d = float((predict4(deploy_model, Xd, Ld, Ed).argmax(1) == y4_test).mean())
n_neg = float((n_p4.argmax(1)[y4_test == 1] == 1).mean())
ft.evaluate(deploy_model, X_test, L_test, E_test, y_test, f"NEW light {args.variant} - FER test")
deploy_model.save(f"{OUT}/emotion_light_{args.variant}.keras")

print("\nLoading the v12.4 reference (comparison only)")
ref = load_reference()

print("\n" + "=" * 60); print("EXPORT TFLite"); print("=" * 60)
n_chk = min(300, len(X_test))
blob = to_tflite(deploy_model, TFLITE_OUT)
tfl, n_ms = tflite_run(blob, X_test, L_test, E_test, n_chk)
n_match = float((tfl == n_p4.argmax(1)[:n_chk]).mean())

res = dict(variant=args.variant, params=int(deploy_model.count_params()),
           fer=n_acc, negative=n_neg, degraded=n_acc_d,
           tflite_mb=len(blob) / 1e6, tflite_match_keras=n_match, ms_pc=n_ms)

r_acc = r_neg = r_acc_d = r_ms = None
if ref is not None:
    r_p4 = predict4(ref, X_test, L_test, E_test)
    r_acc = float((r_p4.argmax(1) == y4_test).mean())
    r_neg = float((r_p4.argmax(1)[y4_test == 1] == 1).mean())
    r_acc_d = float((predict4(ref, Xd, Ld, Ed).argmax(1) == y4_test).mean())
    r_blob = to_tflite(ref, os.path.join(OUT, "reference_tmp.tflite"))
    _, r_ms = tflite_run(r_blob, X_test, L_test, E_test, 5)
    os.remove(os.path.join(OUT, "reference_tmp.tflite"))
    res.update(ref_fer=r_acc, ref_negative=r_neg, ref_degraded=r_acc_d, ref_ms_pc=r_ms,
               ref_params=int(ref.count_params()))
json.dump(res, open(f"{OUT}/results.json", "w"), indent=2)

print("\n" + "=" * 60)
print("COMPARISON  (single pass, what the app uses)")
print("=" * 60)
if ref is not None:
    print(f"  {'':<26}{'v12.4 (reference)':>18}{'new ' + args.variant:>14}")
    print(f"  {'parameters':<26}{ref.count_params():>18,}{deploy_model.count_params():>14,}")
    print(f"  {'FER test accuracy':<26}{r_acc * 100:>17.2f}%{n_acc * 100:>13.2f}%")
    print(f"  {'Negative accuracy':<26}{r_neg * 100:>17.2f}%{n_neg * 100:>13.2f}%")
    print(f"  {'degraded test (far/blurry)':<26}{r_acc_d * 100:>17.2f}%{n_acc_d * 100:>13.2f}%")
    print(f"  {'speed on this PC (ms)':<26}{r_ms:>18.2f}{n_ms:>14.2f}   ({r_ms / n_ms:.1f}x faster)")
    d1, d2 = (n_acc - r_acc) * 100, (n_acc_d - r_acc_d) * 100
    print(f"\n  FER {d1:+.2f} pts, degraded {d2:+.2f} pts, Negative {(n_neg - r_neg) * 100:+.2f} pts vs v12.4  ->  "
          f"{'WITHIN 1 point' if d1 >= -1.0 and d2 >= -1.0 else 'MORE than 1 point below v12.4'}")
else:
    print(f"  new {args.variant}: params {deploy_model.count_params():,}  FER {n_acc * 100:.2f}%  "
          f"Negative {n_neg * 100:.2f}%  degraded {n_acc_d * 100:.2f}%  speed {n_ms:.2f} ms")
print(f"  TFLite: {len(blob) / 1e6:.2f} MB, matches Keras on {n_match * 100:.1f}% -> {TFLITE_OUT}")
print("\n" + ("OK: TFLite conversion correct" if n_match >= 0.98 else "CHECK: TFLite differs from Keras - paste this output"))


# ============================================
# OPTIONAL: quantized files (no retraining)
# ============================================
if args.quantize:
    print("\n" + "=" * 60)
    print(f"QUANTIZE new {args.variant}  (fp16 and int8 weights, tested on the full test set)")
    print("=" * 60)
    n_deg = min(4000, len(Xd))
    rows = []

    def add_row(label, blob_, path_=None):
        t0 = time.perf_counter()
        pred = tflite_predict_all(blob_, X_test, L_test, E_test)
        pred_d = tflite_predict_all(blob_, Xd[:n_deg], Ld[:n_deg], Ed[:n_deg])
        _, ms = tflite_run(blob_, X_test, L_test, E_test, 1)
        rows.append(dict(label=label, mb=len(blob_) / 1e6, ms=ms, path=path_,
                         fer=float((pred == y4_test).mean()),
                         neg=float((pred[y4_test == 1] == 1).mean()),
                         deg=float((pred_d == y4_test[:n_deg]).mean()),
                         pred=pred))
        print(f"  {label}: done in {time.perf_counter() - t0:.0f}s", flush=True)

    if ref is not None:
        add_row("v12.4 float32", r_blob)
    add_row(f"new {args.variant} float32", blob, TFLITE_OUT)
    new_f32 = rows[-1]
    for mode, name in (("fp16", "fp16"), ("dynint8", "int8")):
        qb = convert_quant(deploy_model, mode)
        qpath = TFLITE_OUT.replace(".tflite", f"_{mode}.tflite")
        with open(qpath, "wb") as f:
            f.write(qb)
        add_row(f"new {args.variant} {name}", qb, qpath)

    print("\n" + "=" * 60)
    print("QUANTIZATION COMPARISON  (single pass, same test faces)")
    print("=" * 60)
    print(f"  {'':<24}{'size MB':>9}{'ms (PC)':>9}{'FER':>9}{'Negative':>10}{'degraded':>10}{'= new f32':>11}")
    for r in rows:
        agree = float((r['pred'] == new_f32['pred']).mean()) * 100
        print(f"  {r['label']:<24}{r['mb']:>9.2f}{r['ms']:>9.2f}{r['fer'] * 100:>8.2f}%{r['neg'] * 100:>9.2f}%"
              f"{r['deg'] * 100:>9.2f}%{agree:>10.1f}%")
    print()
    for r in rows[-2:]:
        d_fer = (r['fer'] - new_f32['fer']) * 100
        d_deg = (r['deg'] - new_f32['deg']) * 100
        ok = d_fer >= -1.0 and d_deg >= -1.0
        print(f"  {r['label']:<24} FER {d_fer:+.2f} pts, degraded {d_deg:+.2f} pts vs the new float32 model  ->  "
              f"{'WITHIN 1 point' if ok else 'MORE than 1 point worse'}   ({r['mb'] / new_f32['mb'] * 100:.0f}% of its size)")
        print(f"  {'':<24} saved: {r['path']}")
    print("\nNote: 'ms (PC)' is desktop speed. fp16/int8 can be faster, equal or slower on your phone - test there.")