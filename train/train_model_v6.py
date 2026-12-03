"""
train_model_v6.py
Trains ONE variant on the merged landmark data, then scores it on the normal test set and
on phone-like degraded copies (see eval_phone_like.py).

    python train_model_v6.py --variant v5      # baseline, same recipe as before (no augmentation)
    python train_model_v6.py --variant v6a     # + phone-like augmentation
    python train_model_v6.py --variant v6b     # + hand-shape normalisation inside the model
    python train_model_v6.py --variant v6s     # small model (1 BiGRU) + augmentation
    python train_model_v6.py --variant v6sb    # small model + augmentation + normalisation

All variants use the SAME data, split and seed, so the numbers are comparable.
Output: models/hand_v6/<variant>/{best.weights.h5, <variant>.keras, results.json}
Your v5 files in models/hand_v5/ are never touched.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import json
import math
import numpy as np
import tensorflow as tf
import keras
from keras import callbacks
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

from sign_models_v6 import VARIANTS, build_model, NUM_CLASSES, load_labels
from sign_aug import augment_batch, phone_like
from eval_phone_like import run_eval

# ============================================
# CONFIG
# ============================================
BASE = os.path.expanduser("~/Signify/Signify_Model")
DATA_PATH = f"{BASE}/landmarks/merged"
LABELS_JSON = f"{BASE}/models/hand_v5/labels_v5.json"
OUT_ROOT = f"{BASE}/models/hand_v6"

BATCH_SIZE = 32
EPOCHS = 250
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.12
SEED = 42

ap = argparse.ArgumentParser()
ap.add_argument("--variant", default="v6a", choices=list(VARIANTS))
ap.add_argument("--epochs", type=int, default=EPOCHS)
args = ap.parse_args()
cfg = VARIANTS[args.variant]
OUT = f"{OUT_ROOT}/{args.variant}"
os.makedirs(OUT, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)
keras.utils.set_random_seed(SEED)

# ============================================
# DATA
# ============================================
print("=" * 60)
print(f"VARIANT {args.variant}: {cfg}")
print("=" * 60)
X_all = np.load(f"{DATA_PATH}/X_train.npy").astype(np.float32)
y_all = np.load(f"{DATA_PATH}/y_train.npy").astype(np.int32)
X_test = np.load(f"{DATA_PATH}/X_test.npy").astype(np.float32)
y_test = np.load(f"{DATA_PATH}/y_test.npy").astype(np.int32)
print(f"train {X_all.shape}  test {X_test.shape}  classes {len(np.unique(y_all))}")
print(f"per-class samples: min {np.bincount(y_all).min()}  max {np.bincount(y_all).max()}")
assert X_all.shape[1:] == (30, 252), "unexpected data layout"
assert len(np.unique(y_all)) == NUM_CLASSES, "expected 106 classes in train"

labels = load_labels(DATA_PATH, LABELS_JSON)
if labels is not None:
    if len(labels) != NUM_CLASSES:
        raise SystemExit(f"STOP: master_labels.json has {len(labels)} labels but the model is built for "
                         f"{NUM_CLASSES}. Tell me and I will change the model size.")
    if "REST" not in labels:
        print("WARNING: no REST label found in the labels file")

# layout sanity check: velocities must equal pos[t] - pos[t-1], velocities[0] = 0
pos, vel = X_all[:, :, :126], X_all[:, :, 126:]
err_first = float(np.abs(vel[:, 0]).max())
err_diff = float(np.abs(vel[:, 1:] - (pos[:, 1:] - pos[:, :-1])).max())
print(f"layout check: |vel[0]| max = {err_first:.2e}, |vel - diff(pos)| max = {err_diff:.2e}")
if err_first > 1e-5 or err_diff > 1e-4:
    print("WARNING: velocities do not match diff(positions). Augmentation recomputes velocities"
          " this way, so tell me before trusting the results.")

# split BEFORE augmentation (v5 augmented first, so copies of one clip leaked into validation)
idx = np.arange(len(X_all))
n_val = max(int(len(idx) * VAL_FRACTION), NUM_CLASSES)   # stratify needs >= 1 val sample per class
tr_idx, va_idx = train_test_split(idx, test_size=n_val, stratify=y_all, random_state=SEED)
X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_va, y_va = X_all[va_idx], y_all[va_idx]
# validation = clean + phone-like copy, so early stopping also rewards phone robustness
X_val = np.concatenate([X_va, phone_like(X_va, seed=1)])
y_val = np.concatenate([y_va, y_va])
print(f"fit {len(X_tr)}  val {len(X_val)} (clean + phone-like)")

cw = class_weight.compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y_tr)
cw = cw.astype(np.float32)
print(f"class weights: {cw.min():.2f} - {cw.max():.2f}")


class Batches(keras.utils.PyDataset):
    def __init__(self, X, y, augment, seed, **kw):
        super().__init__(**kw)
        self.X, self.y, self.augment = X, y, augment
        self.rng = np.random.default_rng(seed)
        self.order = np.arange(len(X))
        self.rng.shuffle(self.order)

    def __len__(self):
        return math.ceil(len(self.X) / BATCH_SIZE)

    def __getitem__(self, i):
        ids = self.order[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
        xb, yb = self.X[ids], self.y[ids]
        if self.augment:
            xb = augment_batch(xb, self.rng)
        return xb, yb, cw[yb]

    def on_epoch_end(self):
        self.rng.shuffle(self.order)


train_seq = Batches(X_tr, y_tr, augment=cfg["augment"], seed=SEED)

# ============================================
# MODEL
# ============================================
model = build_model(args.variant, unroll=False)
model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print(f"params: {model.count_params():,}")

cbs = [
    callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=30,
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8,
                                min_lr=1e-6, verbose=1),
    callbacks.ModelCheckpoint(f"{OUT}/best.weights.h5", monitor="val_accuracy", mode="max",
                              save_best_only=True, save_weights_only=True, verbose=0),
]

# ============================================
# TRAIN
# ============================================
print("\n" + "=" * 60)
print(f"TRAINING {args.variant}")
print("=" * 60)
model.fit(train_seq, validation_data=(X_val, y_val), epochs=args.epochs,
          callbacks=cbs, verbose=2)

# ============================================
# EVALUATE + SAVE
# ============================================
results = run_eval(model, X_test, y_test, labels)
results["variant"] = args.variant
results["params"] = int(model.count_params())

model.save(f"{OUT}/{args.variant}.keras")
with open(f"{OUT}/results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved: {OUT}/{args.variant}.keras  (+ best.weights.h5, results.json)")
print("Next: run the other variants, then compare the RESULTS blocks.")