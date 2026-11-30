"""
compare_robustness.py
Compare v12.3 vs v12.4b on the FER test set at increasing degradation
(blur / low-res, pixel noise, landmark jitter) - a stand-in for far / blurry phone faces.
Both models get IDENTICAL degraded inputs (fixed seed); engineered features are
recomputed from the degraded landmarks.

NOTE: the degradation is the same family v12.4b trained on, so it is somewhat
favoured. The real judge is still the webcam / phone at distance.

Must sit in the same folder as fine_tune_v12_4.py.

Usage:
  python compare_robustness.py
  python compare_robustness.py --weights models/face_fer2025_hybrid_v12_4b/best.weights.h5
"""
import argparse
import os
import numpy as np
import cv2
import keras

import fine_tune_v12_4 as ft

parser = argparse.ArgumentParser()
parser.add_argument("--data", default=ft.DATA_PATH)
parser.add_argument("--base", default=ft.BASE_MODEL, help="v12.3 .keras (baseline)")
parser.add_argument("--weights", default=f"{ft.MODELS_PATH}/best.weights.h5", help="v12.4b checkpoint")
parser.add_argument("--n", type=int, default=0, help="use only the first N test samples (0 = all)")
args = parser.parse_args()

# (name, downscale size, landmark jitter std, pixel noise std)
SEVERITIES = [
    ("clean",     48, 0.000, 0.00),
    ("mild",      32, 0.002, 0.01),
    ("far",       24, 0.004, 0.02),
    ("very far",  16, 0.006, 0.03),
]

X = np.load(f"{args.data}/X_test.npy").astype(np.float32)
L = np.load(f"{args.data}/L_test.npy").astype(np.float32)
y7 = np.load(f"{args.data}/y_test.npy").astype(np.int32)
if args.n:
    X, L, y7 = X[:args.n], L[:args.n], y7[:args.n]
y4 = ft.GROUP_MAP[y7]


def degrade(size, jit, noise, seed=123):
    rng = np.random.default_rng(seed)
    Xd = X.copy()
    if size < 48:
        for i in range(len(Xd)):
            small = cv2.resize(Xd[i, :, :, 0], (size, size), interpolation=cv2.INTER_AREA)
            Xd[i, :, :, 0] = cv2.resize(small, (48, 48), interpolation=cv2.INTER_LINEAR)
    if noise > 0:
        Xd = Xd + rng.normal(0, noise, Xd.shape).astype(np.float32)
    Xd = np.clip(Xd, 0.0, 1.0)
    Ld = L + rng.normal(0, jit, L.shape).astype(np.float32) if jit > 0 else L.copy()
    Ed = ft.engineered_features_numpy(Ld)
    return Xd, Ld, Ed


data = {name: degrade(size, jit, noise) for name, size, jit, noise in SEVERITIES}


def run(model):
    out = {}
    for name, (Xd, Ld, Ed) in data.items():
        p4 = model.predict([Xd, Ld, Ed], batch_size=256, verbose=0)
        pred = np.argmax(p4, axis=1)
        neg = y4 == 1
        out[name] = ((pred == y4).mean() * 100, (pred[neg] == 1).mean() * 100,
                     (pred[y4 == 3] == 3).mean() * 100)
    return out


print("Loading v12.3 baseline ...")
ft.BASE_MODEL = args.base
_, base_deploy = ft.build_all(load_base=True)       # grouped head reproduces v12.3 exactly
res_base = run(base_deploy)

keras.backend.clear_session()
print("Loading v12.4b checkpoint ...")
train_model, new_deploy = ft.build_all(load_base=False)
train_model.load_weights(args.weights)
res_new = run(new_deploy)

print(f"\n{'level':<10} | {'v12.3 all':>9} {'Neg':>6} {'Neu':>6} | {'v12.4b all':>10} {'Neg':>6} {'Neu':>6} | {'d Neg':>6}")
print("-" * 76)
for name, *_ in SEVERITIES:
    a, b = res_base[name], res_new[name]
    print(f"{name:<10} | {a[0]:>8.2f}% {a[1]:>5.1f}% {a[2]:>5.1f}% | {b[0]:>9.2f}% {b[1]:>5.1f}% {b[2]:>5.1f}% | {b[1]-a[1]:>+5.1f}")
print("\nd Neg = v12.4b minus v12.3 on Negative accuracy. Positive = v12.4b better.")