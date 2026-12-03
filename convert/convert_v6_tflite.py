"""
convert_v6_tflite.py
Rebuilds a trained variant with unroll=True (no TensorList ops), loads the trained weights,
converts with pure TFLITE_BUILTINS, checks it against Keras, and times it on this PC.

    python convert_v6_tflite.py --variant v6a
Output: models/hand_v6/<variant>/sign_model_<variant>.tflite

Same input [1,30,252] and 106-class output as v5, so the app only needs the new file:
copy it to  signify/assets/models/sign_model.tflite   (labels.json stays the same).
The desktop speed numbers are only useful to compare variants with each other.
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import time
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from sign_models_v6 import VARIANTS, build_model, NUM_FRAMES, NUM_FEATURES

BASE = os.path.expanduser("~/Signify/Signify_Model")
DATA_PATH = f"{BASE}/landmarks/merged"
OUT_ROOT = f"{BASE}/models/hand_v6"
N_CHECK = 200

ap = argparse.ArgumentParser()
ap.add_argument("--variant", required=True, choices=list(VARIANTS))
args = ap.parse_args()
OUT = f"{OUT_ROOT}/{args.variant}"
W_PATH = f"{OUT}/best.weights.h5"
TFLITE_PATH = f"{OUT}/sign_model_{args.variant}.tflite"

print("=" * 60)
print(f"CONVERT {args.variant} -> TFLite")
print("=" * 60)

ref = build_model(args.variant, unroll=False)
ref.load_weights(W_PATH)
model = build_model(args.variant, unroll=True)
model.load_weights(W_PATH)
print(f"weights loaded from {W_PATH}")

X_test = np.load(f"{DATA_PATH}/X_test.npy").astype(np.float32)
y_test = np.load(f"{DATA_PATH}/y_test.npy")
N = min(N_CHECK, len(X_test))
ref_pred = ref.predict(X_test[:N], verbose=0).argmax(axis=1)
unr_pred = model.predict(X_test[:N], verbose=0).argmax(axis=1)
print(f"Keras acc (first {N}): {(ref_pred == y_test[:N]).mean() * 100:.2f}%   "
      f"unrolled vs normal match: {(ref_pred == unr_pred).mean() * 100:.2f}%")


@tf.function
def serve(x):
    return model(x, training=False)


concrete = serve.get_concrete_function(
    tf.TensorSpec([1, NUM_FRAMES, NUM_FEATURES], tf.float32, name="input"))
frozen = convert_variables_to_constants_v2(concrete)
converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_bytes = converter.convert()
with open(TFLITE_PATH, "wb") as f:
    f.write(tflite_bytes)
print(f"saved {TFLITE_PATH}  ({os.path.getsize(TFLITE_PATH) / 1024 / 1024:.2f} MB)")

interp = tf.lite.Interpreter(model_path=TFLITE_PATH)
ops = [op["op_name"] for op in interp._get_ops_details()]
flex = [o for o in ops if o.lower().startswith("flex")]
print(f"ops: {len(ops)}   flex ops: {len(flex)}  " + ("OK pure builtins" if not flex else f"PROBLEM {set(flex)}"))

interp.allocate_tensors()
in_idx = interp.get_input_details()[0]["index"]
out_idx = interp.get_output_details()[0]["index"]
tfl_pred = []
for i in range(N):
    interp.set_tensor(in_idx, X_test[i:i + 1])
    interp.invoke()
    tfl_pred.append(int(interp.get_tensor(out_idx)[0].argmax()))
tfl_pred = np.array(tfl_pred)
print(f"TFLite acc (first {N}): {(tfl_pred == y_test[:N]).mean() * 100:.2f}%   "
      f"match with Keras: {(tfl_pred == ref_pred).mean() * 100:.2f}%")

# desktop speed (relative comparison between variants only)
x1 = X_test[:1]
for _ in range(10):
    interp.set_tensor(in_idx, x1); interp.invoke()
t0 = time.perf_counter()
RUNS = 100
for _ in range(RUNS):
    interp.set_tensor(in_idx, x1); interp.invoke()
ms = (time.perf_counter() - t0) / RUNS * 1000
print(f"desktop speed: {ms:.2f} ms per prediction (compare variants with each other; phone is slower)")

ok = (not flex) and (tfl_pred == ref_pred).mean() >= 0.98
print("\nOK: conversion correct" if ok else "\nCHECK: paste this output")