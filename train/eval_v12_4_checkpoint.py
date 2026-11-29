"""
eval_v12_4_checkpoint.py
Evaluate a v12.4 checkpoint (default: best.weights.h5 from an interrupted run)
on the FER test set, then export a 4-output deploy model.

Run it from anywhere; it must sit in the same folder as fine_tune_v12_4.py.

Usage:
  python eval_v12_4_checkpoint.py
  python eval_v12_4_checkpoint.py --weights models/face_fer2025_hybrid_v12_4/best.weights.h5
"""
import os
import sys
import argparse
import numpy as np

import fine_tune_v12_4 as ft

parser = argparse.ArgumentParser()
parser.add_argument("--weights", default=f"{ft.MODELS_PATH}/best.weights.h5")
parser.add_argument("--data", default=ft.DATA_PATH)
args = parser.parse_args()

if not os.path.exists(args.weights):
    raise SystemExit(f"Weights not found: {args.weights}")

print("Building v12.4 architecture (no v12.3 load) ...")
train_model, deploy_model = ft.build_all(load_base=False)
train_model.load_weights(args.weights)
print(f"Loaded {args.weights}")

X = np.load(f"{args.data}/X_test.npy").astype(np.float32)
L = np.load(f"{args.data}/L_test.npy").astype(np.float32)
E = np.load(f"{args.data}/E_test.npy").astype(np.float32)
y = np.load(f"{args.data}/y_test.npy").astype(np.int32)

ft.evaluate(deploy_model, X, L, E, y, "v12.4 checkpoint - FER test (single pass)")

print("\nReference, v12.3 single-pass: overall 86.27% | Negative ~81% | Neutral ~86%")

out = os.path.join(os.path.dirname(args.weights) or ".", "emotion_v12_4.keras")
deploy_model.save(out)
print(f"\nSaved deploy model: {out}  (4 outputs, same 3 inputs as v12.3)")