"""
eval_phone_like.py
Scores a sign model on the normal test set AND on phone-like degraded copies of it,
one factor at a time, so you can see WHAT hurts a model (small hands, shift/rotation,
jitter, low FPS) and how much.

Usage (baseline = your trained v5):
    python eval_phone_like.py --model models/hand_v5/sign_model_v5.h5
    python eval_phone_like.py --model models/hand_v6/v6a/v6a.keras
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import json
import numpy as np
import keras

from sign_models_v6 import load_labels  # also registers HandShapeNorm for loading
from sign_aug import degrade, PHONE_LIKE

BASE = os.path.expanduser("~/Signify/Signify_Model")
DATA_PATH = f"{BASE}/landmarks/merged"
LABELS_JSON = f"{BASE}/models/hand_v5/labels_v5.json"
REST_ID = 105
SEEDS = (100, 101, 102)

FACTORS = {
    "small hands  (scale 0.55-0.90)": dict(scale_range=(0.55, 0.90)),
    "shift + rotate (+-0.06, +-6deg)": dict(scale_range=(1.0, 1.0), shift=0.06, rot_deg=6.0),
    "jitter       (std 0.002-0.005)": dict(jitter_range=(0.002, 0.005)),
    "low FPS      (9-16 real frames)": dict(k_range=(9, 16)),
    "ALL = phone-like": PHONE_LIKE,
}


def _acc(model, X, y):
    pred = model.predict(X, batch_size=128, verbose=0).argmax(axis=1)
    return float((pred == y).mean()), pred


def run_eval(model, X_test, y_test, label_names=None, verbose=True):
    results = {}
    acc, _ = _acc(model, X_test, y_test)
    results["clean"] = acc

    phone_pred = None
    for name, kw in FACTORS.items():
        accs, preds = [], []
        for s in SEEDS:
            a, p = _acc(model, degrade(X_test, s, **kw), y_test)
            accs.append(a)
            preds.append(p)
        results[name] = float(np.mean(accs))
        if name.startswith("ALL"):
            phone_pred = np.concatenate(preds)

    # REST + weakest signs on the combined phone-like set
    y_rep = np.tile(y_test, len(SEEDS))
    rest_id = label_names.index("REST") if label_names and "REST" in label_names else REST_ID
    rest_mask = y_rep == rest_id
    if rest_mask.any():
        results["REST_phone_like"] = float((phone_pred[rest_mask] == rest_id).mean())
    per_class = []
    for c in np.unique(y_test):
        m = y_rep == c
        per_class.append((int(c), float((phone_pred[m] == c).mean()), int(m.sum() // len(SEEDS))))
    per_class.sort(key=lambda t: t[1])
    results["weakest_phone_like"] = [
        (label_names[c] if label_names and c < len(label_names) else str(c), round(a, 3), n)
        for c, a, n in per_class[:10]
    ]

    if verbose:
        print("\n" + "=" * 60)
        print("RESULTS  (accuracy on test set)")
        print("=" * 60)
        print(f"  {'clean (normal test set)':<36} {results['clean'] * 100:6.2f}%")
        for name in FACTORS:
            print(f"  {name:<36} {results[name] * 100:6.2f}%")
        if "REST_phone_like" in results:
            print(f"  {'REST accuracy (phone-like)':<36} {results['REST_phone_like'] * 100:6.2f}%")
        print("\n  Weakest 10 signs on phone-like data:")
        for n, a, c in results["weakest_phone_like"]:
            print(f"    {n:<22} {a * 100:5.1f}%  ({c} samples)")
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".h5 or .keras model")
    ap.add_argument("--data", default=DATA_PATH)
    args = ap.parse_args()

    X_test = np.load(f"{args.data}/X_test.npy").astype(np.float32)
    y_test = np.load(f"{args.data}/y_test.npy")
    labels = load_labels(args.data, LABELS_JSON)
    print(f"Test set: {X_test.shape}, classes: {len(np.unique(y_test))}")

    model = keras.models.load_model(args.model, compile=False, safe_mode=False)
    print(f"Loaded {args.model}  ({model.count_params():,} params)")
    run_eval(model, X_test, y_test, labels)


if __name__ == "__main__":
    main()