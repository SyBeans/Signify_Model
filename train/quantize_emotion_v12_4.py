"""
quantize_emotion_v12_4.py
Option A: make the SAME v12.4 emotion model smaller by quantizing its weights - no retraining.

Builds three TFLite files from your trained v12.4 weights and compares them on your test data:
  float32  : reference (what you use now, only converted in memory, never saved)
  fp16     : weights stored as 16-bit floats   (about 2x smaller)
  dynint8  : weights stored as 8-bit integers  (about 4x smaller), math still in float
Inputs and outputs stay float32 with the same names and order, so the Flutter app does not
change - only the .tflite file.

Put this file in the SAME folder as fine_tune_v12_4.py, then:
    python quantize_emotion_v12_4.py

Output (new files; your existing emotion_model_v12_4.tflite is not touched):
    convert/output/emotion_model_v12_4_fp16.tflite
    convert/output/emotion_model_v12_4_dynint8.tflite
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import sys
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

BASE = os.path.expanduser("~/Signify/Signify_Model")
HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(BASE, "train"), BASE):
    if d not in sys.path:
        sys.path.insert(0, d)
try:
    import fine_tune_v12_4 as ft          # data path, features, group map (no training on import)
except ImportError:
    raise SystemExit("Put quantize_emotion_v12_4.py in the same folder as fine_tune_v12_4.py")

TEACHER_CKPT = f"{BASE}/models/face_fer2025_hybrid_v12_4b/best.weights.h5"
TEACHER_FULL = f"{BASE}/models/face_fer2025_hybrid_v12_4b/emotion_v12_4.keras"
OUT_DIR = f"{BASE}/convert/output"
os.makedirs(OUT_DIR, exist_ok=True)

IMG, RAW, ENG = ft.IMG_SIZE, ft.RAW_LANDMARK_DIM, ft.ENGINEERED_DIM
N_DEGRADED = 4000          # degraded-set size (the FER test set is used in full)


def load_teacher_deploy():
    t_train, t_deploy = ft.build_all(load_base=False)
    for cand in (TEACHER_CKPT, TEACHER_FULL):
        if not os.path.exists(cand):
            print(f"  missing: {cand}"); continue
        try:
            if cand.endswith(".weights.h5"):
                t_train.load_weights(cand)
            else:
                t_deploy.load_weights(cand)
            print(f"  v12.4 weights loaded from {os.path.basename(cand)}")
            return t_deploy
        except Exception as e:
            print(f"  load failed ({os.path.basename(cand)}): {e}")
    raise SystemExit("Could not load the v12.4 weights")


def make_degraded(X, L, seed=7):
    """Same phone-like copy as train_emotion_small.py: low-res face, pixel noise, landmark jitter."""
    rng = np.random.default_rng(seed)
    small = tf.image.resize(tf.constant(X), [28, 28], method='bilinear', antialias=True)
    Xd = tf.image.resize(small, [IMG, IMG], method='bilinear').numpy()
    Xd = np.clip(Xd + rng.normal(0, 0.02, Xd.shape), 0, 1).astype(np.float32)
    Ld = (L + rng.normal(0, 0.003, L.shape)).astype(np.float32)
    return Xd, Ld, ft.engineered_features_numpy(Ld)


def convert(deploy, mode):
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
    if mode == "fp16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif mode == "dynint8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
    return conv.convert()


class Runner:
    def __init__(self, blob):
        self.it = tf.lite.Interpreter(model_content=blob)
        self.it.allocate_tensors()
        ins = self.it.get_input_details()
        names = [d['name'].lower() for d in ins]
        try:
            self.idx = [next(d['index'] for d in ins if k in d['name'].lower())
                        for k in ('image', 'landmark', 'engineered')]
        except StopIteration:
            self.idx = [d['index'] for d in ins]      # fall back to the saved order
        self.names = names
        self.out = self.it.get_output_details()[0]['index']

    def probs(self, X, L, E):
        out = np.empty((len(X), 4), dtype=np.float32)
        for i in range(len(X)):
            self.it.set_tensor(self.idx[0], X[i:i + 1])
            self.it.set_tensor(self.idx[1], L[i:i + 1])
            self.it.set_tensor(self.idx[2], E[i:i + 1])
            self.it.invoke()
            out[i] = self.it.get_tensor(self.out)[0]
        return out

    def ms(self, x, l, e, runs=100):
        for _ in range(10):
            self.probs(x, l, e)
        t0 = time.perf_counter()
        for _ in range(runs):
            self.probs(x, l, e)
        return (time.perf_counter() - t0) / runs * 1000


print("=" * 60)
print("QUANTIZE v12.4 (no retraining)")
print("=" * 60)
deploy = load_teacher_deploy()

D = ft.DATA_PATH
X = np.load(f"{D}/X_test.npy").astype(np.float32)
L = np.load(f"{D}/L_test.npy").astype(np.float32)
E = np.load(f"{D}/E_test.npy").astype(np.float32)
y4 = ft.GROUP_MAP[np.load(f"{D}/y_test.npy").astype(np.int32)]
Xd, Ld, Ed = make_degraded(X[:N_DEGRADED], L[:N_DEGRADED])
y4d = y4[:N_DEGRADED]
print(f"  FER test {len(X)} faces, degraded test {len(Xd)} faces")

k_p = deploy.predict([X, L, E], batch_size=256, verbose=0)
k_acc = float((k_p.argmax(1) == y4).mean())
print(f"  Keras float32: FER test {k_acc * 100:.2f}%")
if k_acc < 0.80:
    raise SystemExit("Accuracy too low - weights did not load correctly.")

rows = []
ref_pred = None
for mode, label in (("f32", "float32 (reference)"), ("fp16", "fp16 weights"), ("dynint8", "int8 weights")):
    print(f"\n--- {label}: converting and testing ---", flush=True)
    blob = convert(deploy, mode)
    path = None
    if mode != "f32":
        path = f"{OUT_DIR}/emotion_model_v12_4_{mode}.tflite"
        with open(path, "wb") as f:
            f.write(blob)
    r = Runner(blob)
    print(f"  input order: {r.names}")
    p = r.probs(X, L, E)
    pd_ = r.probs(Xd, Ld, Ed)
    pred = p.argmax(1)
    if ref_pred is None:
        ref_pred = pred
    rows.append(dict(
        mode=mode, label=label, mb=len(blob) / 1e6,
        ms=r.ms(X[:1], L[:1], E[:1]),
        fer=float((pred == y4).mean()),
        neg=float((pred[y4 == 1] == 1).mean()),
        deg=float((pd_.argmax(1) == y4d).mean()),
        agree=float((pred == ref_pred).mean()),
        path=path))

base = rows[0]
print("\n" + "=" * 60)
print("COMPARISON  (single pass, same test faces)")
print("=" * 60)
print(f"  {'':<20}{'size MB':>9}{'ms (PC)':>9}{'FER':>9}{'Negative':>10}{'degraded':>10}{'= float32':>11}")
for r in rows:
    print(f"  {r['label']:<20}{r['mb']:>9.2f}{r['ms']:>9.2f}{r['fer'] * 100:>8.2f}%{r['neg'] * 100:>9.2f}%"
          f"{r['deg'] * 100:>9.2f}%{r['agree'] * 100:>10.1f}%")
print()
for r in rows[1:]:
    d_fer = (r['fer'] - base['fer']) * 100
    d_deg = (r['deg'] - base['deg']) * 100
    d_neg = (r['neg'] - base['neg']) * 100
    ok = d_fer >= -1.0 and d_deg >= -1.0
    print(f"  {r['label']:<14} FER {d_fer:+.2f} pts, Negative {d_neg:+.2f} pts, degraded {d_deg:+.2f} pts"
          f"  -> {'WITHIN 1 point' if ok else 'MORE than 1 point worse'}   ({r['mb'] / base['mb'] * 100:.0f}% of the size)")
    print(f"  {'':<14} saved: {r['path']}")
json.dump(rows, open(f"{OUT_DIR}/emotion_v12_4_quantization_results.json", "w"), indent=2)
print("\nNote: 'ms (PC)' is desktop speed. int8/fp16 can be faster, equal or slower on your phone - test there.")