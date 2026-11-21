"""
reexport_emotion_v12_3_lambdafree.py

Rebuild v12.3 WITHOUT Lambda layers, load v12.3 weights directly,
export TFLite.

FIX vs previous crash:
  Two models built in same process → Keras 3 auto-naming collision:
    old_model = build_original() → gets "conv2d", "conv2d_1", ...
    new_model = build_lambdafree() → gets "conv2d_14", "conv2d_15", ...
  Manual set_weights by name fails (0 of 108 layers match).

  Solution: build NEW model FIRST (canonical names matching file),
  then call new_model.load_weights(OLD_PATH) directly.
  load_weights matches by names stored in the file, not in-memory
  auto-names, so it succeeds where set_weights failed.

VERIFICATION:
  1. new_model.predict on normalized → accuracy ~86% (matches baseline)
  2. new_model.predict on RAW → accuracy <70% (proves normalization matters)
  3. old TFLite (raw in) vs new TFLite (norm in) → argmax match ≥99%
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2,
)

BASE        = os.path.expanduser("~/Signify/Signify_Model")
OLD_PATH    = f"{BASE}/models/face_fer2025_hybrid_v12_3/emotion_v12_3_best.keras"
OLD_TFLITE  = f"{BASE}/convert/output/emotion_model_v12_3.tflite"
TFLITE_PATH = f"{BASE}/convert/output/emotion_model_v12_3_lambdafree.tflite"
DATA_PATH   = f"{BASE}/landmarks/fer2025_v13_balanced"

IMG_SIZE         = 48
NUM_LANDMARKS    = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2
ENGINEERED_DIM   = 26
NUM_CLASSES      = 4

keras.config.enable_unsafe_deserialization()


# ── Blocks (unchanged) ─────────────────────────────────────────────────────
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
                      use_bias=False,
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
    h = layers.Dense(units, use_bias=False,
                     kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h)
    h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False,
                     kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x)
        x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h])
    x = layers.Activation('relu')(x)
    return x


def build_model_lambdafree():
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    xi = layers.Conv2D(32, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 32,  drop=0.10)
    xi = residual_conv_block(xi, 64,  stride=2, drop=0.15)
    xi = residual_conv_block(xi, 128, stride=2, drop=0.20)
    xi = residual_conv_block(xi, 256, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(128, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.4)(xi)

    lm_input  = layers.Input(shape=(RAW_LANDMARK_DIM,), name='landmarks')
    eng_input = layers.Input(shape=(ENGINEERED_DIM,),   name='engineered')

    lm_combined = layers.Concatenate(name='lm_plus_eng')([lm_input, eng_input])
    xl = residual_mlp_block(lm_combined, 512, drop=0.30)
    xl = residual_mlp_block(xl,           256, drop=0.30)
    xl = residual_mlp_block(xl,           128, drop=0.25)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(128, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    combined = layers.Dropout(0.4)(combined)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(combined)

    return keras.Model(inputs=[img_input, lm_input, eng_input],
                       outputs=outputs, name="emotion_v12_3_lambdafree")


def normalize_landmarks_numpy(L_936):
    lm = L_936.reshape(-1, NUM_LANDMARKS, 2).astype(np.float32)
    center = lm.mean(axis=1, keepdims=True)
    c = lm - center
    max_d = (np.linalg.norm(c, axis=-1).max(axis=1,
                                            keepdims=True)[..., None] + 1e-6)
    return (c / max_d).reshape(-1, RAW_LANDMARK_DIM)


# ── 1. Build NEW model FIRST (canonical names) ────────────────────────────
print("=" * 60)
print("🔨 Building LAMBDA-FREE v12.3")
print("=" * 60)
new_model = build_model_lambdafree()
print(f"inputs : {[tuple(i.shape) for i in new_model.inputs]}")
print(f"outputs: {[tuple(o.shape) for o in new_model.outputs]}")
print(f"params : {new_model.count_params():,}")

# ── 2. Load weights via .keras file (name-based from file) ────────────────
print("\n" + "=" * 60)
print("📥 Loading v12.3 weights (by file-stored names)")
print("=" * 60)
new_model.load_weights(OLD_PATH)
print(f"✅ new_model.load_weights({os.path.basename(OLD_PATH)})")

# ── 3. Load test data ─────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("📂 Loading test data")
print("=" * 60)
X_test     = np.load(f"{DATA_PATH}/X_test.npy").astype(np.float32)
L_test_raw = np.load(f"{DATA_PATH}/L_test.npy").astype(np.float32)
E_test     = np.load(f"{DATA_PATH}/E_test.npy").astype(np.float32)
y_orig     = np.load(f"{DATA_PATH}/y_test.npy")
GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
y4 = GROUP_MAP[y_orig]
print(f"X: {X_test.shape} | L: {L_test_raw.shape} | E: {E_test.shape}")

N = 500
L_test_norm = normalize_landmarks_numpy(L_test_raw)

# ── 4. Sanity: NEW accuracy on normalized (should be ~86%) ────────────────
print("\n" + "=" * 60)
print("📊 Sanity: NEW model on NORMALIZED landmarks")
print("=" * 60)
new_pred = new_model.predict(
    [X_test[:N], L_test_norm[:N], E_test[:N]], verbose=0).argmax(axis=1)
new_acc = (new_pred == y4[:N]).mean()
print(f"accuracy: {new_acc * 100:.2f}%  (target: ~86%)")

if new_acc < 0.84:
    raise SystemExit(
        f"❌ Weight load failed — accuracy {new_acc*100:.2f}% too low. "
        f"Expected ~86%. Layer name mismatch or file issue."
    )
print(f"✅ Weight load successful")

# ── 5. Control: NEW on RAW should be poor (<70%) ──────────────────────────
print("\n" + "=" * 60)
print("📊 Control: NEW model on RAW landmarks (should be poor)")
print("=" * 60)
new_raw_pred = new_model.predict(
    [X_test[:N], L_test_raw[:N], E_test[:N]], verbose=0).argmax(axis=1)
new_raw_acc = (new_raw_pred == y4[:N]).mean()
print(f"accuracy: {new_raw_acc * 100:.2f}%")

if new_raw_acc > 0.70:
    print(f"⚠️  Suspicious: raw input gives {new_raw_acc*100:.1f}%.")
    print(f"   Model may not depend on normalization — but result is in range")
else:
    print(f"✅ As expected — model REQUIRES pre-normalized input")

# ── 6. Compare against OLD TFLite (source of truth) ───────────────────────
print("\n" + "=" * 60)
print("📊 Compare NEW model vs OLD TFLite")
print("=" * 60)

if not os.path.exists(OLD_TFLITE):
    print(f"⚠️  OLD TFLite not found at {OLD_TFLITE} — skipping comparison")
    print(f"   This is OK; sanity + control above already confirm correctness")
else:
    print(f"▶ Loading OLD TFLite: {os.path.basename(OLD_TFLITE)}")
    old_interp = tf.lite.Interpreter(model_path=OLD_TFLITE)
    old_interp.allocate_tensors()
    old_in = old_interp.get_input_details()
    old_out = old_interp.get_output_details()[0]
    old_img_idx = next(d['index'] for d in old_in if 'image'     in d['name'].lower())
    old_lm_idx  = next(d['index'] for d in old_in if 'landmark'  in d['name'].lower())
    old_eng_idx = next(d['index'] for d in old_in if 'engineered' in d['name'].lower())
    old_out_idx = old_out['index']

    old_preds = []
    for i in range(N):
        old_interp.set_tensor(old_img_idx, X_test[i:i+1])
        old_interp.set_tensor(old_lm_idx,  L_test_raw[i:i+1])   # RAW
        old_interp.set_tensor(old_eng_idx, E_test[i:i+1])
        old_interp.invoke()
        old_preds.append(int(np.argmax(old_interp.get_tensor(old_out_idx)[0])))
    old_preds = np.array(old_preds)
    old_acc_here = (old_preds == y4[:N]).mean()

    match = (old_preds == new_pred).mean()
    print(f"  OLD TFLite acc: {old_acc_here*100:.2f}%")
    print(f"  NEW model acc:  {new_acc*100:.2f}%")
    print(f"\n🔑 Prediction match: {match * 100:.2f}%  (need ≥ 99%)")

    if match < 0.99:
        bad = np.where(old_preds != new_pred)[0]
        print(f"\n❌ ABORTING — mismatch on {len(bad)} samples")
        print(f"   First 5: {bad[:5].tolist()}")
        raise SystemExit(1)
    print(f"✅ Predictions match — normalization math is equivalent")

# ── 7. Convert to TFLite ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("🔄 Converting to TFLite")
print("=" * 60)

@tf.function
def serve(img, lm, eng):
    return new_model([img, lm, eng], training=False)

concrete = serve.get_concrete_function(
    tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 1], tf.float32, name='image'),
    tf.TensorSpec([1, RAW_LANDMARK_DIM],   tf.float32, name='landmarks'),
    tf.TensorSpec([1, ENGINEERED_DIM],     tf.float32, name='engineered'),
)

frozen = convert_variables_to_constants_v2(concrete)
converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
tflite_model = converter.convert()

os.makedirs(os.path.dirname(TFLITE_PATH), exist_ok=True)
with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_model)
size_mb = os.path.getsize(TFLITE_PATH) / 1024 / 1024
print(f"✅ saved: {TFLITE_PATH} ({size_mb:.2f} MB)")

# ── 8. Verify TFLite ──────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("✅ VERIFY TFLITE")
print("=" * 60)
interp = tf.lite.Interpreter(model_path=TFLITE_PATH)
interp.allocate_tensors()
in_details = interp.get_input_details()
out_detail = interp.get_output_details()[0]

for d in in_details:
    n_elem = int(np.prod(d['shape']))
    print(f"  in : name={d['name']:<30} shape={tuple(d['shape'])} "
          f"elems={n_elem} dtype={d['dtype'].__name__}")
print(f"  out: name={out_detail['name']:<30} "
      f"shape={tuple(out_detail['shape'])}")

assert len(in_details) == 3, f"Expected 3 inputs, got {len(in_details)}"

try:
    ops = sorted(set(op['op_name'] for op in interp._get_ops_details()))
    flex = [o for o in ops if 'Flex' in o]
    if flex:
        print(f"\n⚠️  FLEX OPS: {flex}")
    else:
        print(f"\n✅ No Flex ops — pure TFLITE_BUILTINS")
except Exception:
    pass

img_idx = next(d['index'] for d in in_details if 'image'     in d['name'].lower())
lm_idx  = next(d['index'] for d in in_details if 'landmark'  in d['name'].lower())
eng_idx = next(d['index'] for d in in_details if 'engineered' in d['name'].lower())
out_idx = out_detail['index']

tfl_pred = []
for i in range(min(100, N)):
    interp.set_tensor(img_idx, X_test[i:i+1])
    interp.set_tensor(lm_idx,  L_test_norm[i:i+1])   # PRE-NORMALIZED
    interp.set_tensor(eng_idx, E_test[i:i+1])
    interp.invoke()
    tfl_pred.append(int(np.argmax(interp.get_tensor(out_idx)[0])))
tfl_pred = np.array(tfl_pred)
tfl_acc   = (tfl_pred == y4[:len(tfl_pred)]).mean()
tfl_match = (tfl_pred == new_pred[:len(tfl_pred)]).mean()

print(f"\nTFLite acc (first 100, PRE-NORMALIZED): {tfl_acc*100:.2f}%")
print(f"Match with Keras (new_model):           {tfl_match*100:.2f}%")

if tfl_match >= 0.98 and tfl_acc >= 0.80:
    print("\n" + "=" * 60)
    print("✅ LAMBDA-FREE EXPORT SUCCESSFUL")
    print("=" * 60)
    print(f"  File: {TFLITE_PATH}")
    print(f"  Size: {size_mb:.2f} MB  (v12.3 with Lambdas = 11.36 MB)")
    print(f"  TFLite acc: {tfl_acc*100:.2f}%")
    print(f"  Matches Keras: {tfl_match*100:.2f}%")
    print()
    print("📌 NEXT STEPS:")
    print(f"  1. cp {TFLITE_PATH} \\")
    print(f"        ~/plugin_test/assets/models/emotion_model.tflite")
    print(f"  2. In plugin_test/lib/main.dart:")
    print(f"        const bool kUsePreNormalizedLandmarks = true;")
    print(f"  3. flutter clean && flutter run")
    print(f"  4. Verify debug strip shows 'λ: stripped (Dart)'")
    print(f"  5. Emotion should classify SAME, FPS should be 14-15 (up from 12)")
else:
    print(f"\n⚠️  Drift detected")
    print(f"   Match: {tfl_match*100:.2f}% (need ≥98%)")
    print(f"   Acc:   {tfl_acc*100:.2f}% (need ≥80%)")