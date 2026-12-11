"""
export_mid_ft_170.py  (fixed)
Exports the final 1.70 Mid model to TFLite with Float16 optimization.

FIX: the saved model ends in a 7-class head (Dense(7), shape 96x7), not a 4-class one.
The 4 emotion outputs come from a fixed 7->4 grouping matrix, exactly like v12.4:
    Angry, Disgust, Fear, Sad -> Negative | Happy -> Positive | Surprise | Neutral
The weights are loaded into the 7-class model first, then the grouping layer is added.
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, regularizers
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

keras.config.enable_unsafe_deserialization()

BASE = os.path.expanduser("~/Signify/Signify_Model")
KERAS_PATH = f"{BASE}/models/face_fer2025_hybrid_v12_5_mid_ft_170/emotion_v12_5_mid_ft_170.keras"
TFLITE_PATH = f"{BASE}/convert/output/emotion_model_mid_170.tflite"
DATA_PATH = f"{BASE}/landmarks/fer2025_v13_balanced"

IMG_SIZE = 48
NUM_LANDMARKS = 468
RAW_LANDMARK_DIM = NUM_LANDMARKS * 2
ENGINEERED_DIM = 26

# 7 emotions (Angry, Disgust, Fear, Happy, Neutral, Sad, Surprise) -> 4 groups
GROUP_MAP = np.array([1, 1, 1, 0, 3, 1, 2], dtype=np.int32)
G_NP = np.zeros((7, 4), dtype=np.float32)
G_NP[np.arange(7), GROUP_MAP] = 1.0

# --- Build architecture to load weights (layer creation order must match training) ---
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

def residual_mlp_block(x, units, drop=0.2):
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h); h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x); x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h]); x = layers.Activation('relu')(x)
    return x

def build_model7():
    """Same network as the saved file: ends in the 7-class softmax head (96 -> 7)."""
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    xi = layers.Conv2D(24, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 24,  drop=0.10)
    xi = residual_conv_block(xi, 48,  stride=2, drop=0.15)
    xi = residual_conv_block(xi, 96,  stride=2, drop=0.20)
    xi = residual_conv_block(xi, 192, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(96, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.2)(xi)

    lm_input = layers.Input(shape=(RAW_LANDMARK_DIM,), name='landmarks')
    eng_input = layers.Input(shape=(ENGINEERED_DIM,), name='engineered')

    lm = layers.Reshape((NUM_LANDMARKS, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1, keepdims=True), output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6, output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(lambda i: i[0] / i[1], output_shape=(NUM_LANDMARKS, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((RAW_LANDMARK_DIM,), name='lm_flat')(normed)

    lm_combined = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])
    xl = residual_mlp_block(lm_combined, 384, drop=0.2)
    xl = residual_mlp_block(xl,           192, drop=0.2)
    xl = residual_mlp_block(xl,            96, drop=0.2)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(96, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    feat = layers.Dropout(0.2)(combined)

    out7 = layers.Dense(7, activation='softmax')(feat)       # unnamed on purpose: keeps the saved layer name (dense_19)
    return keras.Model(inputs=[img_input, lm_input, eng_input], outputs=out7)

print("Building architecture & loading 1.70 weights...")
if not os.path.exists(KERAS_PATH):
    raise FileNotFoundError(f"❌ Model not found: {KERAS_PATH}")

model7 = build_model7()
model7.load_weights(KERAS_PATH)

# add the fixed 7 -> 4 grouping layer (its weights are the constant matrix, nothing to load)
group4 = layers.Dense(4, use_bias=False, trainable=False, name='group4',
                      kernel_initializer=keras.initializers.Constant(G_NP))
model = keras.Model(model7.inputs, group4(model7.output), name="emotion_mid_170_p4")

# Sanity check (4-class accuracy on test faces)
X_test = np.load(f"{DATA_PATH}/X_test.npy")[:500].astype(np.float32)
L_test = np.load(f"{DATA_PATH}/L_test.npy")[:500].astype(np.float32)
E_test = np.load(f"{DATA_PATH}/E_test.npy")[:500].astype(np.float32)
y_test = np.load(f"{DATA_PATH}/y_test.npy")[:500]
y4 = GROUP_MAP[y_test]

keras_probs = model.predict([X_test, L_test, E_test], verbose=0)
pred = keras_probs.argmax(axis=1)
acc = (pred == y4).mean() * 100
print(f"Keras sanity acc: {acc:.2f}% (should be ~83.6%)")

if acc < 75.0:
    raise SystemExit("❌ Weights failed to load correctly!")

# Convert to TFLite (Float16)
print("\nConverting to TFLite (Float16)...")
@tf.function
def serve(img, lm, eng):
    return model([img, lm, eng], training=False)

concrete = serve.get_concrete_function(
    tf.TensorSpec([1, IMG_SIZE, IMG_SIZE, 1], tf.float32, name='image'),
    tf.TensorSpec([1, RAW_LANDMARK_DIM], tf.float32, name='landmarks'),
    tf.TensorSpec([1, ENGINEERED_DIM], tf.float32, name='engineered'),
)

frozen = convert_variables_to_constants_v2(concrete)
converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen])
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]

tflite_model = converter.convert()
os.makedirs(os.path.dirname(TFLITE_PATH), exist_ok=True)
with open(TFLITE_PATH, 'wb') as f:
    f.write(tflite_model)

size_mb = os.path.getsize(TFLITE_PATH) / 1024 / 1024
print(f"\n✅ Saved: {TFLITE_PATH} ({size_mb:.2f} MB)")

# Verify the TFLite file against Keras (same faces)
interp = tf.lite.Interpreter(model_path=TFLITE_PATH)
interp.allocate_tensors()
ins = interp.get_input_details()
print("TFLite inputs:", [d['name'] for d in ins])
idx = [next(d['index'] for d in ins if k in d['name'].lower()) for k in ('image', 'landmark', 'engineered')]
out_idx = interp.get_output_details()[0]['index']
n = 200
tfl = []
for i in range(n):
    interp.set_tensor(idx[0], X_test[i:i+1]); interp.set_tensor(idx[1], L_test[i:i+1])
    interp.set_tensor(idx[2], E_test[i:i+1]); interp.invoke()
    tfl.append(int(np.argmax(interp.get_tensor(out_idx)[0])))
tfl = np.array(tfl)
print(f"TFLite acc (first {n}): {(tfl == y4[:n]).mean() * 100:.2f}%   match with Keras: {(tfl == pred[:n]).mean() * 100:.2f}%")
print("📌 NEXT: Copy this file to plugin_test/assets/models/emotion_model.tflite")
# 🆕 CRITICAL: verify output is 4-class, not 7-class
out_shape = interp.get_output_details()[0]['shape']
print(f"TFLite output shape: {out_shape}")
assert tuple(out_shape) == (1, 4), (
    f"❌ WRONG OUTPUT SHAPE: {out_shape} — expected (1, 4). "
    f"The group4 layer was not applied correctly. The Flutter app WILL crash."
)
print("✅ Output shape (1, 4) confirmed — safe for the Flutter app")