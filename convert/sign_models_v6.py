"""
sign_models_v6.py
Model builders shared by train_model_v6.py, eval_phone_like.py, convert_v6_tflite.py.
Input  : [1, 30, 252]  (same as v5 -> the app's input code does not change)
Output : NUM_CLASSES softmax (= labels in merged/master_labels.json; 106 before custom phrases)

Variants
  v5   : v5 architecture, NO augmentation   (baseline retrained on the SAME data)
  v6a  : v5 architecture + phone-like augmentation
  v6b  : v6a + hand-shape normalisation inside the model
  v6s  : small model (1 BiGRU) + augmentation
  v6sb : small model + augmentation + hand-shape normalisation
"""
import json
import os
import tensorflow as tf
import keras
from keras import layers, models

NUM_FRAMES = 30
NUM_FEATURES = 252


def _detect_num_classes(default=106):
    """Class count = number of labels in the merged data's master_labels.json
    (written by merge_custom_signs.py), so it follows every new merge automatically.
    Falls back to `default` only if that file cannot be read."""
    p = os.path.expanduser("~/Signify/Signify_Model/landmarks/merged/master_labels.json")
    try:
        with open(p) as f:
            obj = json.load(f)
        if isinstance(obj, list) and len(obj) > 0:
            return len(obj)
    except Exception:
        pass
    print(f"WARNING: could not read {p} - using NUM_CLASSES = {default}")
    return default


NUM_CLASSES = _detect_num_classes()

# name: (architecture, hand-shape normalisation, augmentation)
VARIANTS = {
    "v5":   dict(arch="base",  norm=False, augment=False),
    "v6a":  dict(arch="base",  norm=False, augment=True),
    "v6b":  dict(arch="base",  norm=True,  augment=True),
    "v6s":  dict(arch="small", norm=False, augment=True),
    "v6sb": dict(arch="small", norm=True,  augment=True),
}

REL_SCALE = 0.25   # keeps finger-shape features in a similar range to absolute positions


@keras.saving.register_keras_serializable(package="signify")
class HandShapeNorm(layers.Layer):
    """
    [B,30,252] -> [B,30,252]
      * wrist (landmark 0): keeps ABSOLUTE x,y,z  (location in the frame still matters for signs)
      * landmarks 1..20   : (landmark - wrist) / hand span * REL_SCALE  -> independent of hand size
      * velocities        : recomputed from the normalised positions
    Hand span = wrist -> middle-finger base distance, averaged over the frames where the hand
    is present. An empty hand slot stays all zeros.
    """

    def call(self, x):
        pos = x[..., :126]
        p = tf.reshape(pos, (-1, NUM_FRAMES, 2, 21, 3))
        wrist = p[:, :, :, 0:1, :]                                   # (B,30,2,1,3)
        rel = p - wrist
        d = p[:, :, :, 9, :2] - p[:, :, :, 0, :2]                    # (B,30,2,2)
        span_t = tf.sqrt(tf.reduce_sum(tf.square(d), axis=-1) + 1e-12)   # (B,30,2)
        present = tf.cast(span_t > 1e-3, tf.float32)
        span = tf.reduce_sum(span_t * present, axis=1, keepdims=True) / (
            tf.reduce_sum(present, axis=1, keepdims=True) + 1e-6)    # (B,1,2)
        span = tf.maximum(span, 0.02)
        rel = rel / span[:, :, :, None, None] * REL_SCALE
        new_p = tf.concat([wrist, rel[:, :, :, 1:, :]], axis=3)      # (B,30,2,21,3)
        new_pos = tf.reshape(new_p, (-1, NUM_FRAMES, 126))
        vel = new_pos[:, 1:, :] - new_pos[:, :-1, :]
        vel = tf.pad(vel, [[0, 0], [1, 0], [0, 0]])
        return tf.concat([new_pos, vel], axis=-1)

    def compute_output_shape(self, input_shape):
        return input_shape


def build_model(variant, unroll=False, num_classes=NUM_CLASSES):
    """unroll=True is only for TFLite export (removes TensorList ops). Weights are identical."""
    cfg = VARIANTS[variant]
    inputs = layers.Input(shape=(NUM_FRAMES, NUM_FEATURES), name="input")
    x = inputs
    if cfg["norm"]:
        x = HandShapeNorm(name="hand_norm")(x)

    x = layers.TimeDistributed(layers.Dense(64, activation="relu"), name="td_dense")(x)
    x = layers.Dropout(0.3, name="drop0")(x)

    if cfg["arch"] == "base":
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, unroll=unroll),
                                 name="bilstm1")(x)
        x = layers.BatchNormalization(name="bn1")(x)
        x = layers.Dropout(0.3, name="drop1")(x)
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True, unroll=unroll),
                                 name="bilstm2")(x)
        x = layers.BatchNormalization(name="bn2")(x)
        x = layers.Dropout(0.3, name="drop2")(x)
    else:
        x = layers.Bidirectional(layers.GRU(64, return_sequences=True, unroll=unroll),
                                 name="bigru1")(x)
        x = layers.BatchNormalization(name="bn1")(x)
        x = layers.Dropout(0.3, name="drop1")(x)

    scores = layers.Dense(1, activation="tanh", name="attn_dense")(x)
    weights = layers.Softmax(axis=1, name="attn_softmax")(scores)
    x = layers.Multiply(name="attn_mul")([x, weights])
    x = layers.GlobalAveragePooling1D(name="pool")(x)

    if cfg["arch"] == "base":
        x = layers.Dense(256, activation="relu", name="fc1")(x)
        x = layers.Dropout(0.4, name="drop3")(x)
        x = layers.Dense(128, activation="relu", name="fc2")(x)
        x = layers.Dropout(0.4, name="drop4")(x)
    else:
        x = layers.Dense(128, activation="relu", name="fc2")(x)
        x = layers.Dropout(0.3, name="drop4")(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="out")(x)
    return models.Model(inputs, outputs, name=f"sign_{variant}")


def load_labels(data_dir, fallback_json=None):
    """
    names[i] = label of class id i.
    Prefers <data_dir>/master_labels.json (the labels that belong to the data) and falls back
    to fallback_json. If both exist and differ it prints a loud warning: the app's labels.json
    must use the same order the model was trained with.
    """
    def parse(obj):
        if isinstance(obj, dict):
            lists = [v for v in obj.values() if isinstance(v, list)]
            if lists and len(obj) <= 3:
                return [str(x) for x in lists[0]]
            items = list(obj.items())
            if all(isinstance(v, int) for _, v in items):          # name -> id
                out = [None] * (max(v for _, v in items) + 1)
                for k, v in items:
                    out[v] = k
                return out
            ids = {int(k): v for k, v in items}                     # id -> name
            return [ids[i] for i in sorted(ids)]
        return [str(x) for x in obj]

    master = None
    mpath = os.path.join(data_dir, "master_labels.json")
    if os.path.exists(mpath):
        master = parse(json.load(open(mpath)))
    other = None
    if fallback_json and os.path.exists(fallback_json):
        other = parse(json.load(open(fallback_json)))

    if master is not None:
        print(f"labels: master_labels.json -> {len(master)} classes "
              f"(first: {master[0]}, last: {master[-1]})")
        if other is not None and other != master:
            bad = next((i for i in range(min(len(master), len(other)))
                        if master[i] != other[i]), None)
            print("WARNING: master_labels.json differs from labels_v5.json "
                  f"(sizes {len(master)} vs {len(other)}, first difference at index {bad}).")
            print("         The app's labels.json must use the SAME order as master_labels.json.")
        return master
    if other is not None:
        print(f"labels: labels_v5.json -> {len(other)} classes (no master_labels.json found)")
    return other