import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['OMP_NUM_THREADS'] = '8'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras import layers, models, callbacks, regularizers
from sklearn.metrics import classification_report
import random

tf.config.threading.set_inter_op_parallelism_threads(8)
tf.config.threading.set_intra_op_parallelism_threads(8)
keras.config.enable_unsafe_deserialization()

DATA_PATH = os.path.expanduser("~/Signify/Signify_Model/landmarks/fer_raf_merged")
BASE_MODEL = os.path.expanduser("~/Signify/Signify_Model/models/face_fer2025_hybrid_v12_3/emotion_v12_3_best.keras")
MODELS_PATH = "models/face_fer2025_hybrid_v13_rafdb"
os.makedirs(MODELS_PATH, exist_ok=True)

BATCH_SIZE = 256
EPOCHS = 15
BASE_LR = 5e-5 # Low LR to preserve FER2025 knowledge
SEED = 42

np.random.seed(SEED); tf.random.set_seed(SEED); random.seed(SEED)

# --- Build v12.3 Architecture ---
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

def residual_mlp_block(x, units, drop=0.3):
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(x)
    h = layers.BatchNormalization()(h); h = layers.Activation('relu')(h); h = layers.Dropout(drop)(h)
    h = layers.Dense(units, use_bias=False, kernel_regularizer=regularizers.l2(1e-4))(h)
    h = layers.BatchNormalization()(h)
    if x.shape[-1] != units:
        x = layers.Dense(units, use_bias=False)(x); x = layers.BatchNormalization()(x)
    x = layers.Add()([x, h]); x = layers.Activation('relu')(x)
    return x

def build_model():
    img_input = layers.Input(shape=(48, 48, 1), name="image")
    xi = layers.Conv2D(32, 3, padding='same', use_bias=False)(img_input)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = residual_conv_block(xi, 32, drop=0.10)
    xi = residual_conv_block(xi, 64, stride=2, drop=0.15)
    xi = residual_conv_block(xi, 128, stride=2, drop=0.20)
    xi = residual_conv_block(xi, 256, stride=2, drop=0.25)
    xi = layers.GlobalAveragePooling2D()(xi)
    xi = layers.Dense(128, use_bias=False)(xi)
    xi = layers.BatchNormalization()(xi); xi = layers.Activation('relu')(xi)
    xi = layers.Dropout(0.4)(xi)

    lm_input  = layers.Input(shape=(936,), name='landmarks')
    eng_input = layers.Input(shape=(26,), name='engineered')

    lm = layers.Reshape((468, 2), name='lm_reshape')(lm_input)
    center = layers.Lambda(lambda t: tf.reduce_mean(t, axis=1, keepdims=True), output_shape=(1, 2), name='lm_center')(lm)
    centered = layers.Subtract(name='lm_center_sub')([lm, center])
    max_d = layers.Lambda(lambda t: tf.reduce_max(tf.norm(t, axis=-1), axis=1, keepdims=True)[..., None] + 1e-6, output_shape=(1, 1), name='lm_maxd')(centered)
    normed = layers.Lambda(lambda i: i[0] / i[1], output_shape=(468, 2), name='lm_norm')([centered, max_d])
    flat = layers.Reshape((936,), name='lm_flat')(normed)

    lm_combined = layers.Concatenate(name='lm_plus_eng')([flat, eng_input])
    xl = residual_mlp_block(lm_combined, 512, drop=0.30)
    xl = residual_mlp_block(xl, 256, drop=0.30)
    xl = residual_mlp_block(xl, 128, drop=0.25)

    combined = layers.Concatenate()([xi, xl])
    combined = layers.Dense(128, use_bias=False)(combined)
    combined = layers.BatchNormalization()(combined)
    combined = layers.Activation('relu')(combined)
    combined = layers.Dropout(0.4)(combined)
    out = layers.Dense(4, activation='softmax')(combined)
    return models.Model(inputs=[img_input, lm_input, eng_input], outputs=out)

# --- Load Data ---
print("Loading Data...")
X_train = np.load(f"{DATA_PATH}/X_train.npy").astype(np.float32)
L_train = np.load(f"{DATA_PATH}/L_train.npy").astype(np.float32)
E_train = np.load(f"{DATA_PATH}/E_train.npy").astype(np.float32)
y_train_orig = np.load(f"{DATA_PATH}/y_train.npy")
y_train = keras.utils.to_categorical(y_train_orig, 4)

X_val = np.load(f"{DATA_PATH}/X_val.npy").astype(np.float32)
L_val = np.load(f"{DATA_PATH}/L_val.npy").astype(np.float32)
E_val = np.load(f"{DATA_PATH}/E_val.npy").astype(np.float32)
y_val_orig = np.load(f"{DATA_PATH}/y_val.npy")
y_val = keras.utils.to_categorical(y_val_orig, 4)

train_ds = tf.data.Dataset.from_tensor_slices(((X_train, L_train, E_train), y_train)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
val_ds = tf.data.Dataset.from_tensor_slices(((X_val, L_val, E_val), y_val)).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# --- Build and Load Weights ---
print("Building Model & Loading v12.3 Weights...")
model = build_model()
model.load_weights(BASE_MODEL)

# --- Compile ---
# Using v12.3 weights: Negative 1.45, Neutral 1.0
class_weights = {0: 1.0, 1: 1.45, 2: 1.05, 3: 1.0}

model.compile(
    optimizer=keras.optimizers.AdamW(learning_rate=BASE_LR, weight_decay=1e-4),
    loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
    metrics=['accuracy']
)

# --- Fine-tune ---
print("Fine-tuning...")
callbacks_list = [
    callbacks.ModelCheckpoint(f"{MODELS_PATH}/emotion_v13_best.keras", monitor='val_accuracy', save_best_only=True, verbose=1),
    callbacks.EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True)
]

model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, class_weight=class_weights, callbacks=callbacks_list)

print("\n✅ Fine-tuning Complete!")
print(f"Model saved to: {MODELS_PATH}/emotion_v13_best.keras")
print("Next: Run your reexport script on this new model.")