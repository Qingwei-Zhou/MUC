import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.preprocessing import StandardScaler
from google.colab import drive

# ==========================================
# 1. Load Gait Rhythm (Entrainment) Data
# ==========================================
drive.mount('/content/drive')
CACHE_PATH = "/content/drive/MyDrive/Colab Notebooks/MUC/pads-parkinsons-disease-smartwatch-dataset-1.0.0/entrainment_cache.npz"

print("🚀 Loading Gait Rhythm (Entrainment) cached data...")
data_cache = np.load(CACHE_PATH, allow_pickle=True)
raw_data_list = data_cache['X']
raw_labels_list = data_cache['y']

WINDOW_SIZE = 400
STEP_SIZE = 50
CHANNELS = 6

def create_sliding_windows(data_list, label_list, window_size, step_size):
    X_win, y_win = [], []
    for data, label in zip(data_list, label_list):
        for i in range(0, len(data) - window_size + 1, step_size):
            X_win.append(data[i : i + window_size])
            y_win.append(label)
    return np.array(X_win, dtype=np.float32), np.array(y_win, dtype=np.int32)

print("Performing sliding window segmentation on all data...")
X_all, y_all = create_sliding_windows(raw_data_list, raw_labels_list, WINDOW_SIZE, STEP_SIZE)

print("Executing shuffled split...")
X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

# Data Augmentation (Adding Gaussian Noise)
noise = np.random.normal(0, 0.05, X_train.shape)
X_train = np.vstack((X_train, X_train + noise))
y_train = np.concatenate((y_train, y_train))

# ==========================================
# 3. Standardization and Class Weight Calculation
# ==========================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train.reshape(-1, CHANNELS)).reshape(X_train.shape)
X_val = scaler.transform(X_val.reshape(-1, CHANNELS)).reshape(X_val.shape)

class_weights_array = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(class_weights_array))

# ==========================================
# 4. Build Multi-class Classification Model
# ==========================================
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(WINDOW_SIZE, CHANNELS)),
    tf.keras.layers.Conv1D(filters=32, kernel_size=7, padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Conv1D(filters=64, kernel_size=5, padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.MaxPooling1D(pool_size=2),
    tf.keras.layers.Conv1D(filters=128, kernel_size=3, padding='same'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Activation('relu'),
    tf.keras.layers.GlobalAveragePooling1D(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(3, activation='softmax')
])

model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy', metrics=['accuracy'])

print("⚡ Starting training...")
model.fit(X_train, y_train, epochs=40, batch_size=64, validation_data=(X_val, y_val),
          class_weight=class_weights, verbose=1)

# ==========================================
# 5. [Ultimate Compatibility] Export INT8 Full Integer Quantized Model
# ==========================================

def representative_data_gen():
    for i in range(100):
        # Ensure dimensions match (1, 400, 6)
        sample = np.expand_dims(X_train[i], axis=0).astype(np.float32)
        yield [sample]

print("\n⚙️ Executing 8-bit Full Integer Quantization (Hardcoded string mode)...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# 1. Basic optimization
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# 2. Inject calibration dataset (Core of INT8 quantization)
converter.representative_dataset = representative_data_gen

# 3. [Fix] Use direct string list instead of tf.lite.OpsSet.XXX for compatibility
# TFLITE_BUILTIN: Uses native TFLite operators
# SELECT_TF_OPS: Allows fallback to TF operators if TFLite ones are missing
converter.target_spec.supported_ops = ["TFLITE_BUILTIN", "SELECT_TF_OPS"]

# 4. Force weights and activations to INT8
converter.target_spec.supported_types = [tf.int8]

# 5. Execute conversion
try:
    tflite_model = converter.convert()
    print("✅ Conversion successful!")
except Exception as e:
    print(f"❌ Conversion failed: {e}")
    # Fallback: Use the most basic quantization configuration
    print("Attempting minimal quantization scheme...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    tflite_model = converter.convert()

# ==========================================
# 6. Generate model.h
# ==========================================
header_path = "/content/model.h"
hex_lines = [', '.join([f'0x{b:02x}' for b in tflite_model[i:i+12]]) for i in range(0, len(tflite_model), 12)]
hex_array = ',\n  '.join(hex_lines)

with open(header_path, "w") as f:
    f.write("#ifndef GAIT_MODEL_H\n#define GAIT_MODEL_H\n\n")
    f.write(f"// 8-bit Integer Quantized | Size: {len(tflite_model)} bytes\n")
    f.write("const unsigned char model[] __attribute__((aligned(4))) = {\n  ")
    f.write(hex_array) 
    f.write(f"\n}};\n\nconst int model_len = {len(tflite_model)};\n")
    f.write("\n#endif // GAIT_MODEL_H\n")

print(f"📁 model.h generated at {header_path}. Download and replace it in your Arduino project.")