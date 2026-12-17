import json
import os
import matplotlib
matplotlib.use("Agg")  # Simpan grafik langsung ke file tanpa popup
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import image_dataset_from_directory, load_img

# =========================
# 1. KONFIGURASI
# =========================
SPLIT_DIR = "dataset_split"
MODEL_DIR = "model"
EVAL_DIR = "hasil_evaluasi"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 10  # Ideal untuk CPU laptop; naikkan ke 15-20 jika pakai GPU
SEED = 42

MODEL_PATH = os.path.join(MODEL_DIR, "smartbanksampah_mobilenetv2.keras")
CLASSES_PATH = os.path.join(MODEL_DIR, "class_names.json")

# =========================
# 2. LOAD DATASET
# =========================
train_ds = image_dataset_from_directory(
    os.path.join(SPLIT_DIR, "train"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=SEED,
)
val_ds = image_dataset_from_directory(
    os.path.join(SPLIT_DIR, "val"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)
test_ds = image_dataset_from_directory(
    os.path.join(SPLIT_DIR, "test"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False,
)

class_names = train_ds.class_names
num_classes = len(class_names)
test_file_paths = list(test_ds.file_paths)

with open(CLASSES_PATH, "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)
print("Urutan kelas:", class_names)

# Hitung class_weight untuk mengatasi ketimpangan (misal clothes vs brown-glass)
counts = []
for cls in class_names:
    cls_dir = os.path.join(SPLIT_DIR, "train", cls)
    counts.append(len(os.listdir(cls_dir)))
total_train = sum(counts)
class_weight = {
    i: total_train / (num_classes * c)
    for i, c in enumerate(counts)
}

# =========================
# 3. AUGMENTASI (TRAIN SAJA) & PREPROCESS_INPUT
# =========================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.12),
    layers.RandomContrast(0.1),
])

AUTOTUNE = tf.data.AUTOTUNE

def prep_train(x, y):
    x = data_augmentation(x, training=True)
    return preprocess_input(x), y

def prep_eval(x, y):
    return preprocess_input(x), y

train_pipe = train_ds.map(prep_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_pipe = val_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
test_pipe = test_ds.map(prep_eval, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# =========================
# 4. BANGUN MODEL MOBILENETV2
# =========================
base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet",
)
base_model.trainable = False  # Bekukan bobot pretrained ImageNet

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.3),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(num_classes, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"],
)
model.summary()

callbacks = [
    ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
]

# =========================
# 5. TRAINING
# =========================
print("\nMulai training MobileNetV2 (12 kelas)...")
history = model.fit(
    train_pipe,
    validation_data=val_pipe,
    epochs=EPOCHS,
    class_weight=class_weight,
    callbacks=callbacks,
)

# =========================
# 6. SIMPAN KURVA TRAINING
# =========================
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 4.5))
plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label="Training Accuracy")
plt.plot(epochs_range, val_acc, label="Validation Accuracy")
plt.title("Kurva Akurasi")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label="Training Loss")
plt.plot(epochs_range, val_loss, label="Validation Loss")
plt.title("Kurva Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(EVAL_DIR, "kurva_training.png"), dpi=150)
plt.close()

# =========================
# 7. EVALUASI TEST SET, CONFUSION MATRIX & CONTOH BENAR/SALAH
# =========================
best_model = tf.keras.models.load_model(MODEL_PATH)
test_loss, test_acc = best_model.evaluate(test_pipe, verbose=1)
print(f"\nTest Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")

y_probs = best_model.predict(test_pipe, verbose=1)
y_pred = np.argmax(y_probs, axis=1)
y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds], axis=0)

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print("\n=== Classification Report ===")
print(report)
with open(os.path.join(EVAL_DIR, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(f"Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}\n\n")
    f.write(report)

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(11, 9))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names,
)
plt.title("Confusion Matrix (Test Set - 12 Kelas)")
plt.xlabel("Prediksi")
plt.ylabel("Aktual")
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(EVAL_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# Simpan 1 contoh benar dan 1 contoh salah
correct_idx = np.where(y_pred == y_true)[0]
wrong_idx = np.where(y_pred != y_true)[0]

samples = []
if len(correct_idx) > 0:
    samples.append(("BENAR", correct_idx[0]))
if len(wrong_idx) > 0:
    samples.append(("SALAH", wrong_idx[0]))

plt.figure(figsize=(8, 4.2))
for i, (status, idx) in enumerate(samples):
    img = load_img(test_file_paths[idx], target_size=IMG_SIZE)
    conf = y_probs[idx][y_pred[idx]] * 100
    plt.subplot(1, len(samples), i + 1)
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"[{status}]\nAsli: {class_names[y_true[idx]]}\nPred: {class_names[y_pred[idx]]} ({conf:.1f}%)")

plt.tight_layout()
plt.savefig(os.path.join(EVAL_DIR, "contoh_benar_salah.png"), dpi=150)
plt.close()

print("\nSEMUA SELESAI!")
print("- Model tersimpan di:", MODEL_PATH)
print("- Kelas tersimpan di:", CLASSES_PATH)
print("- Grafik evaluasi di:", EVAL_DIR)
