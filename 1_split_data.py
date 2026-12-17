import os
import random
import shutil

RAW_DIR = "garbage_classification"
SPLIT_DIR = "dataset_split"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
SEED = 42

if not os.path.exists(RAW_DIR):
    raise FileNotFoundError(f"Folder '{RAW_DIR}' tidak ditemukan. Pastikan berada di D:\\SmartBankSampah.")

if os.path.exists(SPLIT_DIR):
    shutil.rmtree(SPLIT_DIR)

random.seed(SEED)
classes = sorted([
    d for d in os.listdir(RAW_DIR)
    if os.path.isdir(os.path.join(RAW_DIR, d))
])

for split in ["train", "val", "test"]:
    for cls in classes:
        os.makedirs(os.path.join(SPLIT_DIR, split, cls), exist_ok=True)

print(f"Ditemukan {len(classes)} kelas:")
print("-" * 52)
print(f"{'Kelas':15s} | {'Total':>6s} | {'Train':>6s} | {'Val':>5s} | {'Test':>5s}")
print("-" * 52)

totals = {"all": 0, "train": 0, "val": 0, "test": 0}
valid_ext = (".jpg", ".jpeg", ".png", ".webp")

for cls in classes:
    src_cls = os.path.join(RAW_DIR, cls)
    imgs = [f for f in os.listdir(src_cls) if f.lower().endswith(valid_ext)]
    random.shuffle(imgs)

    n = len(imgs)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    parts = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }

    for split, files in parts.items():
        for fname in files:
            shutil.copy2(
                os.path.join(src_cls, fname),
                os.path.join(SPLIT_DIR, split, cls, fname),
            )

    totals["all"] += n
    totals["train"] += len(parts["train"])
    totals["val"] += len(parts["val"])
    totals["test"] += len(parts["test"])
    print(f"{cls:15s} | {n:6d} | {len(parts['train']):6d} | {len(parts['val']):5d} | {len(parts['test']):5d}")

print("-" * 52)
print(f"{'TOTAL':15s} | {totals['all']:6d} | {totals['train']:6d} | {totals['val']:5d} | {totals['test']:5d}")
print("\nSelesai! Folder hasil split tersimpan di:", SPLIT_DIR)
