import base64
import io
import json
import os
import numpy as np
from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024  # Maks 5 MB

MODEL_PATH = os.path.join("model", "smartbanksampah_mobilenetv2.keras")
CLASSES_PATH = os.path.join("model", "class_names.json")
IMG_SIZE = (224, 224)
ALLOWED_EXT = {"jpg", "jpeg", "png", "webp"}

# Load model & urutan kelas sekali saja saat server menyala
model = tf.keras.models.load_model(MODEL_PATH)
with open(CLASSES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

# Tarif ilustrasi (Rp/kg) & panduan daur ulang untuk 12 kelas
WASTE_INFO = {
    "battery": {
        "label": "Baterai (B3)",
        "kategori": "Limbah B3 / Berbahaya",
        "harga": 0,
        "saran": "Jangan dibuang ke sampah biasa atau dibakar. Kumpulkan terpisah dalam wadah kering tertutup dan serahkan ke dropbox e-waste/B3.",
    },
    "biological": {
        "label": "Sampah Organik",
        "kategori": "Organik",
        "harga": 500,
        "saran": "Pisahkan dari plastik. Bisa diolah menjadi kompos, eco-enzyme, atau pakan maggot BSF.",
    },
    "brown-glass": {
        "label": "Kaca Cokelat",
        "kategori": "Daur Ulang - Kaca",
        "harga": 1000,
        "saran": "Bilas bagian dalam, lepas tutup logam/plastik, dan bungkus aman dengan kertas agar tidak pecah saat disetor.",
    },
    "cardboard": {
        "label": "Kardus",
        "kategori": "Daur Ulang - Kertas",
        "harga": 1800,
        "saran": "Pastikan kering dan bebas minyak. Lepaskan lakban berlebih lalu lipat rata agar hemat tempat.",
    },
    "clothes": {
        "label": "Pakaian / Tekstil",
        "kategori": "Reuse / Tekstil",
        "harga": 2000,
        "saran": "Jika masih layak pakai, cuci dan donasikan. Jika rusak, pisahkan untuk kerajinan kain perca atau lap.",
    },
    "green-glass": {
        "label": "Kaca Hijau",
        "kategori": "Daur Ulang - Kaca",
        "harga": 1000,
        "saran": "Kosongkan dan bilas botol, lepaskan tutupnya, lalu simpan terpisah berdasarkan warna kaca.",
    },
    "metal": {
        "label": "Logam / Kaleng",
        "kategori": "Daur Ulang - Logam",
        "harga": 4000,
        "saran": "Kosongkan isi, bilas hingga bersih, keringkan, lalu pipihkan kaleng untuk memudahkan penimbangan.",
    },
    "paper": {
        "label": "Kertas",
        "kategori": "Daur Ulang - Kertas",
        "harga": 1500,
        "saran": "Pastikan kering dan tidak tercampur sisa makanan. Ikat atau tumpuk rapi sebelum disetor ke Bank Sampah.",
    },
    "plastic": {
        "label": "Plastik",
        "kategori": "Daur Ulang - Plastik",
        "harga": 2500,
        "saran": "Bilas sisa minuman, lepaskan label & tutup botol, lalu remukkan/pipihkan agar volumenya kecil.",
    },
    "shoes": {
        "label": "Sepatu / Alas Kaki",
        "kategori": "Reuse / Lainnya",
        "harga": 1500,
        "saran": "Bersihkan jika masih layak untuk disumbangkan. Jika sudah rusak berat, serahkan ke program daur ulang alas kaki.",
    },
    "trash": {
        "label": "Residu / Lainnya",
        "kategori": "Residu (Non-Daur Ulang)",
        "harga": 0,
        "saran": "Jenis sampah ini umumnya tidak bernilai di Bank Sampah. Masukkan ke tempat sampah residu agar dibuang ke TPA.",
    },
    "white-glass": {
        "label": "Kaca Bening",
        "kategori": "Daur Ulang - Kaca",
        "harga": 1200,
        "saran": "Bilas bersih, lepas tutup botol, dan simpan hati-hati agar tidak melukai petugas pengumpul.",
    },
}


def format_rp(angka):
    return f"Rp {int(round(angka)):,}".replace(",", ".")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None

    if request.method == "POST":
        file = request.files.get("image")
        berat_raw = request.form.get("berat", "").strip().replace(",", ".")

        if not file or file.filename == "":
            error = "Silakan pilih atau ambil foto sampah terlebih dahulu."
        elif not allowed_file(file.filename):
            error = "Format file tidak didukung. Gunakan JPG, JPEG, PNG, atau WEBP."
        else:
            try:
                berat = float(berat_raw)
                if berat <= 0 or berat > 1000:
                    raise ValueError()
            except ValueError:
                error = "Masukkan berat sampah yang valid (angka lebih dari 0 kg, maks 1000 kg)."

        if not error:
            try:
                img_bytes = file.read()
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")

                # Buat preview base64 untuk ditampilkan di HTML
                preview_img = pil_img.copy()
                preview_img.thumbnail((600, 600))
                buf = io.BytesIO()
                preview_img.save(buf, format="JPEG", quality=85)
                img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")

                # Preprocessing identik dengan saat training
                resized = pil_img.resize(IMG_SIZE)
                arr = np.array(resized, dtype=np.float32)
                arr = np.expand_dims(arr, axis=0)
                arr = preprocess_input(arr)

                preds = model.predict(arr, verbose=0)[0]
                idx = int(np.argmax(preds))
                cls_key = CLASS_NAMES[idx]
                confidence = float(preds[idx]) * 100.0

                info = WASTE_INFO.get(cls_key, WASTE_INFO["trash"])
                estimasi_total = berat * info["harga"]

                result = {
                    "key": cls_key,
                    "label": info["label"],
                    "kategori": info["kategori"],
                    "confidence": round(confidence, 1),
                    "low_conf": confidence < 60.0,
                    "berat": berat,
                    "harga_kg": format_rp(info["harga"]),
                    "total_rp": format_rp(estimasi_total),
                    "saran": info["saran"],
                    "img_data": f"data:image/jpeg;base64,{img_b64}",
                }
            except (UnidentifiedImageError, OSError):
                error = "File gambar tidak bisa dibaca atau rusak. Coba unggah foto lain."
            except Exception as e:
                error = f"Terjadi kesalahan saat memproses gambar: {e}"

    tarif_list = [
        {
            "label": v["label"],
            "kategori": v["kategori"],
            "harga": format_rp(v["harga"]),
        }
        for v in WASTE_INFO.values()
    ]
    return render_template("index.html", error=error, result=result, tarif_list=tarif_list)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
