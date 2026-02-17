"""
Konfigurasi project Klasifikasi Penyakit Tanaman
"""

import os

# Paths
DATA_DIR = "data"
TRAIN_DIR = os.path.join(DATA_DIR, "train_small")
VAL_DIR = os.path.join(DATA_DIR, "val")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_DIR = "models"
BEST_MODEL = os.path.join(MODEL_DIR, "best_model.pth")

# Training
BATCH_SIZE = 16
NUM_EPOCHS = 5
LEARNING_RATE = 0.0001
IMAGE_SIZE = 224
NUM_WORKERS = 0

# Model
MODEL_NAME = "mobilenet_v3_small"  # resnet50, efficientnet_b0, mobilenet_v3_small
PRETRAINED = True
FREEZE_BACKBONE = True  # Freeze pretrained layers, train only classifier
UNFREEZE_AFTER = 2      # Unfreeze backbone after N epochs for fine-tuning

# Augmentation
AUGMENTATION = {
    "horizontal_flip": True,
    "vertical_flip": False,
    "rotation": 15,
    "color_jitter": 0.2,
    "random_crop": True,
}

# Rekomendasi penanganan per penyakit
TREATMENTS = {
    "Tomato___Bacterial_spot": "Gunakan fungisida tembaga. Buang daun yang terinfeksi. Rotasi tanaman.",
    "Tomato___Early_blight": "Aplikasikan fungisida (chlorothalonil/mancozeb). Jaga jarak tanam.",
    "Tomato___Late_blight": "Fungisida metalaxyl. Buang tanaman terinfeksi segera. Hindari kelembaban tinggi.",
    "Tomato___Leaf_Mold": "Tingkatkan sirkulasi udara. Fungisida chlorothalonil. Kurangi kelembaban.",
    "Tomato___healthy": "Tanaman sehat! Terus jaga pola penyiraman dan pemupukan.",
    "Corn_(maize)___Common_rust_": "Fungisida triazol. Tanam varietas tahan karat. Pantau cuaca lembab.",
    "Corn_(maize)___Northern_Leaf_Blight": "Fungisida strobilurin. Rotasi tanaman. Bersihkan sisa tanaman.",
    "Corn_(maize)___healthy": "Tanaman sehat! Pastikan pemupukan cukup.",
    "Pepper,_bell___Bacterial_spot": "Fungisida tembaga. Hindari penyiraman dari atas. Rotasi tanaman.",
    "Pepper,_bell___healthy": "Tanaman sehat!",
    "Potato___Early_blight": "Fungisida mancozeb. Jaga kelembaban tanah. Rotasi tanaman 2-3 tahun.",
    "Potato___Late_blight": "Fungisida metalaxyl. Panen segera jika parah. Buang umbi terinfeksi.",
    "Potato___healthy": "Tanaman sehat!",
}

# Default treatment jika kelas tidak ada di mapping
DEFAULT_TREATMENT = "Konsultasikan dengan ahli pertanian setempat untuk penanganan lebih lanjut."
