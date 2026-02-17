"""
EDA — Eksplorasi Dataset Penyakit Tanaman
"""

# %%
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter

sns.set_theme(style="whitegrid")

# %%
# Count images per class
data_dir = "../data/train"
class_counts = {}

if os.path.exists(data_dir):
    for cls in sorted(os.listdir(data_dir)):
        cls_path = os.path.join(data_dir, cls)
        if os.path.isdir(cls_path):
            count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            class_counts[cls] = count

    print(f"Total classes: {len(class_counts)}")
    print(f"Total images: {sum(class_counts.values())}")

    # %%
    # Distribusi per kelas
    fig, ax = plt.subplots(figsize=(14, 8))
    classes = list(class_counts.keys())
    counts = list(class_counts.values())

    bars = ax.barh(classes, counts, color="forestgreen", alpha=0.8)
    ax.set_xlabel("Jumlah Gambar")
    ax.set_title("Distribusi Dataset per Kelas")
    plt.tight_layout()
    plt.savefig("../data/distribusi_kelas.png", dpi=150)
    plt.show()

    # %%
    # Distribusi per tanaman
    plant_counts = Counter()
    for cls, count in class_counts.items():
        plant = cls.split("___")[0].replace("_", " ")
        plant_counts[plant] += count

    fig, ax = plt.subplots(figsize=(10, 6))
    plants = list(plant_counts.keys())
    counts = list(plant_counts.values())

    ax.pie(counts, labels=plants, autopct="%1.1f%%", startangle=140)
    ax.set_title("Distribusi per Tanaman")
    plt.savefig("../data/distribusi_tanaman.png", dpi=150)
    plt.show()

    # %%
    # Healthy vs Diseased
    healthy = sum(c for cls, c in class_counts.items() if "healthy" in cls.lower())
    diseased = sum(c for cls, c in class_counts.items() if "healthy" not in cls.lower())

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.pie([healthy, diseased], labels=["Sehat", "Sakit"], autopct="%1.1f%%",
           colors=["#2ecc71", "#e74c3c"], startangle=90)
    ax.set_title("Sehat vs Sakit")
    plt.savefig("../data/sehat_vs_sakit.png", dpi=150)
    plt.show()

else:
    print(f"⚠️ Data directory not found: {data_dir}")
    print("Download dataset dulu! Lihat README.md")
