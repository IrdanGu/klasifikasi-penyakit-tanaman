# Klasifikasi Penyakit Tanaman dari Foto 🌿

Sistem deteksi penyakit tanaman menggunakan Computer Vision & Deep Learning.
Upload foto daun → dapat diagnosis penyakit + rekomendasi penanganan.

## Tujuan
- Klasifikasi penyakit tanaman dari foto daun
- Support tanaman lokal (padi, jagung, cabai, tomat, dll)
- API siap integrasi ke mobile app / web

## Tech Stack
- **Model:** PyTorch + TorchVision (Transfer Learning: MobileNetV3 Small)
- **API:** FastAPI
- **Dataset:** PlantVillage (open dataset, 54K+ gambar, 38 kelas)

## Struktur


## Dataset
- **PlantVillage:** https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- 54,305 gambar, 38 kelas (14 tanaman, sehat + penyakit)
- Download manual dari Kaggle, extract ke `data/`

## Training Results

### Model Configuration
- **Model:** MobileNetV3 Small (pretrained on ImageNet)
- **Batch Size:** 16
- **Learning Rate:** 0.001
- **Epochs:** 5 (early stopped)
- **Optimizer:** Adam
- **Scheduler:** ReduceLROnPlateau

### Performance
| Metric | Value |
|--------|-------|
| Training Accuracy | 80.31% |
| **Validation Accuracy** | **85.21%** |
| **Test Accuracy** | **84.94%** |
| Training Time | ~30 min (CPU) |

### Epoch Details
- Epoch 1: Val Acc 82.37%
- Epoch 2: Val Acc 85.21% (best model saved)

## Roadmap
1. [x] Download dataset PlantVillage
2. [x] EDA — eksplorasi distribusi kelas
3. [x] Data augmentation & preprocessing
4. [x] Transfer learning (MobileNetV3 Small pretrained)
5. [x] Training & evaluasi
6. [ ] Fine-tuning & hyperparameter optimization
7. [ ] Export model → API endpoint
8. [ ] Test dengan foto tanaman lokal Kuningan

## Kelas Penyakit (contoh)
- Tomat: Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Healthy
- Jagung: Common Rust, Gray Leaf Spot, Northern Leaf Blight, Healthy
- Cabai: Bacterial Spot, Healthy
- Padi: (tambah dataset lokal jika ada)

## Status
🟢 Training Complete - Model Ready for API Deployment
