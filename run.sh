#!/bin/bash
# Quick start — Klasifikasi Penyakit Tanaman

echo "🌿 Klasifikasi Penyakit Tanaman - Setup"
echo "========================================"

# Install dependencies
pip install -r requirements.txt

echo ""
echo "📋 Langkah selanjutnya:"
echo ""
echo "1. Download dataset PlantVillage dari Kaggle:"
echo "   https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset"
echo ""
echo "2. Extract & split dataset:"
echo "   python -m src.dataset path/to/plantvillage/segmented"
echo ""
echo "3. Train model:"
echo "   python -m src.train"
echo ""
echo "4. Prediksi dari foto:"
echo "   python -m src.predict path/to/leaf_photo.jpg"
echo ""
echo "5. Jalankan API:"
echo "   python -m src.api"
echo "   curl -X POST http://localhost:8001/predict -F 'file=@photo.jpg'"
