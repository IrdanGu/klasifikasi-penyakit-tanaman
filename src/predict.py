"""
Prediksi penyakit tanaman dari foto.
Jalankan: python -m src.predict path/to/image.jpg
"""

import os
import json
import torch
from PIL import Image

from src.config import BEST_MODEL, MODEL_DIR, MODEL_NAME, TREATMENTS, DEFAULT_TREATMENT
from src.dataset import get_val_transforms
from src.model import build_model


class PlantDiseasePredictor:
    def __init__(self, model_path=BEST_MODEL):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_val_transforms()

        # Load checkpoint
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        self.class_names = checkpoint["class_names"]
        self.num_classes = checkpoint["num_classes"]

        # Build & load model
        self.model = build_model(self.num_classes)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model = self.model.to(self.device)
        self.model.eval()

        print(f"✅ Model loaded ({checkpoint.get('val_acc', 0):.2%} val accuracy)")

    def predict(self, image_path: str, top_k: int = 3) -> dict:
        """
        Prediksi penyakit dari path gambar.

        Returns:
            dict dengan prediction, confidence, top_k, dan treatment
        """
        image = Image.open(image_path).convert("RGB")
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)

        probs, indices = torch.topk(probabilities, top_k)
        probs = probs.squeeze().cpu().numpy()
        indices = indices.squeeze().cpu().numpy()

        # Handle single prediction
        if probs.ndim == 0:
            probs = [float(probs)]
            indices = [int(indices)]

        top_predictions = []
        for prob, idx in zip(probs, indices):
            class_name = self.class_names[idx]
            top_predictions.append({
                "class": class_name,
                "label": self._format_label(class_name),
                "confidence": round(float(prob) * 100, 2),
            })

        predicted_class = top_predictions[0]["class"]
        treatment = TREATMENTS.get(predicted_class, DEFAULT_TREATMENT)

        # Parse plant name and disease
        parts = predicted_class.split("___")
        plant = parts[0].replace("_", " ").strip() if len(parts) > 0 else "Unknown"
        disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Unknown"
        is_healthy = "healthy" in predicted_class.lower()

        return {
            "plant": plant,
            "disease": disease if not is_healthy else "Sehat",
            "is_healthy": is_healthy,
            "confidence": top_predictions[0]["confidence"],
            "treatment": treatment,
            "top_predictions": top_predictions,
            "image_path": image_path,
        }

    def predict_from_bytes(self, image_bytes: bytes, top_k: int = 3) -> dict:
        """Prediksi dari bytes (untuk API)."""
        from io import BytesIO
        image = Image.open(BytesIO(image_bytes)).convert("RGB")

        # Save temp
        temp_path = "/tmp/predict_temp.jpg"
        image.save(temp_path)
        return self.predict(temp_path, top_k)

    @staticmethod
    def _format_label(class_name: str) -> str:
        parts = class_name.split("___")
        plant = parts[0].replace("_", " ").replace(",", ", ").strip()
        disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else ""
        return f"{plant} — {disease}" if disease else plant


def print_result(result: dict):
    """Pretty print hasil prediksi."""
    emoji = "✅" if result["is_healthy"] else "🔴"
    print(f"\n{'='*50}")
    print(f"🌿 Tanaman:  {result['plant']}")
    print(f"{emoji} Status:   {result['disease']}")
    print(f"📊 Confidence: {result['confidence']}%")
    print(f"\n💊 Rekomendasi:")
    print(f"   {result['treatment']}")
    print(f"\n📋 Top Prediksi:")
    for i, pred in enumerate(result["top_predictions"], 1):
        print(f"   {i}. {pred['label']} ({pred['confidence']}%)")
    print(f"{'='*50}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m src.predict <image_path>")
        print("Example: python -m src.predict data/test/Tomato___Early_blight/img001.jpg")
        sys.exit(1)

    predictor = PlantDiseasePredictor()
    result = predictor.predict(sys.argv[1])
    print_result(result)
