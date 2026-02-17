"""
Evaluation script untuk detailed error analysis.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

from src.config import TEST_DIR, MODEL_DIR, BEST_MODEL, BATCH_SIZE, IMAGE_SIZE
from src.dataset import load_datasets, get_dataloaders
from src.model import build_model


def evaluate_model(model, dataloader, device):
    """Run evaluation and return predictions, true labels."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    """Generate and save confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(20, 16))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix - Plant Disease Classification')
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"💾 Confusion matrix saved to: {save_path}")
    
    return cm


def analyze_errors(y_true, y_pred, class_names):
    """Analyze errors and find worst performing classes."""
    cm = confusion_matrix(y_true, y_pred)
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    per_class_acc = np.nan_to_num(per_class_acc)  # Handle divide by zero
    
    # Find worst classes
    worst_indices = np.argsort(per_class_acc)[:10]
    worst_classes = [(class_names[i], per_class_acc[i], i) for i in worst_indices]
    
    # Find most common misclassifications
    misclass_counts = {}
    for true_idx in range(len(class_names)):
        for pred_idx in range(len(class_names)):
            if true_idx != pred_idx and cm[true_idx, pred_idx] > 0:
                key = (class_names[true_idx], class_names[pred_idx])
                misclass_counts[key] = cm[true_idx, pred_idx]
    
    # Top misclassifications
    top_misclass = sorted(misclass_counts.items(), key=lambda x: x[1], reverse=True)[:15]
    
    return per_class_acc, worst_classes, top_misclass


def generate_report(y_true, y_pred, class_names, per_class_acc, worst_classes, top_misclass, save_path):
    """Generate detailed evaluation report."""
    report = []
    report.append("=" * 80)
    report.append("PLANT DISEASE CLASSIFICATION - EVALUATION REPORT")
    report.append("=" * 80)
    
    # Overall metrics
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted')
    
    report.append(f"\n📊 OVERALL METRICS")
    report.append("-" * 40)
    report.append(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    report.append(f"Precision: {precision:.4f}")
    report.append(f"Recall:    {recall:.4f}")
    report.append(f"F1-Score:  {f1:.4f}")
    
    # Per-class metrics
    report.append(f"\n📋 PER-CLASS ACCURACY (sorted by worst first)")
    report.append("-" * 40)
    for class_name, acc, idx in worst_classes:
        report.append(f"  {class_name}: {acc*100:.2f}%")
    
    # Misclassifications
    report.append(f"\n🔄 TOP 15 MISCLASSIFICATIONS")
    report.append("-" * 40)
    for (true_class, pred_class), count in top_misclass:
        report.append(f"  {true_class} → {pred_class}: {count} cases")
    
    # Full classification report
    report.append(f"\n📝 FULL CLASSIFICATION REPORT")
    report.append("-" * 40)
    report.append(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))
    
    # Save report
    report_text = "\n".join(report)
    with open(save_path, "w") as f:
        f.write(report_text)
    
    print(f"💾 Evaluation report saved to: {save_path}")
    
    return report_text


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")
    
    # Load datasets
    print("\n📂 Loading datasets...")
    datasets_dict = load_datasets()
    loaders = get_dataloaders(datasets_dict)
    
    if "test" not in loaders:
        print("❌ No test dataset found!")
        return
    
    num_classes = len(datasets_dict["test"].classes)
    class_names = datasets_dict["test"].classes
    print(f"📋 Classes: {num_classes}")
    
    # Build and load model
    print("\n🤖 Loading model...")
    model = build_model(num_classes)
    
    # Load trained weights
    checkpoint = torch.load(BEST_MODEL, map_location=device, weights_only=False)
    
    # Handle both checkpoint format and direct state_dict format
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"✅ Model loaded (epoch {checkpoint.get('epoch', '?')})")
    else:
        # Direct state_dict format
        model.load_state_dict(checkpoint)
        print(f"✅ Model loaded (direct state_dict)")
    
    model = model.to(device)
    
    # Evaluate
    print("\n🔍 Running evaluation...")
    y_true, y_pred = evaluate_model(model, loaders["test"], device)
    
    # Analyze errors
    print("\n📊 Analyzing errors...")
    per_class_acc, worst_classes, top_misclass = analyze_errors(y_true, y_pred, class_names)
    
    # Generate plots
    os.makedirs(MODEL_DIR, exist_ok=True)
    cm_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, class_names, cm_path)
    
    # Generate report
    report_path = os.path.join(MODEL_DIR, "evaluation_report.txt")
    report = generate_report(y_true, y_pred, class_names, per_class_acc, worst_classes, top_misclass, report_path)
    
    # Save per-class accuracy
    acc_dict = {class_names[i]: float(per_class_acc[i]) for i in range(len(class_names))}
    with open(os.path.join(MODEL_DIR, "per_class_accuracy.json"), "w") as f:
        json.dump(acc_dict, f, indent=2)
    
    print("\n" + "=" * 80)
    print("✅ EVALUATION COMPLETE")
    print("=" * 80)
    print(report)


if __name__ == "__main__":
    main()
