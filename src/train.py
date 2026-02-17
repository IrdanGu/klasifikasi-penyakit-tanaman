"""
Training loop dengan early stopping & learning rate scheduling.
Jalankan: python -m src.train
"""

import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

from src.config import (
    NUM_EPOCHS, LEARNING_RATE, MODEL_DIR, BEST_MODEL, UNFREEZE_AFTER
)
from src.dataset import load_datasets, get_dataloaders
from src.model import build_model, unfreeze_backbone


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return running_loss / total, correct / total


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Device: {device}")

    # Load data
    datasets_dict = load_datasets()
    if "train" not in datasets_dict:
        print("❌ No training data found! Download dataset first.")
        print("   See README.md for instructions.")
        return

    loaders = get_dataloaders(datasets_dict)
    num_classes = len(datasets_dict["train"].classes)
    class_names = datasets_dict["train"].classes
    print(f"📋 Classes ({num_classes}): {class_names[:5]}{'...' if num_classes > 5 else ''}")

    # Build model
    model = build_model(num_classes)
    model = model.to(device)

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

    # Training loop
    os.makedirs(MODEL_DIR, exist_ok=True)
    best_val_acc = 0.0
    patience = 7
    patience_counter = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n{'='*60}")
    print(f"{'Epoch':>6} | {'Train Loss':>11} | {'Train Acc':>10} | {'Val Loss':>10} | {'Val Acc':>9}")
    print(f"{'='*60}")

    for epoch in range(NUM_EPOCHS):
        start = time.time()

        # Unfreeze backbone after N epochs
        if epoch == UNFREEZE_AFTER:
            model = unfreeze_backbone(model)
            optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE * 0.1)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=3, factor=0.5)

        # Train
        train_loss, train_acc = train_one_epoch(model, loaders["train"], criterion, optimizer, device)

        # Validate
        val_loss, val_acc = 0, 0
        if "val" in loaders:
            val_loss, val_acc = validate(model, loaders["val"], criterion, device)
            scheduler.step(val_loss)

        elapsed = time.time() - start
        print(f"{epoch+1:>6} | {train_loss:>11.4f} | {train_acc:>9.2%} | {val_loss:>10.4f} | {val_acc:>8.2%} | {elapsed:.1f}s")

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "val_loss": val_loss,
                "class_names": class_names,
                "num_classes": num_classes,
            }, BEST_MODEL)
            print(f"       💾 Saved best model (val_acc: {val_acc:.2%})")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping at epoch {epoch+1}")
                break

    # Save history & class names
    with open(os.path.join(MODEL_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    with open(os.path.join(MODEL_DIR, "classes.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    print(f"\n✅ Training complete! Best val accuracy: {best_val_acc:.2%}")
    print(f"   Model saved to: {BEST_MODEL}")


if __name__ == "__main__":
    sys.stdout = sys.stderr = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)
    train()
