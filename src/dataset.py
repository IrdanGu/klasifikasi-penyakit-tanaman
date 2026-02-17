"""
Dataset loading, augmentation, dan preprocessing.
"""

import os
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, datasets

from src.config import (
    TRAIN_DIR, VAL_DIR, TEST_DIR,
    BATCH_SIZE, IMAGE_SIZE, NUM_WORKERS, AUGMENTATION
)


def get_train_transforms():
    """Augmentasi untuk training data."""
    transform_list = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]

    if AUGMENTATION.get("random_crop"):
        transform_list = [
            transforms.Resize((IMAGE_SIZE + 32, IMAGE_SIZE + 32)),
            transforms.RandomCrop(IMAGE_SIZE),
        ]

    if AUGMENTATION.get("horizontal_flip"):
        transform_list.append(transforms.RandomHorizontalFlip())

    if AUGMENTATION.get("vertical_flip"):
        transform_list.append(transforms.RandomVerticalFlip())

    if AUGMENTATION.get("rotation"):
        transform_list.append(transforms.RandomRotation(AUGMENTATION["rotation"]))

    if AUGMENTATION.get("color_jitter"):
        jitter = AUGMENTATION["color_jitter"]
        transform_list.append(transforms.ColorJitter(
            brightness=jitter, contrast=jitter, saturation=jitter, hue=jitter / 2
        ))

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    return transforms.Compose(transform_list)


def get_val_transforms():
    """Transform untuk validation/test — tanpa augmentasi."""
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def load_datasets():
    """Load train, val, test datasets."""
    train_transform = get_train_transforms()
    val_transform = get_val_transforms()

    datasets_dict = {}

    if os.path.exists(TRAIN_DIR) and os.listdir(TRAIN_DIR):
        datasets_dict["train"] = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
        print(f"📂 Train: {len(datasets_dict['train'])} images, {len(datasets_dict['train'].classes)} classes")
    else:
        print(f"⚠️  Train directory empty or missing: {TRAIN_DIR}")

    if os.path.exists(VAL_DIR) and os.listdir(VAL_DIR):
        datasets_dict["val"] = datasets.ImageFolder(VAL_DIR, transform=val_transform)
        print(f"📂 Val:   {len(datasets_dict['val'])} images")

    if os.path.exists(TEST_DIR) and os.listdir(TEST_DIR):
        datasets_dict["test"] = datasets.ImageFolder(TEST_DIR, transform=val_transform)
        print(f"📂 Test:  {len(datasets_dict['test'])} images")

    return datasets_dict


def get_dataloaders(datasets_dict):
    """Buat DataLoader dari datasets."""
    loaders = {}

    if "train" in datasets_dict:
        loaders["train"] = DataLoader(
            datasets_dict["train"],
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=False,
        )

    if "val" in datasets_dict:
        loaders["val"] = DataLoader(
            datasets_dict["val"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=False,
        )

    if "test" in datasets_dict:
        loaders["test"] = DataLoader(
            datasets_dict["test"],
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=False,
        )

    return loaders


def split_dataset(source_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Split dataset dari satu folder ke train/val/test.
    Gunakan jika dataset belum di-split.

    Args:
        source_dir: folder dengan subfolder per kelas
        train_ratio: proporsi training
        val_ratio: proporsi validation (sisanya test)
    """
    import shutil
    import random

    classes = sorted(os.listdir(source_dir))
    classes = [c for c in classes if os.path.isdir(os.path.join(source_dir, c))]

    for cls in classes:
        cls_dir = os.path.join(source_dir, cls)
        images = os.listdir(cls_dir)
        random.shuffle(images)

        n_train = int(len(images) * train_ratio)
        n_val = int(len(images) * val_ratio)

        splits = {
            TRAIN_DIR: images[:n_train],
            VAL_DIR: images[n_train:n_train + n_val],
            TEST_DIR: images[n_train + n_val:],
        }

        for split_dir, split_images in splits.items():
            dest = os.path.join(split_dir, cls)
            os.makedirs(dest, exist_ok=True)
            for img in split_images:
                shutil.copy2(os.path.join(cls_dir, img), os.path.join(dest, img))

        print(f"  {cls}: {n_train} train / {n_val} val / {len(images) - n_train - n_val} test")

    print(f"\n✅ Dataset split complete!")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(f"📊 Splitting dataset from: {sys.argv[1]}")
        split_dataset(sys.argv[1])
    else:
        datasets_dict = load_datasets()
