"""
train_model.py — EfficientNet-B0 Training on EuroSAT Dataset
=============================================================
Downloads the EuroSAT RGB dataset automatically and fine-tunes
EfficientNet-B0 for land cover classification.

Classes (10): AnnualCrop, Forest, HerbaceousVegetation, Highway,
Industrial, Pasture, PermanentCrop, Residential, River, SeaLake

Output: models/efficientnet_model.pth
"""

import os
import sys
import json
import time
import shutil
import zipfile
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from efficientnet_pytorch import EfficientNet
from tqdm import tqdm
from sklearn.metrics import classification_report

# ─────────────────────────── Configuration ───────────────────────────

# EuroSAT class names (folder names in the dataset)
EUROSAT_CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

# Friendly display names used throughout the pipeline
DISPLAY_NAMES = [
    "Agriculture", "Forest", "Vegetation", "Highway",
    "Industrial", "Pasture", "Cropland", "Residential",
    "River", "Water"
]

# Grouped classes for environmental metrics
CLASS_GROUPS = {
    "Urban":       ["Highway", "Industrial", "Residential"],
    "Forest":      ["Forest"],
    "Vegetation":  ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"],
    "Water":       ["River", "SeaLake"],
}

# Training hyperparameters
BATCH_SIZE = 32
NUM_EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
PATIENCE = 5  # early stopping patience

# Paths
DATA_DIR = Path("data")
EUROSAT_DIR = DATA_DIR / "EuroSAT_RGB"
EUROSAT_ZIP = DATA_DIR / "EuroSAT_RGB.zip"
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "efficientnet_model.pth"

# EuroSAT download URL (RGB version)
EUROSAT_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"


# ─────────────────────────── Download Dataset ────────────────────────

def _is_valid_zip(filepath):
    """Check if a zip file is valid and not corrupted."""
    try:
        with zipfile.ZipFile(str(filepath), 'r') as zf:
            bad = zf.testzip()
            return bad is None
    except (zipfile.BadZipFile, Exception):
        return False


def _download_with_retry(url, dest, max_retries=3):
    """Download a file with retry logic and progress display."""
    for attempt in range(1, max_retries + 1):
        try:
            print(f"[INFO] Download attempt {attempt}/{max_retries}...")

            # Remove any partial/corrupted file from previous attempt
            if dest.exists():
                dest.unlink()

            def _progress(block_num, block_size, total_size):
                downloaded = block_num * block_size
                if total_size > 0:
                    pct = min(100, downloaded * 100 // total_size)
                    bar = "█" * (pct // 2) + "░" * (50 - pct // 2)
                    sys.stdout.write(
                        f"\r  [{bar}] {pct}% "
                        f"({downloaded // 1024 // 1024}MB/"
                        f"{total_size // 1024 // 1024}MB)"
                    )
                    sys.stdout.flush()

            urllib.request.urlretrieve(url, str(dest), reporthook=_progress)
            print()  # newline after progress bar

            # Verify the download is a valid zip
            if _is_valid_zip(dest):
                print("[INFO] Download verified successfully.")
                return True
            else:
                print(f"[WARNING] Downloaded file is corrupted. Deleting...")
                dest.unlink()

        except (urllib.error.ContentTooShortError, urllib.error.URLError,
                OSError, Exception) as e:
            print(f"\n[WARNING] Download failed: {e}")
            if dest.exists():
                dest.unlink()
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"[INFO] Retrying in {wait} seconds...")
                time.sleep(wait)

    return False


def download_eurosat():
    """Download and extract EuroSAT RGB dataset if not already present."""
    # Check if dataset already exists (extracted folder with class subdirs)
    if EUROSAT_DIR.exists() and any(EUROSAT_DIR.iterdir()):
        # Quick sanity check — at least one class folder exists
        has_classes = any(
            (EUROSAT_DIR / cls).exists() for cls in EUROSAT_CLASSES
        )
        if has_classes:
            print(f"[INFO] EuroSAT dataset already exists at {EUROSAT_DIR}")
            return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check if we have a cached zip that's valid
    need_download = True
    if EUROSAT_ZIP.exists():
        print(f"[INFO] Found cached zip at {EUROSAT_ZIP}, verifying...")
        if _is_valid_zip(EUROSAT_ZIP):
            print(f"[INFO] Cached zip is valid, skipping download.")
            need_download = False
        else:
            print(f"[WARNING] Cached zip is corrupted. Deleting and re-downloading...")
            EUROSAT_ZIP.unlink()

    # Download if needed
    if need_download:
        print(f"[INFO] Downloading EuroSAT RGB dataset (~90 MB)...")
        print(f"[INFO] URL: {EUROSAT_URL}")
        success = _download_with_retry(EUROSAT_URL, EUROSAT_ZIP, max_retries=3)
        if not success:
            raise RuntimeError(
                "Failed to download EuroSAT dataset after 3 attempts.\n"
                "Please check your internet connection and try again.\n"
                "Alternatively, download manually from:\n"
                f"  {EUROSAT_URL}\n"
                f"and save to: {EUROSAT_ZIP}"
            )

    # Extract
    print(f"[INFO] Extracting to {DATA_DIR}...")
    with zipfile.ZipFile(str(EUROSAT_ZIP), 'r') as zf:
        zf.extractall(str(DATA_DIR))

    # Handle nested directory structure
    extracted = DATA_DIR / "EuroSAT_RGB"
    if not extracted.exists():
        # Try finding the actual extracted folder
        for item in DATA_DIR.iterdir():
            if item.is_dir() and item.name not in ["satellite_images"]:
                if any((item / cls).exists() for cls in EUROSAT_CLASSES):
                    item.rename(extracted)
                    break
                # Check one level deeper
                for sub in item.iterdir():
                    if sub.is_dir() and any(
                        (sub / cls).exists() for cls in EUROSAT_CLASSES
                    ):
                        shutil.copytree(str(sub), str(extracted))
                        break

    print(f"[INFO] EuroSAT ready at {EUROSAT_DIR}")


# ─────────────────────────── Data Preparation ────────────────────────

def get_data_loaders():
    """Create train/val/test data loaders with augmentation."""
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Validation/test transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    # Load full dataset to split
    full_dataset = datasets.ImageFolder(str(EUROSAT_DIR), transform=train_transform)
    print(f"[INFO] Total samples: {len(full_dataset)}")
    print(f"[INFO] Classes: {full_dataset.classes}")

    # Split into train/val/test
    total = len(full_dataset)
    train_size = int(TRAIN_SPLIT * total)
    val_size = int(VAL_SPLIT * total)
    test_size = total - train_size - val_size

    train_set, val_set, test_set = random_split(
        full_dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Override transforms for val/test sets
    val_set.dataset = datasets.ImageFolder(str(EUROSAT_DIR), transform=val_transform)
    test_set.dataset = datasets.ImageFolder(str(EUROSAT_DIR), transform=val_transform)

    # Create data loaders
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=True)

    print(f"[INFO] Train: {train_size} | Val: {val_size} | Test: {test_size}")
    return train_loader, val_loader, test_loader, full_dataset.classes


# ─────────────────────────── Model Setup ─────────────────────────────

def create_model(num_classes=10):
    """Create EfficientNet-B0 model with custom classifier head."""
    model = EfficientNet.from_pretrained('efficientnet-b0')

    # Replace the classifier head for our number of classes
    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )

    return model


# ─────────────────────────── Training Loop ───────────────────────────

def train_model():
    """Full training pipeline with early stopping and LR scheduling."""
    # Device selection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Using device: {device}")
    if device.type == "cuda":
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")

    # Download dataset
    download_eurosat()

    # Data loaders
    train_loader, val_loader, test_loader, class_names = get_data_loaders()

    # Model
    model = create_model(num_classes=len(class_names))
    model = model.to(device)
    print(f"[INFO] Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss, optimizer, scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                                      patience=2)

    # Training state
    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Training EfficientNet-B0 on EuroSAT")
    print(f"  Epochs: {NUM_EPOCHS} | Batch Size: {BATCH_SIZE} | LR: {LEARNING_RATE}")
    print(f"{'='*60}\n")

    for epoch in range(NUM_EPOCHS):
        # ── Training Phase ──
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]",
                     leave=False, ncols=100)
        for images, labels in pbar:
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

            pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{100.*correct/total:.1f}%")

        train_loss = running_loss / total
        train_acc = 100. * correct / total

        # ── Validation Phase ──
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]",
                                        leave=False, ncols=100):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

        val_loss /= val_total
        val_acc = 100. * val_correct / val_total

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # LR scheduling
        scheduler.step(val_loss)

        # Print epoch summary
        print(f"  Epoch {epoch+1:02d}/{NUM_EPOCHS} │ "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.1f}% │ "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.1f}% │ "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # ── Save Best Model ──
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_loss = val_loss
            patience_counter = 0

            checkpoint = {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "display_names": DISPLAY_NAMES,
                "class_groups": CLASS_GROUPS,
                "num_classes": len(class_names),
                "epoch": epoch + 1,
                "best_val_acc": best_val_acc,
                "best_val_loss": best_val_loss,
                "history": history,
            }
            torch.save(checkpoint, str(MODEL_PATH))
            print(f"  ✓ Saved best model (Val Acc: {val_acc:.1f}%)")
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n[INFO] Early stopping at epoch {epoch+1} (patience={PATIENCE})")
                break

    # ── Final Evaluation on Test Set ──
    print(f"\n{'='*60}")
    print(f"  Evaluating on Test Set")
    print(f"{'='*60}\n")

    # Load best model
    checkpoint = torch.load(str(MODEL_PATH), map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing", ncols=100):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Classification report
    print(classification_report(all_labels, all_preds, target_names=class_names))

    test_acc = 100. * np.sum(np.array(all_preds) == np.array(all_labels)) / len(all_labels)
    print(f"\n  ★ Test Accuracy: {test_acc:.2f}%")
    print(f"  ★ Best Val Accuracy: {best_val_acc:.2f}%")
    print(f"  ★ Model saved to: {MODEL_PATH}")

    # Save training history separately for analysis
    history_path = MODEL_DIR / "training_history.json"
    with open(str(history_path), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"  ★ Training history saved to: {history_path}")

    return model


# ─────────────────────────── Entry Point ─────────────────────────────

if __name__ == "__main__":
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   EfficientNet-B0 Training on EuroSAT Dataset          ║")
    print("║   Dynamic Environmental Monitoring System               ║")
    print("╚══════════════════════════════════════════════════════════╝")
    train_model()
