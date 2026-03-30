import os
try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
import numpy as np
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from efficientnet_pytorch import EfficientNet

# ========================= CONFIG =========================

MODEL_PATH = "models/efficientnet_model.pth"
NEW_MODEL_PATH = "models/finetuned_model.pth"

DATASET_DIR = Path("gee_dataset")

PATCH_SIZE = 224
STRIDE = 112

BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Must match the 10 EuroSAT class names used by `pipeline/classification.py`.
CLASSES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake",
]

# ========================= IMPORT YOUR GEE =========================

from pipeline.data_fetch import fetch_satellite_image
from utils.geolocation import get_location_info

# ========================= PATCH EXTRACTION =========================

def create_patches(image):
    patches = []
    h, w, _ = image.shape

    for y in range(0, h - PATCH_SIZE + 1, STRIDE):
        for x in range(0, w - PATCH_SIZE + 1, STRIDE):
            patch = image[y:y+PATCH_SIZE, x:x+PATCH_SIZE]
            patches.append(patch)

    return patches


# ========================= DATASET LOADING =========================

class GEEDataset(Dataset):
    def __init__(self, root: Path, classes, transform=None):
        self.root = Path(root)
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform
        self.samples = []

        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
        for cls in self.classes:
            cls_dir = self.root / cls
            if not cls_dir.exists():
                continue
            for p in cls_dir.iterdir():
                if p.is_file() and p.suffix.lower() in exts:
                    self.samples.append((p, self.class_to_idx[cls]))

        if len(self.samples) == 0:
            raise FileNotFoundError(f"No training images found under {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, y

# ========================= AUTO LABEL (IMPROVED) =========================

def auto_label(patch):
    ndvi = patch[:, :, 3]
    ndwi = patch[:, :, 4]

    ndvi_mean = np.mean(ndvi)
    ndwi_mean = np.mean(ndwi)

    # Heuristic mapping from NDVI/NDWI to the existing 10 EuroSAT classes.
    # This is intentionally simple: it preserves the intent (NDVI/NDWI-driven labels)
    # while keeping label names compatible with the project classifier.
    if ndwi_mean > 0.1:
        # Water-like pixels
        return "SeaLake" if ndvi_mean < 0.2 else "River"

    if ndvi_mean > 0.42:
        return "Forest"
    if ndvi_mean > 0.37:
        return "HerbaceousVegetation"
    if ndvi_mean > 0.30:
        return "AnnualCrop"
    if ndvi_mean > 0.23:
        return "Pasture"
    if ndvi_mean > 0.15:
        return "PermanentCrop"

    # Urban-like pixels
    if ndvi_mean < 0.08:
        return "Industrial"
    if ndvi_mean < 0.12:
        return "Highway"
    return "Residential"

# ========================= DATASET CREATION =========================

def generate_dataset():
    print("[INFO] Generating GEE dataset...")

    locations = [
        "Mumbai, India",
        "Delhi, India",
        "Chennai, India",
        "Bangalore, India",
        "Hyderabad, India",
        "Kolkata, India",
        "Pune, India",
        "Ahmedabad, India",
        "Jaipur, India",
        "Lucknow, India",
        "Surat, India",
        "Kanpur, India",
        "Nagpur, India",
        "Indore, India",
        "Thane, India"
    ]

    years = [2015, 2018, 2021, 2023]
    DATASET_DIR.mkdir(exist_ok=True)

    for cls in CLASSES:
        (DATASET_DIR / cls).mkdir(exist_ok=True)

    count = 0

    for location in locations:
        loc_info = get_location_info(location)
        bbox = loc_info["bbox"]

        for year in years:
            print(f"[INFO] Fetching {location} {year}")

            image, _ = fetch_satellite_image(
                bbox,
                f"{year}-01-01",
                f"{year}-12-31",
                use_indices=True
            )

            patches = create_patches(image)

            for patch in patches:
                label = auto_label(patch)

                rgb_patch = (patch[:, :, :3] * 255).astype(np.uint8)

                filename = DATASET_DIR / label / f"{label}_{count}.jpg"
                if cv2 is not None:
                    # OpenCV expects BGR input
                    bgr_patch = rgb_patch[:, :, ::-1]
                    cv2.imwrite(str(filename), bgr_patch)
                else:
                    # PIL expects RGB
                    Image.fromarray(rgb_patch).save(str(filename), format="JPEG")

                count += 1

    print(f"[INFO] Dataset created with {count} patches")

# ========================= MODEL =========================

def create_model():
    model = EfficientNet.from_pretrained("efficientnet-b0")

    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, len(CLASSES)),
    )

    return model

# ========================= LOAD PRETRAINED =========================

def load_pretrained(model):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except:
        model.load_state_dict(checkpoint)

    print("[INFO] Loaded pretrained model")

# ========================= TRAIN =========================

def train():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    dataset = GEEDataset(DATASET_DIR, CLASSES, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = create_model()
    load_pretrained(model)

    model = model.to(DEVICE)

    # Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze classifier
    for param in model._fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model._fc.parameters(), lr=LR)

    # Class weights from observed dataset distribution (helps imbalance).
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for _, y in dataset.samples:
        counts[y] += 1
    weights = (counts.sum() / np.maximum(counts, 1)).astype(np.float32)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    print("[INFO] Fine-tuning started...")

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = 100.0 * correct / max(1, total)
        print(f"Epoch {epoch+1}/{EPOCHS} Loss: {total_loss:.4f} | Train Acc: {acc:.2f}%")

    # Save in the same checkpoint format expected by `pipeline/classification.py`.
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "class_names": CLASSES,
        "num_classes": len(CLASSES),
    }
    torch.save(checkpoint, NEW_MODEL_PATH)
    print(f"[INFO] Saved model → {NEW_MODEL_PATH}")

# ========================= MAIN =========================

if __name__ == "__main__":
    generate_dataset()
    train()