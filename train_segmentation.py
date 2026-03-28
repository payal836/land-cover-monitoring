"""
train_segmentation.py — Train Semantic Segmentation Model
=========================================================
Trains Option A (U-Net) or Option B (DeepLabV3) models for pixel-level 
land cover classification.

Usage:
  python train_segmentation.py --model unet --epochs 25
  python train_segmentation.py --model deeplabv3 --epochs 50
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from pathlib import Path
import numpy as np
import argparse
from tqdm import tqdm

from models.segmentation import get_segmentation_model, UNet

# ────────────────────────────────────────────────────────────────────────
# Segmentation Dataset Loader Template
# ────────────────────────────────────────────────────────────────────────

class LandCoverSegmentationDataset(Dataset):
    """
    Standard PyTorch Dataset for Pixel-wise Semantic Segmentation.
    Expects input images and their corresponding mask images 
    where mask pixel values = class IDs (0=Urban, 1=Forest, 2=Vegetation, 3=Water).
    """
    def __init__(self, images_dir: str, masks_dir: str, transform=None):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        
        # Mapping aligned filenames
        self.image_files = sorted(list(self.images_dir.glob("*.jpg")))
        self.mask_files = sorted(list(self.masks_dir.glob("*.png")))
        
        self.transform = transform
        
        if len(self.image_files) == 0:
            print(f"Warning: No images found in {images_dir}.")
        
    def __len__(self):
        return len(self.image_files)
        
    def __getitem__(self, idx):
        from PIL import Image
        image_path = self.image_files[idx]
        mask_path = self.mask_files[idx]
        
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        
        if self.transform:
            image = self.transform(image)
            
        # For CrossEntropyLoss, masks must be LongTensors containing the class index
        mask_tensor = torch.tensor(np.array(mask), dtype=torch.long)
        return image, mask_tensor


# ────────────────────────────────────────────────────────────────────────
# Training Loop
# ────────────────────────────────────────────────────────────────────────

def train_model(model_type='unet', epochs=25, batch_size=8, lr=1e-3, data_dir="data/segmentation"):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 1. Initialize Network
    model = get_segmentation_model(model_type, num_classes=4).to(device)
    
    # 2. Setup Data
    # Add data augments as necessary (ensure masks undergo identical spatial transforms)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    
    train_dir = Path(data_dir) / "train"
    val_dir = Path(data_dir) / "val"
    
    train_dataset = LandCoverSegmentationDataset(train_dir/"images", train_dir/"masks", transform)
    val_dataset = LandCoverSegmentationDataset(val_dir/"images", val_dir/"masks", transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # If the user hasn't populated the mask dataset yet, bail out cleanly
    if len(train_dataset) == 0:
        print("❌ Dataset not found. Please place your images/masks in data/segmentation/train")
        print("   Exiting training pipeline.")
        return

    # 3. Optimization Setup
    # Segmentation uses standard CrossEntropyLoss applied across all spatial pixels natively
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=3, verbose=True)

    # 4. Training Execution
    best_loss = float('inf')
    save_path = Path("models") / f"{model_type}_segmentation_model.pth"
    save_path.parent.mkdir(exist_ok=True)

    print(f"🚀 Starting {model_type.upper()} Sector-Level Segmenting Engine for {epochs} Epochs")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for inputs, masks in progress:
            inputs, masks = inputs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            
            # DeepLabV3 returns an OrderedDict containing 'out' and 'aux'
            if isinstance(outputs, dict):
                logits = outputs['out']
            else:
                logits = outputs
                
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            progress.set_postfix({"loss": loss.item()})
            
        avg_train_loss = train_loss / len(train_dataset)
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, masks in val_loader:
                inputs, masks = inputs.to(device), masks.to(device)
                outputs = model(inputs)
                
                logits = outputs['out'] if isinstance(outputs, dict) else outputs
                loss = criterion(logits, masks)
                val_loss += loss.item() * inputs.size(0)
                
        avg_val_loss = val_loss / len(val_dataset)
        scheduler.step(avg_val_loss)
        
        print(f"📊 Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        # Checkpoint Best Model
        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            state = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': best_loss,
                'class_names': ["Urban", "Forest", "Vegetation", "Water"],
                'model_type': model_type
            }
            torch.save(state, save_path)
            print(f"💾 Saved new best model to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Semantic Segmentation Networks")
    parser.add_argument("--model", type=str, default="unet", choices=["unet", "deeplabv3"])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data_dir", type=str, default="data/segmentation")
    args = parser.parse_args()
    
    train_model(args.model, args.epochs, args.batch_size, args.lr, args.data_dir)
