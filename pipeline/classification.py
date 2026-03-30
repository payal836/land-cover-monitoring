"""
pipeline/classification.py — EfficientNet-B0 Land Cover Classification
========================================================================
Loads the trained EfficientNet-B0 model and performs batch inference
on image patches to produce a full land cover classification map.
"""

import os
import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Tuple, Optional
from pathlib import Path

from efficientnet_pytorch import EfficientNet


# ─────────────────────────── Constants ───────────────────────────────

# Default class names (EuroSAT)
DEFAULT_CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway",
    "Industrial", "Pasture", "PermanentCrop", "Residential",
    "River", "SeaLake"
]

# Class → RGB color mapping for visualization
CLASS_COLORS = {
    "AnnualCrop":           (0.85, 0.65, 0.13),   # Gold
    "Forest":               (0.0,  0.39, 0.0),    # Dark Green
    "HerbaceousVegetation": (0.56, 0.93, 0.56),   # Light Green
    "Highway":              (0.50, 0.50, 0.50),   # Gray
    "Industrial":           (0.86, 0.08, 0.24),   # Crimson
    "Pasture":              (0.60, 0.80, 0.20),   # Yellow-Green
    "PermanentCrop":        (0.72, 0.53, 0.04),   # Dark Goldenrod
    "Residential":          (1.0,  0.27, 0.0),    # Red-Orange
    "River":                (0.25, 0.41, 0.88),   # Royal Blue
    "SeaLake":              (0.0,  0.0,  0.80),   # Dark Blue
}

# Grouped class mapping for environmental metrics
CLASS_GROUPS = {
    "Urban":      ["Highway", "Industrial", "Residential"],
    "Forest":     ["Forest"],
    "Vegetation": ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"],
    "Water":      ["River", "SeaLake"],
}

MODEL_DIR = Path("models")

FINETUNED_MODEL_PATH = MODEL_DIR / "finetuned_model.pth"
BASE_MODEL_PATH = MODEL_DIR / "efficientnet_model.pth"

# Choose model safely
if FINETUNED_MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = FINETUNED_MODEL_PATH
    print("[MODEL] Using fine-tuned model")
else:
    DEFAULT_MODEL_PATH = BASE_MODEL_PATH
    print("[MODEL] Using base model")
# ─────────────────────────── Model Loading ───────────────────────────

def load_model(model_path: str = None,
               device: Optional[torch.device] = None) -> Tuple[nn.Module, List[str], torch.device]:
    """
    Load the trained EfficientNet-B0 model from a checkpoint.

    Args:
        model_path: Path to the .pth checkpoint file
        device: Target device (auto-detected if None)

    Returns:
        Tuple of (model, class_names, device)
    """
    if model_path is None:
        model_path = str(DEFAULT_MODEL_PATH)

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            f"Train the model first: python train_model.py"
        )

    # Auto-detect device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[MODEL] Loading model from {model_path} on {device}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Get class info from checkpoint
    class_names = checkpoint.get("class_names", DEFAULT_CLASS_NAMES)
    num_classes = checkpoint.get("num_classes", len(class_names))

    # Rebuild model architecture
    model = EfficientNet.from_name('efficientnet-b0')
    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    val_acc = checkpoint.get("best_val_acc", "N/A")
    print(f"[MODEL] Loaded successfully | Classes: {num_classes} | Best Val Acc: {val_acc}")

    return model, class_names, device


# ─────────────────────────── Batch Inference ─────────────────────────

def classify_patches(model: nn.Module,
                     patches: np.ndarray,
                     device: torch.device,
                     batch_size: int = 32) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run batch inference on image patches to extract soft probabilities.

    Args:
        model: Loaded EfficientNet model (in eval mode)
        patches: Array of patches (N, H, W, C) with values in [0, 1]
        device: Compute device
        batch_size: Batch size for inference

    Returns:
        Tuple of:
            - predictions: array of class indices (N,)
            - confidences: array of confidence scores (N,)
            - probabilities: raw softmax arrays (N, num_classes)
    """
    from pipeline.preprocessing import prepare_batch

    model.eval()
    n_patches = len(patches)
    all_preds = []
    all_confs = []
    all_probs = []

    print(f"[CLASSIFY] Running inference on {n_patches} patches (batch_size={batch_size})")

    with torch.no_grad():
        for i in range(0, n_patches, batch_size):
            batch = patches[i:i + batch_size]

            # Prepare tensor
            tensor_batch = prepare_batch(batch).to(device)

            # Forward pass
            outputs = model(tensor_batch)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = torch.max(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_confs.extend(confs.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    predictions = np.array(all_preds)
    confidences = np.array(all_confs)
    probabilities = np.array(all_probs)

    print(f"[CLASSIFY] Inference complete | "
          f"Avg confidence: {confidences.mean():.3f} | "
          f"Min: {confidences.min():.3f} | Max: {confidences.max():.3f}")

    return predictions, confidences, probabilities


# ─────────────────────────── Spectral index helpers ─────────────────

def _align_index_to_shape(index_map: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Pad/crop a single-channel map to (th, tw) with top-left alignment (zeros elsewhere)."""
    h0, w0 = index_map.shape[:2]
    out = np.zeros((th, tw), dtype=np.float32)
    hc, wc = min(h0, th), min(w0, tw)
    out[:hc, :wc] = index_map[:hc, :wc].astype(np.float32)
    return out


def _normalize_spectral_to_01(x: np.ndarray) -> np.ndarray:
    """
    Map NDVI/NDWI to [0, 1] for correction weights.

    - If values look like already in [0, 1], clip only.
    - Otherwise assume roughly [-1, 1] (e.g. GEE thumbs) and use (clip(x,-1,1)+1)/2.
    """
    x = np.nan_to_num(x.astype(np.float32), nan=0.0)
    lo = float(np.nanmin(x))
    hi = float(np.nanmax(x))
    if hi <= 1.0 + 1e-5 and lo >= -1e-5:
        return np.clip(x, 0.0, 1.0)
    return np.clip((np.clip(x, -1.0, 1.0) + 1.0) * 0.5, 0.0, 1.0)


# ─────────────────────────── Map Reconstruction ──────────────────────

def reconstruct_map(probabilities: np.ndarray,
                    patch_metadata,
                    original_shape: Tuple[int, int],
                    patch_size: int,
                    stride: int,
                    grid_rows: int,
                    grid_cols: int,
                    raw_class_names: List[str] = None,
                    ndvi: Optional[np.ndarray] = None,
                    ndwi: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str]]:
    """
    Reconstruct a continuous grouped classification map using soft probabilities spanning overlapping patches.

    Returns:
        Tuple: (Class Map Array (H, W), Target Group Class Names List)
    """
    import torch
    import torchvision.transforms.functional as TF

    h, w = original_shape[:2]
    num_classes = probabilities.shape[1]

    # Accumulate probabilities and counts for overlapping regions
    prob_map = np.zeros((h, w, num_classes), dtype=np.float32)
    counts = np.zeros((h, w, 1), dtype=np.float32)

    for prob, meta in zip(probabilities, patch_metadata):
        # prob is shape (num_classes,)
        prob_map[meta.y_start:meta.y_end, meta.x_start:meta.x_end, :] += prob
        counts[meta.y_start:meta.y_end, meta.x_start:meta.x_end, 0] += 1

    # Average overlapping probabilities
    prob_map /= np.maximum(counts, 1)

    # Remap 10 default outputs down to 4 Target classes natively
    target_names = ["Urban", "Forest", "Vegetation", "Water"]
    grouped_prob_map = np.zeros((h, w, 4), dtype=np.float32)

    # Grouping using class name string matches
    if raw_class_names is None:
        raw_class_names = DEFAULT_CLASS_NAMES

    for t_idx, target in enumerate(target_names):
        member_classes = CLASS_GROUPS.get(target, [])
        for m in member_classes:
            if m in raw_class_names:
                m_idx = raw_class_names.index(m)
                grouped_prob_map[:, :, t_idx] += prob_map[:, :, m_idx]

    # STEP 5: Class Balancing
    # If one class severely dominates, apply neutralizing weights
    global_probs = np.mean(grouped_prob_map, axis=(0, 1))
    max_prob = np.max(global_probs)
    if max_prob > 0.7:
        # Inverse proportional weights scaled gracefully 
        weights = 1.0 / (global_probs + 0.1)
        weights /= np.max(weights)
        
        # Apply multiplicative weights across the overlapping arrays
        grouped_prob_map *= weights

    # Smooth the resulting soft probability grids via Gaussian Blur to remove rectangular block edges
    t_prob = torch.from_numpy(grouped_prob_map).permute(2, 0, 1).unsqueeze(0) # Shape: (1, 4, H, W)
    t_prob_smooth = TF.gaussian_blur(t_prob, kernel_size=[15, 15], sigma=[5.0, 5.0])
    smoothed_prob_map = t_prob_smooth.squeeze(0).permute(1, 2, 0).numpy()

    # NDVI / NDWI spectral correction (normalized to [0,1] before classify_image call)
    if ndvi is not None and ndwi is not None:
        print("[CORRECTION] Applied NDVI/NDWI correction")
        urban_idx = 0
        vegetation_idx = 2
        water_idx = 3

        smoothed_prob_map[:, :, vegetation_idx] *= (1.0 + ndvi)
        smoothed_prob_map[:, :, water_idx] *= (1.0 + ndwi)
        smoothed_prob_map[:, :, water_idx] *= (1.0 - np.clip(ndvi, 0.0, 1.0) * 0.5)
        smoothed_prob_map[:, :, urban_idx] *= 1.1

        smoothed_prob_map = np.clip(smoothed_prob_map, 0.0, 1.0)

    class_map = np.argmax(smoothed_prob_map, axis=2)
    confidence_map = np.max(smoothed_prob_map, axis=2)

    print(f"[CLASSIFY] Soft Reconstructed Group Map shape: {class_map.shape}")
    return class_map, target_names, confidence_map


# ─────────────────────────── Distribution ────────────────────────────

def compute_distribution(class_map: np.ndarray,
                         class_names: List[str]) -> Dict[str, float]:
    """
    Compute the percentage distribution of each class in the map.

    Args:
        class_map: 2D array of class indices
        class_names: List of class names

    Returns:
        Dict mapping class name → percentage (0–100)
    """
    total_pixels = class_map.size
    distribution = {}

    for idx, name in enumerate(class_names):
        count = np.sum(class_map == idx)
        pct = (count / total_pixels) * 100
        distribution[name] = round(pct, 2)

    return distribution


def compute_grouped_distribution(distribution: Dict[str, float]) -> Dict[str, float]:
    """
    Group fine-grained classes into broader categories.

    Groups: Urban, Forest, Vegetation, Water

    Args:
        distribution: Fine-grained class distribution

    Returns:
        Grouped distribution dict
    """
    grouped = {}
    for group_name, class_list in CLASS_GROUPS.items():
        grouped[group_name] = sum(distribution.get(c, 0) for c in class_list)

    # Ensure percentages sum to 100
    total = sum(grouped.values())
    if total > 0 and abs(total - 100) > 0.1:
        for k in grouped:
            grouped[k] = grouped[k] / total * 100

    return grouped


# ─────────────────────────── Color Map Generation ────────────────────

def class_map_to_rgb(class_map: np.ndarray,
                     class_names: List[str]) -> np.ndarray:
    """
    Convert a class index map to an RGB color image.

    Args:
        class_map: 2D array of class indices
        class_names: List of class names

    Returns:
        RGB image array (H, W, 3) with values in [0, 1]
    """
    h, w = class_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)

    for idx, name in enumerate(class_names):
        mask = class_map == idx
        color = CLASS_COLORS.get(name, (0.5, 0.5, 0.5))
        rgb[mask] = color

    return rgb


def classify_with_indices(image):
    ndvi = image[:, :, 3]
    ndwi = image[:, :, 4]

    h, w = ndvi.shape
    class_map = np.zeros((h, w), dtype=np.int32)

    for i in range(h):
        for j in range(w):
            if ndwi[i, j] > 0.1:
                class_map[i, j] = 3  # Water
            elif ndvi[i, j] > 0.5:
                class_map[i, j] = 1  # Forest
            elif ndvi[i, j] > 0.3:
                class_map[i, j] = 2  # Vegetation
            else:
                class_map[i, j] = 0  # Urban

    return class_map


# ─────────────────────────── Full Classification Pipeline ────────────

def classify_image(image: np.ndarray,
                   model_path: str = None,
                   patch_size: int = 128,
                   stride: int = 64,
                   batch_size: int = 32) -> Dict:
    """
    Complete classification pipeline: preprocess → classify → reconstruct soft map.
    """
    from pipeline.preprocessing import preprocess_image

    print("[INFO] Using NDVI-based classification (Demo Mode)")

    if image.ndim == 3 and image.shape[2] >= 5:
        grouped_class_names = ["Urban", "Forest", "Vegetation", "Water"]
        class_map = classify_with_indices(image)
        confidence_map = np.ones_like(class_map, dtype=float)

        distribution = compute_distribution(class_map, grouped_class_names)
        grouped = compute_grouped_distribution(distribution)
        rgb_map = class_map_to_rgb(class_map, grouped_class_names)

        return {
            "class_map": class_map,
            "confidence_map": confidence_map,
            "rgb_map": rgb_map,
            "distribution": distribution,
            "grouped_distribution": grouped,
            "class_names": grouped_class_names, # Re-mapped to strictly len()==4 (Urban, Forest, Vegetation, Water)
            "confidence_mean": 1.0,
            "confidence_min": 1.0,
            "predictions": np.array([], dtype=np.int64),
            "confidences": np.array([], dtype=np.float32),
            "probabilities": np.array([], dtype=np.float32),
            "method": "ndvi_demo_mode",
        }

    # Load model
    model, class_names, device = load_model(model_path)

    ndvi_aligned: Optional[np.ndarray] = None
    ndwi_aligned: Optional[np.ndarray] = None
    if image.ndim == 3 and image.shape[2] >= 5:
        ndvi_raw = image[:, :, 3].astype(np.float32)
        ndwi_raw = image[:, :, 4].astype(np.float32)
        image_rgb = image[:, :, :3]
    else:
        image_rgb = image

    # Preprocess (RGB only; indices handled below)
    patch_collection = preprocess_image(image_rgb, patch_size, stride)

    if image.ndim == 3 and image.shape[2] >= 5:
        th, tw = patch_collection.original_shape[:2]
        ndvi_aligned = _normalize_spectral_to_01(
            _align_index_to_shape(ndvi_raw, th, tw)
        )
        ndwi_aligned = _normalize_spectral_to_01(
            _align_index_to_shape(ndwi_raw, th, tw)
        )

    # Classify patches (returning probabilities now)
    predictions, confidences, probabilities = classify_patches(
        model, patch_collection.patches, device, batch_size
    )

    # Reconstruct soft map into the 4 target class groups
    class_map, grouped_class_names, confidence_map = reconstruct_map(
        probabilities,
        patch_collection.metadata,
        patch_collection.original_shape,
        patch_size,
        stride,
        patch_collection.grid_rows,
        patch_collection.grid_cols,
        raw_class_names=class_names,
        ndvi=ndvi_aligned,
        ndwi=ndwi_aligned,
    )

    # Compute distributions securely based on the 4 grouped classes now
    distribution = compute_distribution(class_map, grouped_class_names)
    grouped = compute_grouped_distribution(distribution)

    # Generate RGB map securely based on the condensed groups
    rgb_map = class_map_to_rgb(class_map, grouped_class_names)

    return {
        "class_map": class_map,
        "confidence_map": confidence_map,
        "rgb_map": rgb_map,
        "distribution": distribution,
        "grouped_distribution": grouped,
        "class_names": grouped_class_names, # Re-mapped to strictly len()==4 (Urban, Forest, Vegetation, Water)
        "confidence_mean": float(confidences.mean()),
        "confidence_min": float(confidences.min()),
        "predictions": predictions,
        "confidences": confidences,
        "probabilities": probabilities,
    }
