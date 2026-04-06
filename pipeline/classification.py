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

# Colors are now dynamically loaded from utils.visualization 
# to ensure unified mapping across the pipeline.

# Grouped class mapping for environmental metrics
CLASS_GROUPS = {
    "Urban":      ["Highway", "Industrial", "Residential"],
    "Forest":     ["Forest"],
    "Vegetation": ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"],
    "Water":      ["River", "SeaLake"],
}

MODEL_DIR = Path("models")

MS_MODEL_PATH = MODEL_DIR / "model_ms.pth"
FINETUNED_MODEL_PATH = MODEL_DIR / "finetuned_model.pth"
BASE_MODEL_PATH = MODEL_DIR / "efficientnet_model.pth"

# Choose model safely
if MS_MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = MS_MODEL_PATH
    print("[MODEL] Using full 13-channel Multispectral Model")
elif FINETUNED_MODEL_PATH.exists():
    DEFAULT_MODEL_PATH = FINETUNED_MODEL_PATH
    print("[MODEL] Using old RGB fine-tuned model (WARNING: May crash on MS input)")
else:
    DEFAULT_MODEL_PATH = BASE_MODEL_PATH
    print("[MODEL] Using old RGB base model (WARNING: May crash on MS input)")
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
    from torchvision.models import efficientnet_b0
    model = efficientnet_b0(weights=None)
    
    # DETECT CHANNEL COUNT FROM CHECKPOINT
    # Check the weight shape of the first convolution layer
    first_conv_weight = checkpoint["model_state_dict"].get("features.0.0.weight")
    if first_conv_weight is not None:
        checkpoint_channels = first_conv_weight.shape[1]
        print(f"[MODEL] Detected {checkpoint_channels} channels in checkpoint")
    else:
        checkpoint_channels = 3 # Fallback
        print("[MODEL] Could not detect channels, falling back to 3")

    # Modify first layer for correct channel count
    model.features[0][0] = nn.Conv2d(
        checkpoint_channels, 32, kernel_size=3, stride=2, padding=1, bias=False
    )
    
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2, inplace=True),
        nn.Linear(1280, 10)
    )

    # Load trained weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    val_acc = checkpoint.get("best_val_acc", "N/A")
    print(f"[MODEL] Loaded successfully | Channels: {checkpoint_channels} | Classes: {num_classes} | Best Val Acc: {val_acc}")

    return model, class_names, device


# ─────────────────────────── Batch Inference ─────────────────────────

def classify_patches(model: nn.Module,
                     patches: np.ndarray,
                     device: torch.device,
                     batch_size: int = 32,
                     temperature: float = 1.5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run batch inference on image patches with Temperature Scaling for calibration.

    Args:
        model: Loaded EfficientNet model (in eval mode)
        patches: Array of patches (N, H, W, C) with values in [0, 1]
        device: Compute device
        batch_size: Batch size for inference
        temperature: Scaling factor for softmax (T > 1.0 softenes probabilities)

    Returns:
        Tuple of (predictions, confidences, probabilities)
    """
    from pipeline.preprocessing import prepare_batch

    model.eval()
    n_patches = len(patches)
    all_preds = []
    all_confs = []
    all_probs = []

    print(f"[CLASSIFY] Running calibrated inference (T={temperature}) on {n_patches} patches")

    with torch.no_grad():
        for i in range(0, n_patches, batch_size):
            batch = patches[i:i + batch_size]

            # Prepare tensor
            tensor_batch = prepare_batch(batch).to(device)

            # Forward pass
            logits = model(tensor_batch)
            
            # Apply Temperature Scaling for realistic uncertainty maps
            probs = torch.softmax(logits / temperature, dim=1)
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


# ─────────────────────────── HD Reconstruction Helpers ───────────────

def _get_sharp_weight_kernel(size: int) -> np.ndarray:
    """Create a 2D sharp weight kernel (mostly flat, small edge falloff) for blending."""
    kernel = np.ones((size, size), dtype=np.float32)
    # Apply a very small edge falloff to avoid grid artifacts
    edge_width = max(1, int(size * 0.1))
    for i in range(edge_width):
        weight = (i + 1) / (edge_width + 1)
        kernel[i, :] *= weight
        kernel[-i-1, :] *= weight
        kernel[:, i] *= weight
        kernel[:, -i-1] *= weight
    return kernel


# ─────────────────────────── Elite Research Refinement ───────────────

def calculate_ndvi(image: np.ndarray) -> np.ndarray:
    """Calculate NDVI from 13-band Sentinel-2 (B4/B8)."""
    if image.shape[2] < 8:
        return np.zeros(image.shape[:2], dtype=np.float32)
    red = image[:, :, 3].astype(np.float32)
    nir = image[:, :, 7].astype(np.float32)
    ndvi = (nir - red) / (nir + red + 1e-6)
    return np.clip(ndvi, -1.0, 1.0)


def calculate_ndwi(image: np.ndarray) -> np.ndarray:
    """Calculate NDWI from 13-band Sentinel-2 (B3/B8)."""
    if image.shape[2] < 8:
        return np.zeros(image.shape[:2], dtype=np.float32)
    green = image[:, :, 2].astype(np.float32)
    nir = image[:, :, 7].astype(np.float32)
    ndwi = (green - nir) / (green + nir + 1e-6)
    return np.clip(ndwi, -1.0, 1.0)


def calculate_ndbi(image: np.ndarray) -> np.ndarray:
    """Calculate NDBI (Building Index) from 13-band Sentinel-2 (B11/B8)."""
    if image.shape[2] < 12:
        return np.zeros(image.shape[:2], dtype=np.float32)
    swir = image[:, :, 11].astype(np.float32)
    nir = image[:, :, 7].astype(np.float32)
    ndbi = (swir - nir) / (swir + nir + 1e-6)
    return np.clip(ndbi, -1.0, 1.0)


def calculate_shadow_mask(image: np.ndarray, 
                          threshold: float = 0.08) -> np.ndarray:
    """
    Detect topographic and building shadows.
    Shadows have very low reflectance across all visible and NIR bands.
    """
    # Use intensity as the primary detector
    # (B2+B3+B4)/3
    visible_mean = np.mean(image[:, :, 1:4], axis=-1)
    # NIR is also suppressed in shadows
    nir = image[:, :, 7] if image.shape[2] >= 8 else visible_mean
    
    shadow_mask = (visible_mean < threshold) & (nir < (threshold * 1.5))
    return shadow_mask


def apply_spectral_refinement(class_map: np.ndarray, 
                              image: np.ndarray, 
                              class_names: List[str]) -> np.ndarray:
    """
    Use NDVI to sanity-check Forest vs Urban predictions.
    If NDVI < 0.2, the pixel cannot be 'Forest' or 'Vegetation'.
    """
    if image.shape[2] < 8:
        return class_map
        
    ndvi = calculate_ndvi(image)
    refined_map = class_map.copy()
    
    # Identify indices
    urban_idx = class_names.index("Urban") if "Urban" in class_names else 0
    forest_idx = class_names.index("Forest") if "Forest" in class_names else -1
    veg_idx = class_names.index("Vegetation") if "Vegetation" in class_names else -1
    
    # Guardrail: Low NDVI cannot be dense vegetation
    # Standard research thresholds: NDVI < 0.15 is typically non-vegetated (Urban/Barren)
    mask_low_life = (ndvi < 0.15)
    if forest_idx != -1:
        # LOW-THRESHOLD UPGRADE: Bangalore canopy often sits at 0.35-0.5
        # We only force it back to Urban if NDVI is VERY low (e.g. concrete)
        refined_map[(refined_map == forest_idx) & (ndvi < 0.25)] = urban_idx
    if veg_idx != -1:
        refined_map[(refined_map == veg_idx) & mask_low_life] = urban_idx
        
    return refined_map


def enforce_temporal_consistency(map_t1: np.ndarray, 
                                map_t2: np.ndarray, 
                                class_names: List[str],
                                confidence_map: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Refined Temporal Consistency: SOFT RULE.
    If T1 was Urban, allow T2 to change if the new prediction is highly confident.
    """
    urban_idx = class_names.index("Urban") if "Urban" in class_names else -1
    if urban_idx == -1: return map_t2
        
    forest_idx = class_names.index("Forest") if "Forest" in class_names else -1
    veg_idx = class_names.index("Vegetation") if "Vegetation" in class_names else -1
    
    consistency_mask = (map_t1 == urban_idx)
    
    # 🧪 SCIENTIFIC UPGRADE: Confident Change Detection
    # If the model is > 70% sure of the change, we trust the model over the "Urban is Permanent" rule.
    if confidence_map is not None:
        confident_change = (confidence_map > 0.7)
        # We only enforce permanence on pixels where the model is UNCERTAIN (< 70%)
        enforce_mask = consistency_mask & (~confident_change)
    else:
        enforce_mask = consistency_mask

    refined_t2 = map_t2.copy()
    
    if forest_idx != -1:
        refined_t2[enforce_mask & (map_t2 == forest_idx)] = urban_idx
    if veg_idx != -1:
        refined_t2[enforce_mask & (map_t2 == veg_idx)] = urban_idx
        
    return refined_t2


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
                    ndwi: Optional[np.ndarray] = None,
                    ndbi: Optional[np.ndarray] = None,
                    shadow_mask: Optional[np.ndarray] = None,
                    data_mask: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[str], np.ndarray]:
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
    weight_map = np.zeros((h, w, 1), dtype=np.float32)

    # Use a Sharp Weight Kernel for high-fidelity reconstruction
    # instead of a smooth Gaussian that causes "blobs"
    g_kernel = _get_sharp_weight_kernel(patch_size)

    for prob, meta in zip(probabilities, patch_metadata):
        # Calculate how many pixels are actually being assigned (clipping if at img edge)
        h_avail = min(meta.y_end, h) - meta.y_start
        w_avail = min(meta.x_end, w) - meta.x_start
        
        y_slice = slice(meta.y_start, meta.y_start + h_avail)
        x_slice = slice(meta.x_start, meta.x_start + w_avail)
        
        # Weighted accumulation: prob is (num_classes,)
        # Slice the Gaussian kernel to match the available space
        kernel_clipped = g_kernel[:h_avail, :w_avail]
        weighted_prob = prob[np.newaxis, np.newaxis, :] * kernel_clipped[:, :, np.newaxis]
        
        prob_map[y_slice, x_slice, :] += weighted_prob
        weight_map[y_slice, x_slice, 0] += kernel_clipped

    # Divide probabilities by accumulated weights for smooth blending
    prob_map /= np.maximum(weight_map, 1e-6)

    # 🧪 SCIENTIFIC UPGRADE: Balanced Group Contribution
    # Instead of summing, we use the MEAN probability of constituent classes.
    # This prevents 'Urban dominance' caused by having 3 constituent sub-classes.
    target_names = ["Urban", "Forest", "Vegetation", "Water"]
    grouped_prob_map = np.zeros((h, w, 4), dtype=np.float32)

    if raw_class_names is None:
        raw_class_names = DEFAULT_CLASS_NAMES

    for t_idx, target in enumerate(target_names):
        members = CLASS_GROUPS.get(target, [])
        member_indices = [raw_class_names.index(m) for m in members if m in raw_class_names]
        
        if member_indices:
            # Select relevant channels and compute mean across them
            sub_probs = prob_map[:, :, member_indices]
            grouped_prob_map[:, :, t_idx] = np.mean(sub_probs, axis=2)

    # STEP 5: Data-Aware Edge Trimming (BEFORE smoothing to avoid color bleed)
    if data_mask is not None:
        if data_mask.shape[:2] == grouped_prob_map.shape[:2]:
            # Force probability to zero for no-data areas
            grouped_prob_map[~data_mask] = 0.0

    # RESEARCH UPGRADE: No heavy Gaussian Blur on probability maps.
    # We rely on soft probability accumulation and spatial denoising later.
    # Instead of blurring the whole map, we just use the accumulated soft probabilities.
    smoothed_prob_map = grouped_prob_map.copy()

    # NEW: Surgical Edge Cleanup (Post-reconstruction validation)
    # Pixels that didn't receive enough "weight" or are zero-data are excluded
    valid_mask = (weight_map[:, :, 0] > 0.1) # Minimum 10% overlap coverage
    
    if data_mask is not None:
        if data_mask.shape[:2] == valid_mask.shape:
            valid_mask = valid_mask & data_mask

    # PIXEL-WISE SPECTRAL OVERRIDE (ELITE RESEARCH UPGRADE)
    # We use the 10m-resolution spectral maps to "carve out" certain classes
    # where physical measurements (NDVI/NDWI) are superior to patch-level DL predictions.
    
    # PIXEL-WISE SPECTRAL OVERRIDE
    class_map = np.argmax(grouped_prob_map, axis=2)
    confidence_map = np.max(grouped_prob_map, axis=2)
    
    # 🌑 SHADOW DETECTION & PENALTY
    # Reduce confidence for shadow pixels to acknowledge spectral ambiguity
    if shadow_mask is not None:
        # Align shadow mask to resolution if needed (already aligned in classify_image)
        confidence_map[shadow_mask] *= 0.5
        # Optional: ensure shadow pixels aren't confidently Water unless NDWI is extreme
        water_idx = target_names.index("Water") if "Water" in target_names else -1
        if water_idx != -1:
            class_map[shadow_mask & (class_map == water_idx) & (ndwi < 0.45)] = -1 # Mark as uncertain/shadow

    if ndwi is not None:
        water_idx = target_names.index("Water") if "Water" in target_names else -1
        if water_idx != -1:
            class_map[ndwi > 0.6] = water_idx 

    if ndvi is not None:
        forest_idx = target_names.index("Forest") if "Forest" in target_names else -1
        urban_idx = target_names.index("Urban") if "Urban" in target_names else -1
        if forest_idx != -1:
            class_map[ndvi > 0.40] = forest_idx
        if urban_idx != -1:
            # Building Verification: High building index NDBI helps separate barren rock
            if ndbi is not None:
                is_built = (ndvi < 0.2) & (ndbi > 0.05)
                class_map[is_built] = urban_idx
            else:
                class_map[(class_map == forest_idx) & (ndvi < 0.2)] = urban_idx

    if valid_mask is not None:
        class_map[~valid_mask] = -1
        confidence_map[~valid_mask] = 0.0

    print(f"[CLASSIFY] Upgraded Map Reconstruction Complete | Mean Confidence: {confidence_map.mean():.3f}")
    return class_map, target_names, confidence_map


# ─────────────────────────── Denoising ───────────────────────────────

def denoise_map(class_map: np.ndarray, size: int = 3) -> np.ndarray:
    """
    Apply a Modal Filter (Majority Filter) to remove 'salt and pepper' noise
    from the classification map while preserving boundaries.
    """
    from scipy import stats
    from scipy.ndimage import generic_filter
    
    def modal_func(window):
        # Ignore masked pixels (-1) if possible
        valid = window[window >= 0]
        if len(valid) == 0: return -1
        mode_val = stats.mode(valid, keepdims=False).mode
        return mode_val

    # Apply a 3x3 modal filter to clean up 'speckles'
    denoised = generic_filter(class_map, modal_func, size=size)
    return denoised.astype(class_map.dtype)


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
    # Exclude invalid pixels (-1) from percentage distribution
    total_pixels = np.sum(class_map != -1)
    if total_pixels == 0:
        total_pixels = 1  # prevent div by zero
        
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

    from utils.visualization import CLASS_COLORS as VIS_COLORS, GROUP_COLORS
    
    for idx, name in enumerate(class_names):
        mask = class_map == idx
        if name in VIS_COLORS:
            color = VIS_COLORS[name]["rgb"]
        elif name in GROUP_COLORS:
            color = GROUP_COLORS[name]["rgb"]
        else:
            color = (0.5, 0.5, 0.5)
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

    print("[MODEL] Running MS model inference")

    # Load model
    model, class_names, device = load_model(model_path)

    ndvi_aligned: Optional[np.ndarray] = None
    ndwi_aligned: Optional[np.ndarray] = None
    ndbi_aligned: Optional[np.ndarray] = None
    shadow_mask_aligned: Optional[np.ndarray] = None
    
    if image.ndim == 3 and image.shape[2] >= 11:
        ndvi_raw = calculate_ndvi(image)
        ndwi_raw = calculate_ndwi(image)
        ndbi_raw = calculate_ndbi(image)
        shadow_raw = calculate_shadow_mask(image)

    # NEW: Data Masking for surgical edge cleanup
    # Identify pixels that are not zero across all bands (real data areas)
    # Using a 0.5% threshold (5e-3) to catch dark shadow artifacts/no-data
    data_mask = (np.mean(np.abs(image), axis=-1) > 0.005)

    # Preprocess full multi-channel image
    patch_collection = preprocess_image(image, patch_size, stride)

    if image.ndim == 3 and image.shape[2] >= 11:
        th, tw = patch_collection.original_shape[:2]
        ndvi_aligned = _align_index_to_shape(ndvi_raw, th, tw)
        ndwi_aligned = _align_index_to_shape(ndwi_raw, th, tw)
        ndbi_aligned = _align_index_to_shape(ndbi_raw, th, tw)
        shadow_mask_aligned = (_align_index_to_shape(shadow_raw.astype(float), th, tw) > 0.5)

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
        ndbi=ndbi_aligned,
        shadow_mask=shadow_mask_aligned,
        data_mask=data_mask
    )

    # 💎 Step A: Spatial Majority Denoising (Clarity Upgrade)
    # This removes 'speckle' noise from the DL patch predictions.
    class_map = denoise_map(class_map, size=3)

    # 🚀 Step B: Spectral-Guided Refinement (Elite Research Upgrade)
    # Applied AFTER denoising so that high-resolution tree clusters (10m) 
    # are not 'smothered' by the 64m-patch spatial smoothing.
    class_map = apply_spectral_refinement(class_map, image, grouped_class_names)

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
