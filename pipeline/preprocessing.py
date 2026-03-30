"""
pipeline/preprocessing.py — Image Preprocessing & Patch Creation
=================================================================
Normalizes satellite imagery, creates patches for EfficientNet inference,
and manages patch coordinate metadata for map reconstruction.
"""

import numpy as np
from typing import List, Tuple, Dict
from dataclasses import dataclass


# Defaults: overlapping tiles (smaller context per patch + overlap → smoother maps)
DEFAULT_PATCH_SIZE = 64
DEFAULT_STRIDE = 224
# Training / classifier spatial size (train_model.py uses 224×224)
MODEL_INPUT_SIZE = 224


# ─────────────────────────── Data Classes  ───────────────────────────

@dataclass
class PatchInfo:
    """Metadata for a single image patch."""
    patch_id: int
    row: int          # Row index in the patch grid
    col: int          # Column index in the patch grid
    y_start: int      # Pixel y start in original image
    x_start: int      # Pixel x start in original image
    y_end: int        # Pixel y end in original image
    x_end: int        # Pixel x end in original image


@dataclass
class PatchCollection:
    """Collection of patches with their metadata."""
    patches: np.ndarray           # Array of patches (N, H, W, C)
    metadata: List[PatchInfo]     # Per-patch metadata
    original_shape: Tuple[int, int, int]  # Original image shape (H, W, C)
    patch_size: int               # Patch size in pixels
    stride: int                   # Stride between patches
    grid_rows: int                # Number of rows in patch grid
    grid_cols: int                # Number of cols in patch grid


# ─────────────────────────── Normalization ───────────────────────────

def normalize_image(image: np.ndarray, method: str = "minmax") -> np.ndarray:
    """
    Normalize pixel values for model input.

    Args:
        image: Raw image array (H, W, C) or (H, W)
        method: Normalization method — 'minmax' (0 to 1) or 'standard' (z-score)

    Returns:
        Normalized image array as float32
    """
    image = image.astype(np.float32)

    if method == "minmax":
        # STEP 4: Normalization (Ensure input matches training)
        # Directly scaling input array values / 255.0 to adhere strictly to bounds
        if np.nanmax(image) > 1.0:
            image = image / 255.0
        
        # Clip to ensure validity and handle any odd outliers
        image = np.clip(image, 0.0, 1.0)
                
        # Fill any remaining NaNs with 0 to prevent model issues
        image = np.nan_to_num(image, nan=0.0)

    elif method == "standard":
        # Z-score normalization (ImageNet stats)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        if image.ndim == 3 and image.shape[2] == 3:
            # First normalize to [0, 1]
            for c in range(3):
                ch = image[:, :, c]
                c_min, c_max = ch.min(), ch.max()
                if c_max - c_min > 0:
                    image[:, :, c] = (ch - c_min) / (c_max - c_min)
            # Then apply ImageNet normalization
            image = (image - mean) / std

    else:
        raise ValueError(f"Unknown normalization method: {method}")

    return image


# ─────────────────────────── Patch Creation ──────────────────────────

def create_patches(image: np.ndarray,
                   patch_size: int = DEFAULT_PATCH_SIZE,
                   stride: int = DEFAULT_STRIDE) -> PatchCollection:
    """
    Split an image into overlapping patches for model inference.

    If the image is smaller than patch_size, it is padded up.
    Bottom/right may be zero-padded so (H−patch_size) and (W−patch_size) align
    with stride for consistent tiling. Overlapping patch probabilities are
    averaged downstream (unchanged).

    Args:
        image: Normalized image array (H, W, C) with values in [0, 1]
        patch_size: Spatial crop size before optional resize to MODEL_INPUT_SIZE
        stride: Step between patch origins (must be < patch_size for overlap)

    Returns:
        PatchCollection with patches and metadata
    """
    if stride >= patch_size:
        print("⚠️ Warning: No overlap. Reducing stride to patch_size // 2")
        stride = max(1, patch_size // 2)

    h, w = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    if image.ndim == 2:
        image = image[:, :, np.newaxis]

    # Ensure image is at least patch_size in each dimension
    if h < patch_size or w < patch_size:
        new_h = max(h, patch_size)
        new_w = max(w, patch_size)
        padded = np.zeros((new_h, new_w, channels), dtype=image.dtype)
        padded[:h, :w, :] = image
        image = padded
        h, w = new_h, new_w

    # Pad bottom/right so sliding windows tile cleanly (full coverage)
    if h > patch_size:
        pad_h = (stride - ((h - patch_size) % stride)) % stride
    else:
        pad_h = 0
    if w > patch_size:
        pad_w = (stride - ((w - patch_size) % stride)) % stride
    else:
        pad_w = 0

    if pad_h > 0 or pad_w > 0:
        new_img = np.zeros((h + pad_h, w + pad_w, channels), dtype=image.dtype)
        new_img[:h, :w, :] = image
        image = new_img
        h, w = image.shape[:2]

    # Calculate grid dimensions
    grid_rows = max(1, (h - patch_size) // stride + 1)
    grid_cols = max(1, (w - patch_size) // stride + 1)

    # Extra row/col if last window does not reach bottom-right edge
    if (grid_rows - 1) * stride + patch_size < h:
        grid_rows += 1
    if (grid_cols - 1) * stride + patch_size < w:
        grid_cols += 1

    print(f"[PREPROCESS] patch_size={patch_size}, stride={stride}, image shape after pad=({h}, {w})")

    patches = []
    metadata = []
    patch_id = 0

    for row in range(grid_rows):
        for col in range(grid_cols):
            y_start = min(row * stride, h - patch_size)
            x_start = min(col * stride, w - patch_size)
            y_end = y_start + patch_size
            x_end = x_start + patch_size

            patch = image[y_start:y_end, x_start:x_end, :]

            # STEP 3: Remove low-information patches
            if np.std(patch) < 0.02:
                continue

            patches.append(patch)

            metadata.append(PatchInfo(
                patch_id=patch_id,
                row=row,
                col=col,
                y_start=y_start,
                x_start=x_start,
                y_end=y_end,
                x_end=x_end,
            ))
            patch_id += 1

    print(f"Total patches: {len(patches)}")
    patches_array = np.array(patches, dtype=np.float32)

    print(f"[PREPROCESS] Created {len(patches)} patches "
          f"({grid_rows}×{grid_cols} grid, size={patch_size}, stride={stride})")

    return PatchCollection(
        patches=patches_array,
        metadata=metadata,
        original_shape=(h, w, channels),
        patch_size=patch_size,
        stride=stride,
        grid_rows=grid_rows,
        grid_cols=grid_cols,
    )


# ─────────────────────────── Batch Preparation ───────────────────────

def prepare_batch(patches: np.ndarray) -> "torch.Tensor":
    """
    Convert patch array to PyTorch tensor ready for model inference.

    Crops smaller than MODEL_INPUT_SIZE are bilinearly resized to 224×224 to
    match EfficientNet training in train_model.py. Then ImageNet normalization
    and HWC → CHW.

    Args:
        patches: Array of shape (N, H, W, C) with values in [0, 1]

    Returns:
        PyTorch tensor of shape (N, C, H, W), normalized
    """
    import torch
    from PIL import Image

    # Ensure 3 channels
    if patches.shape[-1] == 1:
        patches = np.repeat(patches, 3, axis=-1)
    elif patches.shape[-1] > 3:
        patches = patches[:, :, :, :3]

    ph, pw = patches.shape[1], patches.shape[2]
    if ph != MODEL_INPUT_SIZE or pw != MODEL_INPUT_SIZE:
        n = patches.shape[0]
        resized = np.zeros(
            (n, MODEL_INPUT_SIZE, MODEL_INPUT_SIZE, 3), dtype=np.float32
        )
        for i in range(n):
            p = np.clip(patches[i], 0.0, 1.0)
            pil_img = Image.fromarray((p * 255.0).astype(np.uint8))
            pil_r = pil_img.resize(
                (MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), Image.BILINEAR
            )
            resized[i] = np.asarray(pil_r).astype(np.float32) / 255.0
        patches = resized

    # ImageNet normalization constants
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 1, 3)

    # Normalize
    normalized = (patches - mean) / std

    # HWC → CHW
    normalized = normalized.transpose(0, 3, 1, 2)

    return torch.tensor(normalized, dtype=torch.float32)


# ─────────────────────────── Resize Utility ──────────────────────────

def resize_image(image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    """
    Resize image using bilinear interpolation (numpy-based).

    Args:
        image: Input image (H, W, C) or (H, W)
        target_size: (target_height, target_width)

    Returns:
        Resized image
    """
    from PIL import Image

    if image.ndim == 2:
        pil_img = Image.fromarray((image * 255).astype(np.uint8), mode='L')
    else:
        # Ensure [0, 255] range
        if image.max() <= 1.0:
            img_uint8 = (image * 255).astype(np.uint8)
        else:
            img_uint8 = image.astype(np.uint8)
        pil_img = Image.fromarray(img_uint8)

    resized = pil_img.resize((target_size[1], target_size[0]), Image.BILINEAR)
    result = np.array(resized).astype(np.float32) / 255.0

    return result


# ─────────────────────────── Full Preprocessing ──────────────────────

def preprocess_image(image: np.ndarray,
                     patch_size: int = DEFAULT_PATCH_SIZE,
                     stride: int = DEFAULT_STRIDE) -> PatchCollection:
    """
    Complete preprocessing pipeline: normalize + patch.

    Args:
        image: Raw satellite image array
        patch_size: Patch size for EfficientNet
        stride: Stride between patches

    Returns:
        PatchCollection ready for classification
    """
    # Step 1: Normalize
    normalized = normalize_image(image, method="minmax")

    # Step 2: Ensure 3 channels
    if normalized.ndim == 2:
        normalized = np.stack([normalized] * 3, axis=-1)
    elif normalized.shape[2] == 1:
        normalized = np.repeat(normalized, 3, axis=-1)
    elif normalized.shape[2] > 3:
        normalized = normalized[:, :, :3]

    # Step 3: Create patches
    patch_collection = create_patches(normalized, patch_size, stride)

    return patch_collection
