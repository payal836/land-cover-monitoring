"""
pipeline/transition_analysis.py — Temporal Change Detection
=============================================================
Compares land cover maps from two time periods to detect
transitions, build transition matrices, and identify major changes.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional


# ─────────────────────────── Transition Matrix ───────────────────────

def compute_transition_matrix(map_t1: np.ndarray,
                              map_t2: np.ndarray,
                              num_classes: int) -> np.ndarray:
    """
    Compute the raw transition matrix between two classification maps.

    T[i][j] = number of pixels that changed from class i (in T1) to class j (in T2)

    Args:
        map_t1: Classification map at time T1 (H, W) of class indices
        map_t2: Classification map at time T2 (H, W) of class indices
        num_classes: Total number of classes

    Returns:
        Transition matrix of shape (num_classes, num_classes)
    """
    assert map_t1.shape == map_t2.shape, \
        f"Map shapes must match: {map_t1.shape} vs {map_t2.shape}"

    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    for i in range(num_classes):
        for j in range(num_classes):
            matrix[i, j] = np.sum((map_t1 == i) & (map_t2 == j))

    total = matrix.sum()
    print(f"[TRANSITION] Total pixels analyzed: {total:,}")
    print(f"[TRANSITION] Changed pixels: {total - np.trace(matrix):,} "
          f"({(total - np.trace(matrix)) / total * 100:.1f}%)")

    return matrix


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    Normalize transition matrix to percentages (row-wise).

    Each row sums to 100%, showing where pixels from each class moved.

    Args:
        matrix: Raw count transition matrix

    Returns:
        Normalized matrix with values 0–100
    """
    row_sums = matrix.sum(axis=1, keepdims=True)
    # Avoid division by zero
    row_sums = np.where(row_sums == 0, 1, row_sums)
    normalized = (matrix / row_sums) * 100
    return np.round(normalized, 2)


def normalize_matrix_global(matrix: np.ndarray) -> np.ndarray:
    """
    Normalize transition matrix by total pixel count.

    Each cell shows the percentage of total area that underwent that transition.

    Args:
        matrix: Raw count transition matrix

    Returns:
        Globally normalized matrix with values 0–100
    """
    total = matrix.sum()
    if total == 0:
        return matrix.astype(np.float64)
    return np.round((matrix / total) * 100, 2)


# ─────────────────────────── Major Transitions ───────────────────────

def get_major_transitions(matrix: np.ndarray,
                          class_names: List[str],
                          top_k: int = 5) -> List[Dict]:
    """
    Identify the top-k most significant land cover transitions.

    Excludes same-class transitions (diagonal).

    Args:
        matrix: Raw or normalized transition matrix
        class_names: List of class names
        top_k: Number of top transitions to return

    Returns:
        List of dicts with keys: from_class, to_class, count, percentage
    """
    num_classes = len(class_names)
    total = matrix.sum()

    transitions = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and matrix[i, j] > 0:
                transitions.append({
                    "from_class": class_names[i],
                    "to_class": class_names[j],
                    "count": int(matrix[i, j]),
                    "percentage": round(float(matrix[i, j] / total * 100), 2) if total > 0 else 0,
                })

    # Sort by count descending
    transitions.sort(key=lambda x: x["count"], reverse=True)

    return transitions[:top_k]


# ─────────────────────────── Change Map ──────────────────────────────

def compute_change_map(map_t1: np.ndarray,
                       map_t2: np.ndarray) -> np.ndarray:
    """
    Create a pixel-wise binary change map.

    Args:
        map_t1: Classification map at T1
        map_t2: Classification map at T2

    Returns:
        Binary map: 1 where land cover changed, 0 where unchanged
    """
    assert map_t1.shape == map_t2.shape
    change_map = (map_t1 != map_t2).astype(np.uint8)

    changed_pct = np.sum(change_map) / change_map.size * 100
    print(f"[TRANSITION] Changed area: {changed_pct:.1f}%")

    return change_map


# ─────────────────────────── Detailed Analysis ───────────────────────

def compute_class_changes(distribution_t1: Dict[str, float],
                          distribution_t2: Dict[str, float]) -> Dict[str, Dict]:
    """
    Compute per-class changes between two time periods.

    Args:
        distribution_t1: Class distribution at T1 (name → percentage)
        distribution_t2: Class distribution at T2 (name → percentage)

    Returns:
        Dict mapping class_name → {t1, t2, change, change_pct}
    """
    all_classes = set(list(distribution_t1.keys()) + list(distribution_t2.keys()))
    changes = {}

    for cls in all_classes:
        t1_val = distribution_t1.get(cls, 0)
        t2_val = distribution_t2.get(cls, 0)
        change = t2_val - t1_val
        change_pct = (change / t1_val * 100) if t1_val > 0 else (100 if t2_val > 0 else 0)

        changes[cls] = {
            "t1": round(t1_val, 2),
            "t2": round(t2_val, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 2),
        }

    return changes


def full_transition_analysis(map_t1: np.ndarray,
                             map_t2: np.ndarray,
                             class_names: List[str],
                             top_k: int = 5) -> Dict:
    """
    Complete transition analysis between two time periods.

    Args:
        map_t1, map_t2: Classification maps
        class_names: List of class names
        top_k: Number of top transitions to report

    Returns:
        Dict with all analysis results
    """
    num_classes = len(class_names)

    # Ensure maps have same shape (resize smaller to larger)
    if map_t1.shape != map_t2.shape:
        from PIL import Image
        target_shape = (max(map_t1.shape[0], map_t2.shape[0]),
                        max(map_t1.shape[1], map_t2.shape[1]))
        if map_t1.shape != target_shape:
            img = Image.fromarray(map_t1.astype(np.uint8))
            map_t1 = np.array(img.resize((target_shape[1], target_shape[0]),
                                          Image.NEAREST))
        if map_t2.shape != target_shape:
            img = Image.fromarray(map_t2.astype(np.uint8))
            map_t2 = np.array(img.resize((target_shape[1], target_shape[0]),
                                          Image.NEAREST))

    # Compute all analyses
    raw_matrix = compute_transition_matrix(map_t1, map_t2, num_classes)
    norm_matrix = normalize_matrix(raw_matrix)
    global_norm = normalize_matrix_global(raw_matrix)
    change_map = compute_change_map(map_t1, map_t2)
    major = get_major_transitions(raw_matrix, class_names, top_k)

    return {
        "raw_matrix": raw_matrix,
        "normalized_matrix": norm_matrix,
        "global_normalized_matrix": global_norm,
        "change_map": change_map,
        "major_transitions": major,
        "total_changed_pct": float(np.sum(change_map) / change_map.size * 100),
        "class_names": class_names,
    }
