from typing import Dict, Optional, List
import numpy as np
from scipy.ndimage import uniform_filter


# ─────────────────────────── Class Group Helpers ─────────────────────

# Mappings from fine-grained classes to grouped categories
_URBAN_CLASSES = ["Highway", "Industrial", "Residential"]
_FOREST_CLASSES = ["Forest"]
_VEGETATION_CLASSES = ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop"]
_WATER_CLASSES = ["River", "SeaLake"]


def _get_group_pct(distribution: Dict[str, float], group_classes: list) -> float:
    """Sum percentages for a group of classes."""
    # Try fine-grained names first
    total = sum(distribution.get(c, 0) for c in group_classes)
    return total


def _get_urban(dist: Dict[str, float]) -> float:
    val = _get_group_pct(dist, _URBAN_CLASSES)
    if val == 0:
        val = dist.get("Urban", 0)
    return val


def _get_forest(dist: Dict[str, float]) -> float:
    val = _get_group_pct(dist, _FOREST_CLASSES)
    if val == 0:
        val = dist.get("Forest", 0)
    return val


def _get_vegetation(dist: Dict[str, float]) -> float:
    val = _get_group_pct(dist, _VEGETATION_CLASSES)
    if val == 0:
        val = dist.get("Vegetation", 0)
    return val


def _get_water(dist: Dict[str, float]) -> float:
    val = _get_group_pct(dist, _WATER_CLASSES)
    if val == 0:
        val = dist.get("Water", 0)
    return val


def _get_green(dist: Dict[str, float]) -> float:
    """Green cover = Forest + Vegetation."""
    return _get_forest(dist) + _get_vegetation(dist)


# ─────────────────────────── Spatial Helpers ─────────────────────────

def compute_local_mean(mask: np.ndarray, kernel_size: int = 5) -> float:
    """Compute global mean of local densities using a sliding window."""
    if mask.size == 0:
        return 0.0
    # Convert mask to float for local mean computation
    mask_float = mask.astype(np.float32)
    # Uniform filter computes local mean within kernel_size window
    local_means = uniform_filter(mask_float, size=kernel_size, mode='constant', cval=0)
    return float(np.mean(local_means))


def compute_heat_proxy(image: np.ndarray, valid_mask: Optional[np.ndarray] = None) -> float:
    """Compute average intensity as a proxy for surface albedo/heat reflection."""
    if image.ndim != 3 or image.shape[2] < 3:
        return 0.5
    
    # Use RGB channels (0,1,2)
    rgb = image[:, :, :3].astype(np.float32)
    heat = np.mean(rgb, axis=-1) / 255.0
    
    if valid_mask is not None:
        heat = heat[valid_mask]
        
    return float(np.mean(heat)) if heat.size > 0 else 0.5


# ─────────────────────────── Sustainability Stress Index ─────────────

def compute_ssi(distribution: Dict[str, float]) -> float:
    """
    Sustainability Stress Index (SSI).

    SSI = Urban / (Forest + Vegetation + Water)

    Higher SSI = more environmental stress.
    SSI > 1.0 means urban exceeds natural land cover.

    Args:
        distribution: Class distribution (name → percentage)

    Returns:
        SSI value (≥ 0)
    """
    urban = _get_urban(distribution)
    natural = _get_forest(distribution) + _get_vegetation(distribution) + _get_water(distribution)

    if natural == 0:
        return float('inf') if urban > 0 else 0.0

    ssi = urban / natural
    return round(ssi, 4)


# ─────────────────────────── Pollution Risk Index ────────────────────

def compute_pri(distribution: Dict[str, float]) -> float:
    """
    Pollution Risk Index (PRI).

    PRI = (Urban × 1.0) − (Forest × 0.8) − (Vegetation × 0.5) − (Water × 0.6)

    Higher PRI = higher pollution risk.
    Negative PRI = environment is healthy.

    Args:
        distribution: Class distribution (name → percentage)

    Returns:
        PRI value (can be negative)
    """
    urban = _get_urban(distribution)
    forest = _get_forest(distribution)
    vegetation = _get_vegetation(distribution)
    water = _get_water(distribution)

    pri = (urban * 1.0) - (forest * 0.8) - (vegetation * 0.5) - (water * 0.6)
    return round(pri, 4)


# ─────────────────────────── Green Cover Loss ────────────────────────

def compute_green_cover_loss(dist_t1: Dict[str, float],
                             dist_t2: Dict[str, float]) -> Dict[str, float]:
    """
    Compute green cover change between two periods.

    Green = Forest + Vegetation

    Args:
        dist_t1: Distribution at time T1
        dist_t2: Distribution at time T2

    Returns:
        Dict with green_t1, green_t2, absolute_change, relative_change_pct
    """
    green_t1 = _get_green(dist_t1)
    green_t2 = _get_green(dist_t2)

    abs_change = green_t2 - green_t1
    rel_change = (abs_change / green_t1 * 100) if green_t1 > 0 else 0

    return {
        "green_t1": round(green_t1, 2),
        "green_t2": round(green_t2, 2),
        "absolute_change": round(abs_change, 2),
        "relative_change_pct": round(rel_change, 2),
    }


# ─────────────────────────── Urban Expansion Rate ────────────────────

def compute_urban_expansion(dist_t1: Dict[str, float],
                            dist_t2: Dict[str, float]) -> Dict[str, float]:
    """
    Compute urban expansion between two periods.

    Args:
        dist_t1: Distribution at time T1
        dist_t2: Distribution at time T2

    Returns:
        Dict with urban_t1, urban_t2, absolute_change, relative_change_pct
    """
    urban_t1 = _get_urban(dist_t1)
    urban_t2 = _get_urban(dist_t2)

    abs_change = urban_t2 - urban_t1
    rel_change = (abs_change / urban_t1 * 100) if urban_t1 > 0 else 0

    return {
        "urban_t1": round(urban_t1, 2),
        "urban_t2": round(urban_t2, 2),
        "absolute_change": round(abs_change, 2),
        "relative_change_pct": round(rel_change, 2),
    }


# ─────────────────────────── Land Degradation Index ──────────────────

def compute_ldi(dist_t1: Dict[str, float],
                dist_t2: Dict[str, float]) -> float:
    """
    Land Degradation Index (LDI).

    LDI = (Green_loss + Water_loss) / Total_area × 100

    Measures the combined loss of natural cover.
    Higher LDI = more degradation.
    Negative LDI = environmental improvement.

    Args:
        dist_t1: Distribution at T1
        dist_t2: Distribution at T2

    Returns:
        LDI value
    """
    green_t1 = _get_green(dist_t1)
    green_t2 = _get_green(dist_t2)
    water_t1 = _get_water(dist_t1)
    water_t2 = _get_water(dist_t2)

    green_loss = green_t1 - green_t2  # Positive = loss
    water_loss = water_t1 - water_t2  # Positive = loss

    # LDI as percentage of total area
    ldi = green_loss + water_loss
    return round(ldi, 4)


# ─────────────────────────── Compute All Metrics ─────────────────────

def compute_all_metrics(dist_t1: Dict[str, float],
                        dist_t2: Dict[str, float],
                        AQI_real: Optional[float] = None,
                        class_map_t2: Optional[np.ndarray] = None,
                        image_t2: Optional[np.ndarray] = None,
                        class_names: Optional[List[str]] = None) -> Dict:
    """
    Compute ALL environmental metrics for two time periods (Hybrid Framework).
    """
    if AQI_real is None:
        AQI_real = 100
        
    # FALLBACK: If maps are missing, we use global scalars derived from distribution
    # ── Land Cover Fractions (Normalized) ──
    U = _get_urban(dist_t2) / 100.0
    F = _get_forest(dist_t2) / 100.0
    V = _get_vegetation(dist_t2) / 100.0
    W = _get_water(dist_t2) / 100.0
    
    total = U + F + V + W + 1e-6
    U, F, V, W = U/total, F/total, V/total, W/total
    
    # ── Sustainability Stress Index (SSI) ──
    SSI = U / (F + V + W + 1e-6)
    SSI = np.clip(SSI, 0, 2)
    
    # ── Enhanced Pollution Risk Index (PRI) ──
    # Spatial components
    if class_map_t2 is not None and class_names is not None:
        urban_idx = class_names.index("Urban") if "Urban" in class_names else -1
        u_map = (class_map_t2 == urban_idx) if urban_idx != -1 else np.zeros_like(class_map_t2)
        urban_density = compute_local_mean(u_map, kernel_size=5)
    else:
        urban_density = U # Scalar fallback
        
    if image_t2 is not None:
        heat = compute_heat_proxy(image_t2)
    else:
        heat = 0.5
        
    # PRI calculation using hybrid spatial factors
    # Weighted influence of urban density and heat absorption
    PRI_base = (urban_density * U * heat) - (0.8*F + 0.5*V + 0.6*W)
    
    # Normalize PRI to [0, 1] relative to a reasonable theoretical range [-1.0 to 1.0]
    PRI_norm = np.clip((PRI_base + 1.0) / 2.0, 0, 1)
    
    # AQI normalization (Standard: 100-200 is poor, 500 is max)
    AQI_norm = np.clip(AQI_real / 500.0, 0, 1)
    
    # Final Hybrid PRI (60% Local Land Cover Context + 40% Live Pollution Data)
    PRI_final = 0.6 * PRI_norm + 0.4 * AQI_norm
    
    # ── Green Cover Change ──
    green_metrics = compute_green_cover_loss(dist_t1, dist_t2)
    urban_metrics = compute_urban_expansion(dist_t1, dist_t2)
    
    # ── Land Degradation Index (LDI) ──
    g_t1, g_t2 = _get_green(dist_t1)/100.0, _get_green(dist_t2)/100.0
    w_t1, w_t2 = _get_water(dist_t1)/100.0, _get_water(dist_t2)/100.0
    
    green_loss = max(0, g_t1 - g_t2)
    water_loss = max(0, w_t1 - w_t2)
    LDI = np.clip(green_loss + water_loss, 0, 1)
    
    # ── Normalize Scores (0-100) ──
    ssi_score = max(0, 100 - 50 * SSI)
    pri_score = 100 * (1 - PRI_final)
    ldi_score = max(0, 100 - 100 * LDI)
    
    # ── Final Environmental Health Score ──
    health_score = (0.35 * ssi_score + 0.40 * pri_score + 0.25 * ldi_score)
    health_score = np.clip(health_score, 0, 100)

    metrics = {
        "ssi_scalar": float(SSI),
        "pri_scalar": float(PRI_final),
        "ldi_scalar": float(LDI),
        "ssi_score": float(ssi_score),
        "pri_score": float(pri_score),
        "ldi_score": float(ldi_score),
        "green_cover": green_metrics,
        "urban_expansion": urban_metrics,
        "environmental_health_score": round(float(health_score), 1),
        "aqi_real": AQI_real,
        "distribution_t1": dist_t1,
        "distribution_t2": dist_t2,
    }

    return metrics


# ─────────────────────────── Formatting Helpers ──────────────────────

def format_metrics_report(metrics: Dict) -> str:
    """
    Format metrics dictionary into a human-readable report string.

    Args:
        metrics: Output from compute_all_metrics()

    Returns:
        Formatted string report
    """
    lines = [
        "╔══════════════════════════════════════════════════════╗",
        "║       ENVIRONMENTAL METRICS REPORT                  ║",
        "╠══════════════════════════════════════════════════════╣",
        "",
        "  ► Sustainability Stress Index (SSI): {:.4f}".format(metrics['ssi_scalar']),
        "  ► Pollution Risk (PRI - Hybrid): {:.4f}".format(metrics['pri_scalar']),
        "  ► Land Degradation Index (LDI): {:.4f}".format(metrics['ldi_scalar']),
        "",
        "  ► Green Cover",
        f"    T1: {metrics['green_cover']['green_t1']:.1f}%  │  T2: {metrics['green_cover']['green_t2']:.1f}%  │  Δ: {metrics['green_cover']['absolute_change']:+.1f}%",
        "",
        "  ► Real-Time AQI: {}".format(metrics['aqi_real']),
        "",
        "  ★ Environmental Health Score: {:.1f}/100".format(metrics['environmental_health_score']),
        "",
        "╚══════════════════════════════════════════════════════╝",
    ]
    return "\n".join(lines)
