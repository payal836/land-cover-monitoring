"""
pipeline/environmental_metrics.py — Environmental Impact Metrics
=================================================================
Computes sustainability, pollution, degradation, and growth indices
from land cover distribution data across two time periods.
"""

from typing import Dict, Optional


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
                        dist_t2: Dict[str, float]) -> Dict:
    """
    Compute ALL environmental metrics for two time periods.

    Args:
        dist_t1: Land cover distribution at T1 (%)
        dist_t2: Land cover distribution at T2 (%)

    Returns:
        Comprehensive metrics dictionary
    """
    ssi_t1 = compute_ssi(dist_t1)
    ssi_t2 = compute_ssi(dist_t2)
    pri_t1 = compute_pri(dist_t1)
    pri_t2 = compute_pri(dist_t2)

    green_cover = compute_green_cover_loss(dist_t1, dist_t2)
    urban_expansion = compute_urban_expansion(dist_t1, dist_t2)
    ldi = compute_ldi(dist_t1, dist_t2)

    metrics = {
        # Stress indices
        "ssi_t1": ssi_t1,
        "ssi_t2": ssi_t2,
        "ssi_change": round(ssi_t2 - ssi_t1, 4),

        # Pollution indices
        "pri_t1": pri_t1,
        "pri_t2": pri_t2,
        "pri_change": round(pri_t2 - pri_t1, 4),

        # Green cover
        "green_cover": green_cover,

        # Urban expansion
        "urban_expansion": urban_expansion,

        # Land degradation
        "ldi": ldi,

        # Summary scores
        "environmental_health_score": _compute_health_score(ssi_t2, pri_t2, ldi),

        # Raw distributions for reference
        "distribution_t1": dist_t1,
        "distribution_t2": dist_t2,
    }

    return metrics


def _compute_health_score(ssi: float, pri: float, ldi: float) -> float:
    """
    Compute an overall environmental health score (0–100).

    100 = pristine environment, 0 = severely degraded.
    """
    # SSI contribution (lower is better)
    ssi_score = max(0, 100 - ssi * 50)

    # PRI contribution (lower/negative is better)
    pri_score = max(0, min(100, 50 - pri))

    # LDI contribution (lower is better)
    ldi_score = max(0, 100 - abs(ldi) * 5)

    # Weighted average
    health = (ssi_score * 0.35 + pri_score * 0.35 + ldi_score * 0.30)
    return round(min(100, max(0, health)), 1)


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
        "  ► Sustainability Stress Index (SSI)",
        f"    T1: {metrics['ssi_t1']:.4f}  │  T2: {metrics['ssi_t2']:.4f}  │  Δ: {metrics['ssi_change']:+.4f}",
        "",
        "  ► Pollution Risk Index (PRI)",
        f"    T1: {metrics['pri_t1']:.4f}  │  T2: {metrics['pri_t2']:.4f}  │  Δ: {metrics['pri_change']:+.4f}",
        "",
        "  ► Green Cover",
        f"    T1: {metrics['green_cover']['green_t1']:.1f}%  │  T2: {metrics['green_cover']['green_t2']:.1f}%  │  Δ: {metrics['green_cover']['absolute_change']:+.1f}%",
        "",
        "  ► Urban Expansion",
        f"    T1: {metrics['urban_expansion']['urban_t1']:.1f}%  │  T2: {metrics['urban_expansion']['urban_t2']:.1f}%  │  Δ: {metrics['urban_expansion']['absolute_change']:+.1f}%",
        "",
        "  ► Land Degradation Index (LDI): {:.4f}".format(metrics['ldi']),
        "",
        "  ★ Environmental Health Score: {:.1f}/100".format(metrics['environmental_health_score']),
        "",
        "╚══════════════════════════════════════════════════════╝",
    ]
    return "\n".join(lines)
