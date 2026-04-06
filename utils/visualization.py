"""
utils/visualization.py — Plotting & Visualization Utilities
=============================================================
Provides functions for rendering land cover maps, transition heatmaps,
pie charts, gauge charts, and other environmental monitoring visualizations.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for Streamlit
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from typing import Dict, List, Optional, Tuple


# ─────────────────────────── Color Maps ──────────────────────────────

# Class colors (RGB 0-1 for matplotlib, hex for plotly)
CLASS_COLORS = {
    "Urban":      {"rgb": (1.0, 0.0, 0.0),    "hex": "#FF0000"}, # red for Urban
    "Forest":     {"rgb": (0.0, 0.39, 0.0),   "hex": "#006400"}, # dark green
    "Vegetation": {"rgb": (0.56, 0.93, 0.56), "hex": "#90EE90"}, # light green
    "Water":      {"rgb": (0.0, 0.0, 1.0),    "hex": "#0000FF"}, # blue
}

# Grouped class colors for simplified views
GROUP_COLORS = {
    "Urban":      {"rgb": (1.0, 0.0, 0.0),    "hex": "#FF0000"},
    "Forest":     {"rgb": (0.0, 0.39, 0.0),   "hex": "#006400"},
    "Vegetation": {"rgb": (0.56, 0.93, 0.56), "hex": "#90EE90"},
    "Water":      {"rgb": (0.0, 0.0, 1.0),    "hex": "#0000FF"},
}

# Display name mapping
DISPLAY_NAMES = {
    "Urban": "Urban",
    "Forest": "Forest",
    "Vegetation": "Vegetation",
    "Water": "Water",
}


def get_class_colormap(class_names: List[str]) -> np.ndarray:
    """
    Generate a colormap array indexed by class ID.

    Args:
        class_names: List of class names in order of class IDs

    Returns:
        np.ndarray of shape (num_classes, 3) with RGB values [0, 1]
    """
    cmap = np.zeros((len(class_names), 3))
    for i, name in enumerate(class_names):
        if name in CLASS_COLORS:
            cmap[i] = CLASS_COLORS[name]["rgb"]
        else:
            # Fallback: generate a color from a colormap
            cmap[i] = plt.cm.tab10(i / len(class_names))[:3]
    return cmap


# ─────────────────────────── Land Cover Map ──────────────────────────

def plot_land_cover_map(class_map: np.ndarray,
                        class_names: List[str],
                        title: str = "Land Cover Classification",
                        figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Render a color-coded land cover classification map.

    Args:
        class_map: 2D array of class indices (H x W)
        class_names: List of class names
        title: Plot title
        figsize: Figure size

    Returns:
        matplotlib Figure
    """
    cmap = get_class_colormap(class_names)

    # Create RGB image from class map
    h, w = class_map.shape
    rgb = np.zeros((h, w, 3))
    for cls_id in range(len(class_names)):
        mask = class_map == cls_id
        rgb[mask] = cmap[cls_id]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    ax.imshow(rgb)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')

    # Diagnostic logging for legend and mask verification
    print(f"[VIS] Rendering '{title}' | Shape: {class_map.shape} | Unique IDs: {np.unique(class_map)}")

    # Legend
    patches = []
    # Explicitly filter out the mask index (-1) to avoid duplicate entries or "Water" labels for no-data
    unique_classes = [c for c in np.unique(class_map) if c != -1]
    for cls_id in unique_classes:
        if cls_id < len(class_names):
            display = DISPLAY_NAMES.get(class_names[cls_id], class_names[cls_id])
            patches.append(mpatches.Patch(
                color=cmap[cls_id], label=display
            ))
    ax.legend(handles=patches, loc='lower right', fontsize=9,
              framealpha=0.85, fancybox=True)

    fig.tight_layout()
    return fig


# ─────────────────────────── Transition Heatmap ──────────────────────

def plot_transition_heatmap(matrix: np.ndarray,
                            class_names: List[str],
                            title: str = "Land Cover Transition Matrix",
                            figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
    """
    Generate a heatmap of the transition matrix between two time periods.

    Args:
        matrix: 2D transition matrix (num_classes x num_classes)
        class_names: List of class names
        title: Plot title
        figsize: Figure size

    Returns:
        matplotlib Figure
    """
    display_names_list = [DISPLAY_NAMES.get(n, n) for n in class_names]

    fig, ax = plt.subplots(1, 1, figsize=figsize)
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        xticklabels=display_names_list,
        yticklabels=display_names_list,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Percentage (%)"},
    )
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("To (T2)", fontsize=12)
    ax.set_ylabel("From (T1)", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig


# ─────────────────────────── Pie Chart ───────────────────────────────

def plot_pie_chart(distribution: Dict[str, float],
                   title: str = "Land Cover Distribution",
                   use_plotly: bool = True):
    """
    Generate a pie chart of land cover distribution.

    Args:
        distribution: Dict mapping class names to percentages
        title: Chart title
        use_plotly: If True, return Plotly figure; else matplotlib

    Returns:
        Plotly or matplotlib Figure
    """
    labels = list(distribution.keys())
    values = list(distribution.values())
    display_labels = [DISPLAY_NAMES.get(l, l) for l in labels]
    colors = [CLASS_COLORS.get(l, GROUP_COLORS.get(l, {"hex": "#888888"}))["hex"] for l in labels]

    if use_plotly:
        fig = go.Figure(data=[go.Pie(
            labels=display_labels,
            values=values,
            marker=dict(colors=colors),
            textinfo="label+percent",
            hoverinfo="label+value+percent",
            textfont_size=12,
            hole=0.3,
        )])
        fig.update_layout(
            title=dict(text=title, font=dict(size=16)),
            showlegend=True,
            height=400,
            margin=dict(t=50, b=20, l=20, r=20),
        )
        return fig
    else:
        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        rgb_colors = [CLASS_COLORS.get(l, GROUP_COLORS.get(l, {"rgb": (0.5, 0.5, 0.5)}))["rgb"] for l in labels]
        wedges, texts, autotexts = ax.pie(
            values, labels=display_labels, colors=rgb_colors,
            autopct="%1.1f%%", startangle=90, pctdistance=0.85,
        )
        ax.set_title(title, fontsize=14, fontweight='bold')
        fig.tight_layout()
        return fig


# ─────────────────────────── Urban Growth Chart ──────────────────────

def plot_urban_growth(t1_pct: float, t2_pct: float,
                      t1_year: str = "T1", t2_year: str = "T2") -> go.Figure:
    """
    Bar chart showing urban area change between two time periods.

    Args:
        t1_pct: Urban percentage at T1
        t2_pct: Urban percentage at T2
        t1_year, t2_year: Labels for time periods

    Returns:
        Plotly Figure
    """
    change = t2_pct - t1_pct
    color = "#DC143C" if change > 0 else "#006400"

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[t1_year, t2_year],
        y=[t1_pct, t2_pct],
        marker_color=["#FF6B6B", "#DC143C"],
        text=[f"{t1_pct:.1f}%", f"{t2_pct:.1f}%"],
        textposition="outside",
        width=0.5,
    ))

    # Add change annotation
    fig.add_annotation(
        x=1, y=max(t1_pct, t2_pct) + 3,
        text=f"{'▲' if change > 0 else '▼'} {abs(change):.1f}%",
        font=dict(size=16, color=color),
        showarrow=False,
    )

    fig.update_layout(
        title="Urban Area Expansion",
        yaxis_title="Percentage (%)",
        yaxis_range=[0, max(t1_pct, t2_pct) * 1.3 + 5],
        height=350,
        showlegend=False,
        margin=dict(t=50, b=30),
    )
    return fig


# ─────────────────────────── Gauge Charts ────────────────────────────

def plot_gauge(value: float, label: str,
               min_val: float = 0, max_val: float = 1,
               thresholds: Optional[Dict[str, float]] = None) -> go.Figure:
    """
    Create a gauge chart for metrics like SSI, PRI.

    Args:
        value: Current metric value
        label: Metric name
        min_val, max_val: Range of the gauge
        thresholds: Optional dict with 'low', 'medium', 'high' thresholds

    Returns:
        Plotly Figure
    """
    if thresholds is None:
        thresholds = {
            "low": max_val * 0.33,
            "medium": max_val * 0.66,
            "high": max_val,
        }

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        title={"text": label, "font": {"size": 18}},
        number={"font": {"size": 28}, "valueformat": ".3f"},
        gauge={
            "axis": {"range": [min_val, max_val], "tickwidth": 1},
            "bar": {"color": "#1a1a2e"},
            "steps": [
                {"range": [min_val, thresholds["low"]], "color": "#00C853"},
                {"range": [thresholds["low"], thresholds["medium"]], "color": "#FFD600"},
                {"range": [thresholds["medium"], thresholds["high"]], "color": "#FF1744"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": value,
            },
        },
    ))
    fig.update_layout(
        height=250,
        margin=dict(t=60, b=20, l=30, r=30),
    )
    return fig


# ─────────────────────────── Comparative Bar Charts ──────────────────

def plot_green_cover_loss(dist_t1: Dict[str, float],
                          dist_t2: Dict[str, float],
                          t1_year: str = "T1",
                          t2_year: str = "T2") -> go.Figure:
    """
    Bar chart comparing green cover (Forest + Vegetation) between periods.

    Args:
        dist_t1, dist_t2: Land cover distributions for each period
        t1_year, t2_year: Period labels

    Returns:
        Plotly Figure
    """
    green_classes = ["Forest", "HerbaceousVegetation", "Pasture",
                     "PermanentCrop", "AnnualCrop"]

    t1_green = sum(dist_t1.get(c, 0) for c in green_classes)
    t2_green = sum(dist_t2.get(c, 0) for c in green_classes)

    # Also check grouped keys
    if t1_green == 0:
        t1_green = dist_t1.get("Forest", 0) + dist_t1.get("Vegetation", 0)
        t2_green = dist_t2.get("Forest", 0) + dist_t2.get("Vegetation", 0)

    categories = ["Forest", "Vegetation", "Total Green"]
    t1_vals = [
        dist_t1.get("Forest", 0),
        sum(dist_t1.get(c, 0) for c in ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop", "Vegetation"]),
        t1_green,
    ]
    t2_vals = [
        dist_t2.get("Forest", 0),
        sum(dist_t2.get(c, 0) for c in ["HerbaceousVegetation", "Pasture", "PermanentCrop", "AnnualCrop", "Vegetation"]),
        t2_green,
    ]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name=t1_year, x=categories, y=t1_vals,
        marker_color="#4CAF50", text=[f"{v:.1f}%" for v in t1_vals],
        textposition="outside",
    ))
    fig.add_trace(go.Bar(
        name=t2_year, x=categories, y=t2_vals,
        marker_color="#1B5E20", text=[f"{v:.1f}%" for v in t2_vals],
        textposition="outside",
    ))

    fig.update_layout(
        title="Green Cover Comparison",
        barmode="group",
        yaxis_title="Percentage (%)",
        height=400,
        margin=dict(t=50, b=30),
    )
    return fig


# ─────────────────────────── Satellite Image Display ─────────────────

def plot_satellite_image(image: np.ndarray,
                         title: str = "Satellite Image",
                         figsize: Tuple[int, int] = (8, 8)) -> plt.Figure:
    """
    Display a satellite image (RGB).
    Uses raw NumPy arrays assuming prior Earth Engine thumb scaling has formatted it [0, 1].
    """
    fig, ax = plt.subplots(1, 1, figsize=figsize)

    display_img = image.copy().astype(np.float32)

    # Ensure 3 channels
    if display_img.ndim == 2:
        display_img = np.stack([display_img] * 3, axis=-1)
    elif display_img.shape[2] == 13:
        # Index 3: B4 (Red), 2: B3 (Green), 1: B2 (Blue)
        display_img = display_img[:, :, [3, 2, 1]]
    elif display_img.shape[2] > 3:
        display_img = display_img[:, :, [2, 1, 0]]

    display_img = np.nan_to_num(display_img, nan=0.0)
    display_img = np.clip(display_img * 3.5, 0, 1)

    ax.imshow(display_img)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axis('off')
    fig.tight_layout()
    return fig


# ─────────────────────────── Metrics Summary ─────────────────────────

def plot_metrics_summary(metrics: Dict[str, float]) -> go.Figure:
    """
    Create a summary bar chart of all environmental metrics.

    Args:
        metrics: Dict of metric names to values

    Returns:
        Plotly Figure
    """
    names = list(metrics.keys())
    values = list(metrics.values())

    colors = []
    for v in values:
        if v < 0:
            colors.append("#00C853")  # Green = good
        elif v < 0.5:
            colors.append("#FFD600")  # Yellow = caution
        else:
            colors.append("#FF1744")  # Red = danger

    fig = go.Figure(go.Bar(
        x=names, y=values,
        marker_color=colors,
        text=[f"{v:.3f}" for v in values],
        textposition="outside",
    ))

    fig.update_layout(
        title="Environmental Metrics Summary",
        yaxis_title="Value",
        height=350,
        margin=dict(t=50, b=30),
    )
    return fig


def plot_confidence_map(confidence_map: np.ndarray, title: str = "Uncertainty Heatmap") -> plt.Figure:
    """
    Plot the model confidence map (Heatmap of Confusion).

    Args:
        confidence_map: 2D array of confidence scores [0.0 - 1.0]
        title: Title of the plot

    Returns:
        Matplotlib Figure
    """
    fig, ax = plt.subplots(figsize=(8, 8), facecolor='#0e1117')
    
    # Using 'magma' colormap: Black/Purple = Low Confidence, Yellow/White = Certainty
    # This clearly highlights the 'edges' where the model is confused (Uncertainty)
    im = ax.imshow(confidence_map, cmap='magma', vmin=0.0, vmax=1.0)
    
    # Custom styling for research paper quality
    ax.set_title(title, fontsize=16, fontweight='bold', color='white', pad=20)
    ax.axis('off')
    
    # Add a colorbar for quantitative reference
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Model Confidence Score', color='white', fontsize=12, labelpad=15)
    cbar.ax.tick_params(colors='white')
    
    plt.tight_layout()
    return fig
