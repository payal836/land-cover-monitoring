PROJECT PROPOSAL

Satellite-Based Land Cover Classification and Change Detection using EfficientNet-B0 (EuroSAT) with Google Earth Engine (GEE) Domain Adaptation


What this project is about

This project builds an end-to-end system that takes satellite imagery of a user-selected region and produces land cover maps and change analysis across time. The goal is to make environmental monitoring easy to understand for a teacher or reviewer, while keeping the system practical to run as a dashboard.

At a high level, the system does four things:
- It trains a deep learning model (EfficientNet-B0) on the EuroSAT RGB dataset.
- It fetches real satellite imagery from Google Earth Engine (Sentinel-2 preferred, with Landsat-8 fallback).
- It reduces the gap between training data and real imagery by creating a GEE-derived dataset and fine-tuning the model.
- It displays results in a Streamlit dashboard: land cover maps, confidence, distributions, and transitions between two time periods.

The final output is designed to support realistic monitoring of urban growth, vegetation change, and water-body change for any selected location and year range.


Why this project is needed (problem statement)

Land cover classification is important for planning, climate studies, and sustainability assessment. A model trained on a benchmark dataset can perform well in controlled settings, but real satellite imagery often differs in sensor characteristics, reflectance, lighting, haze, clouds, seasons, and geography. This creates domain shift: the model sees patterns during deployment that are not fully represented in the original training dataset.

To handle this, the project keeps EuroSAT as the base training dataset and then adds a second-stage dataset made from real satellite imagery via Google Earth Engine. This second dataset is used for fine-tuning so the model adapts better to the real-world distribution.


What we aim to achieve (objectives)

Primary goals:
- Train an EfficientNet-B0 land cover classifier using the EuroSAT RGB dataset.
- Retrieve satellite imagery for a region and time period using Google Earth Engine.
- Produce land cover maps and compute class distributions and confidence.
- Perform change detection between two time periods (T1 → T2).
- Provide an interactive Streamlit dashboard for end-users.

Secondary goals:
- Reduce domain shift between EuroSAT and real satellite imagery using a GEE-derived dataset and fine-tuning.
- Improve interpretability using spectral indices: NDVI (vegetation) and NDWI (water).


Datasets and model outputs

EuroSAT (base training dataset)
- Dataset: EuroSAT RGB
- Data type: RGB satellite patch images
- Purpose: train a baseline land cover classifier with a strong general feature extractor
- Output model path: models/efficientnet_model.pth

EuroSAT class names used in the project:
AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake

GEE-derived dataset (domain adaptation dataset)

To improve performance on real-world imagery, the system generates an additional dataset using Google Earth Engine:
- Source: Sentinel-2 Surface Reflectance (preferred) with Landsat-8 fallback
- Collection strategy: multiple locations × multiple years
- Patch extraction: 224×224 patches for training
- Dataset path: gee_dataset/

This dataset is used to fine-tune the EuroSAT-trained model to better match real satellite distribution (illumination, atmosphere, mixed terrain patterns).


How satellite data is fetched (Google Earth Engine)

The system fetches imagery for a bounding box and date range:
- Sentinel-2 is attempted first for higher spatial resolution.
- Cloud masking is applied for stable retrieval and cleaner pixels.
- If Sentinel-2 retrieval fails, Landsat-8 is used as fallback.
- Images are cached to avoid repeated downloads across dashboard reruns.

Spectral indices used

The pipeline supports additional channels for analysis and fine-tuning:
NDVI (Normalized Difference Vegetation Index)
NDVI = (B8 - B4) / (B8 + B4)

NDWI (Normalized Difference Water Index)
NDWI = (B3 - B8) / (B3 + B8)

These indices help interpret vegetation and water patterns in real satellite scenes.


Model and training flow

The model is EfficientNet-B0 implemented in PyTorch using efficientnet_pytorch. The classifier head is replaced to match the EuroSAT 10 classes.

Training happens in two stages:
1) Base training on EuroSAT RGB patches using standard transformations and ImageNet normalization.
2) Fine-tuning using the GEE-derived dataset to reduce domain shift. The fine-tuned model is saved as:
models/finetuned_model.pth

The classification pipeline prefers the fine-tuned model if it exists, otherwise it falls back to the base model.


How inference works (patch-based mapping)

Satellite tiles are larger than the model input size, so inference is performed patch-wise:
- Satellite RGB is preprocessed and split into patches (configurable patch size and stride).
- The model predicts probabilities per patch.
- Predictions are reconstructed into a full-resolution land cover map.
- Confidence maps are computed from probabilities.

Final outputs include:
class_map (2D class index map), rgb_map (colorized map), distribution (percentages), confidence_map (per-pixel confidence).


Change detection (transition analysis)

Given two time periods (T1 and T2), the system:
- Classifies both scenes and computes distributions.
- Computes transitions (from-class → to-class) for all pixels.
- Builds a transition heatmap and reports major transitions.

This supports analysis such as urban expansion into vegetation/cropland, vegetation loss or recovery, and water shrinkage or expansion.


Dashboard and how to run it

The Streamlit dashboard provides:
- Location input (location name or coordinates)
- Time period selection (T1 and T2)
- Satellite image viewing
- Land cover maps for both years
- Confidence maps
- Distribution charts
- Transition analysis and environmental summaries

Command to run the dashboard (from proj_zip/):
uv run streamlit run dashboard/app.py


Key project files

pipeline/data_fetch.py
- GEE initialization
- Sentinel-2 and Landsat-8 fetching with fallback
- NDVI/NDWI support and caching

utils/geolocation.py
- Location resolution and bounding box creation

pipeline/preprocessing.py
- Normalization and patch extraction for inference

pipeline/classification.py
- Model loading, inference, reconstruction, distributions, confidence

pipeline/transition_analysis.py
- Change detection and transition analysis

pipeline/environmental_metrics.py
- Environmental metrics and summaries

train_model.py
- EuroSAT training pipeline (base model)

finetune_gee.py
- GEE dataset creation and fine-tuning (domain adaptation)

dashboard/app.py
- Streamlit UI and end-to-end execution


How results are evaluated

Quantitative evaluation:
- Track training loss and accuracy during EuroSAT training and GEE fine-tuning.
- Compare classification distributions across different regions and years for consistency.

Qualitative evaluation:
- Visual inspection of land cover maps for real satellite tiles.
- Validate change detection results against expected real-world patterns.


How dashboard scores are calculated (formulas)

The dashboard computes environmental scores from the land cover distribution percentages at each time period. It uses grouped percentages:
- Urban = Highway + Industrial + Residential (or the grouped “Urban” percentage if available)
- Forest = Forest
- Vegetation = HerbaceousVegetation + Pasture + PermanentCrop + AnnualCrop (or grouped “Vegetation”)
- Water = River + SeaLake (or grouped “Water”)
- Green cover = Forest + Vegetation

All percentages are in 0–100 (% of pixels).

Sustainability Stress Index (SSI)
SSI = Urban / (Forest + Vegetation + Water)
Interpretation: higher SSI means more stress; SSI > 1 means urban exceeds natural cover.

Pollution Risk Index (PRI)
PRI = (Urban × 1.0) − (Forest × 0.8) − (Vegetation × 0.5) − (Water × 0.6)
Interpretation: higher PRI means higher pollution risk; negative PRI indicates healthier balance.

Green cover change (between T1 and T2)
Green(T) = Forest(T) + Vegetation(T)
Absolute change = Green(T2) − Green(T1)
Relative change (%) = (Absolute change / Green(T1)) × 100  (if Green(T1) > 0 else 0)

Urban expansion (between T1 and T2)
Absolute change = Urban(T2) − Urban(T1)
Relative change (%) = (Absolute change / Urban(T1)) × 100  (if Urban(T1) > 0 else 0)

Land Degradation Index (LDI)
Green_loss = Green(T1) − Green(T2)
Water_loss = Water(T1) − Water(T2)
LDI = Green_loss + Water_loss
Interpretation: higher LDI means more degradation; negative LDI means improvement.

Environmental Health Score (0–100)
This is a weighted score derived from SSI, PRI, and LDI:
ssi_score = max(0, 100 − SSI × 50)
pri_score = max(0, min(100, 50 − PRI))
ldi_score = max(0, 100 − abs(LDI) × 5)

Health Score = 0.35 × ssi_score + 0.35 × pri_score + 0.30 × ldi_score
Final score is clipped to [0, 100].


Expected outcome

The project delivers:
- An interactive dashboard for land cover analysis and change detection.
- A baseline EfficientNet model trained on EuroSAT.
- A fine-tuned model adapted using a GEE-derived dataset for improved real-world behavior.


Future improvements

- Add a labeled real-world validation set for stronger accuracy measurement.
- Expand temporal analysis into multi-year trend monitoring.
- Add additional spectral features (example: NDBI for built-up areas).
- Explore semi-supervised adaptation with confidence filtering on GEE data.
