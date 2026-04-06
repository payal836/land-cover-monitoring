# Project Title
Dynamic Environmental Monitoring System for Land Cover Classification and Change Detection using EfficientNet-B0 and Google Earth Engine

# Overview
This project analyzes satellite imagery to classify land cover and detect temporal environmental changes between two time periods. It combines a deep learning model trained on EuroSAT with real satellite data fetched from Google Earth Engine (GEE). The system supports end-to-end processing: location selection, satellite retrieval, preprocessing, classification, transition analysis, environmental scoring, and dashboard visualization.

The core problem addressed is domain shift: a model trained on benchmark satellite patches (EuroSAT) may perform differently on real-world imagery. To improve practical performance, the repository includes a GEE-based fine-tuning workflow that creates a new dataset from real locations and years.

# Dataset
- **Primary dataset name**: EuroSAT RGB
- **Source**: [Zenodo EuroSAT RGB](https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1)
- **Data type**: RGB satellite images (patches)
- **Classes**: 10 classes  
  `AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake`
- **Split used in base training**:
  - Train: 80%
  - Validation: 10%
  - Test: 10%
- **Preprocessing / augmentation (base training)**:
  - Resize to `224x224`
  - Random horizontal flip (`p=0.5`)
  - Random vertical flip (`p=0.5`)
  - Random rotation (`15°`)
  - Color jitter
  - ImageNet normalization (`mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]`)

Additional dataset used in this project:
- **GEE-derived dataset** (`gee_dataset/`)
  - Generated from multiple cities and multiple years
  - Uses satellite images fetched through `fetch_satellite_image(..., use_indices=True)`
  - Creates `224x224` patches with stride `112`
  - Stores RGB patch images into class folders for fine-tuning

# Machine Vision Techniques Used
- **Satellite image normalization** (`pipeline/preprocessing.py`)
  - Min-max style normalization to `[0,1]`, clipping, NaN handling
- **Patch-based tiling with overlap**
  - Large scenes are split into patches
  - Stride-based overlap improves map smoothness
  - Low-information patches are dropped using `std < 0.02`
- **Cloud masking**
  - Sentinel-2: SCL-based mask (`SCL in {4,5,6,7}`)
  - Landsat-8 fallback: QA pixel bit masking
- **Spectral index computation**
  - NDVI and NDWI are computed and optionally appended as extra channels
- **Probability-map reconstruction**
  - Patch probabilities are accumulated and averaged over overlap
  - Gaussian blur smoothing is applied on grouped probability maps
- **Temporal transition analysis**
  - Class-to-class transition matrix, normalized variants, change maps

# Models Used
## 1) EfficientNet-B0 (Base Model)
- **Model name**: EfficientNet-B0 (`efficientnet_pytorch`)
- **Why chosen**:
  - Strong accuracy-efficiency tradeoff
  - Lightweight enough for practical inference on patch batches
- **Architecture overview**:
  - EfficientNet backbone with custom fully connected head:
    - `Dropout(0.3) -> Linear(in_features,256) -> ReLU -> Dropout(0.2) -> Linear(256,num_classes)`
- **Transfer learning details**:
  - Loaded via `EfficientNet.from_pretrained('efficientnet-b0')`
  - Head replaced for project classes

## 2) Fine-tuned EfficientNet-B0 (Domain Adaptation)
- **Model path**: `models/finetuned_model.pth`
- **Initialization**: loads `models/efficientnet_model.pth`
- **Fine-tuning strategy**:
  - Freeze backbone
  - Unfreeze classifier head (`model._fc`)
  - Train with class-weighted cross-entropy based on observed GEE label counts

# Feature Extraction
This project uses two feature families:

1. **Learned image features (CNN)**
   - RGB patches are passed through EfficientNet-B0.
   - Internal feature extraction is learned by CNN layers.
   - Output logits are converted to class probabilities via softmax.

2. **Spectral features (remote sensing)**
   - NDVI and NDWI are computed from multispectral bands and used in the pipeline.
   - For Sentinel-2:
     - NDVI from `B8` and `B4`
     - NDWI from `B3` and `B8`
   - For Landsat-8 fallback:
     - NDVI from `SR_B5` and `SR_B4`
     - NDWI from `SR_B3` and `SR_B5`

Why these features are useful:
- CNN features capture texture and spatial patterns.
- NDVI/NDWI capture physically meaningful vegetation and water information.
- Combined use improves interpretability and supports more stable environmental scoring.

# Training Process
## Base training (`train_model.py`)
- **Data split**: 80/10/10 (train/val/test)
- **Loss function**: `nn.CrossEntropyLoss()`
- **Optimizer**: `Adam(lr=1e-3, weight_decay=1e-4)`
- **Scheduler**: `ReduceLROnPlateau(factor=0.5, patience=2)`
- **Epochs**: 15
- **Batch size**: 32
- **Early stopping**: patience = 5 epochs without val improvement
- **Checkpoint saving condition**: save best model when `val_acc` improves

## Fine-tuning (`finetune_gee.py`)
- **Dataset**: generated GEE patches in `gee_dataset/`
- **Loss function**: class-weighted `nn.CrossEntropyLoss(weight=class_weights)`
- **Optimizer**: `Adam` on classifier head only (`lr=1e-4`)
- **Epochs**: 50
- **Batch size**: 16
- **Trainable params**: classifier head only (`model._fc`)

# Hyperparameters Used in Entire Project
## A) Base training (`train_model.py`)
- `BATCH_SIZE = 32`
- `NUM_EPOCHS = 15`
- `LEARNING_RATE = 1e-3`
- `WEIGHT_DECAY = 1e-4`
- Data split: `TRAIN_SPLIT = 0.8`, `VAL_SPLIT = 0.1`, `TEST_SPLIT = 0.1`
- Early stopping: `PATIENCE = 5`
- Scheduler (`ReduceLROnPlateau`): `factor=0.5`, `patience=2`
- Split reproducibility: `manual_seed(42)`
- DataLoader: `num_workers=0`, `pin_memory=True`

Training transforms:
- Resize: `224x224`
- `RandomHorizontalFlip(p=0.5)`
- `RandomVerticalFlip(p=0.5)`
- `RandomRotation(15)`
- `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)`
- Normalize:
  - mean `[0.485, 0.456, 0.406]`
  - std `[0.229, 0.224, 0.225]`

## B) Fine-tuning (`finetune_gee.py`)
- `PATCH_SIZE = 224`
- `STRIDE = 112`
- `BATCH_SIZE = 16`
- `EPOCHS = 50`
- `LR = 1e-4`
- Device: `cuda` if available else `cpu`

Fine-tuning strategy hyperparameters:
- Freeze all parameters, unfreeze only classifier head (`model._fc`)
- Optimizer: `Adam(model._fc.parameters(), lr=1e-4)`
- Weighted CE loss with class weights:
  - `weights_i = total_samples / max(class_count_i, 1)`
  - then normalized by dividing by mean weight

Pseudo-label thresholds in `auto_label(patch)`:
- If `ndwi_mean > 0.1`: water-like (`SeaLake` if `ndvi_mean < 0.2`, else `River`)
- Else NDVI thresholds:
  - `> 0.42`: `Forest`
  - `> 0.37`: `HerbaceousVegetation`
  - `> 0.30`: `AnnualCrop`
  - `> 0.23`: `Pasture`
  - `> 0.15`: `PermanentCrop`
  - `< 0.08`: `Industrial`
  - `< 0.12`: `Highway`
  - else: `Residential`

## C) Preprocessing & inference (`pipeline/preprocessing.py`, `pipeline/classification.py`)
Preprocessing constants:
- `DEFAULT_PATCH_SIZE = 64`
- `DEFAULT_STRIDE = 224`
- `MODEL_INPUT_SIZE = 224`

Patch handling:
- Low-information patch removal threshold: `std < 0.02`
- If `stride >= patch_size`, stride is auto-adjusted to `patch_size // 2`

Normalization:
- Min-max style normalization to `[0,1]`, clipping, NaN-to-zero
- Batch ImageNet normalization:
  - mean `[0.485, 0.456, 0.406]`
  - std `[0.229, 0.224, 0.225]`

`classify_image()` defaults:
- `patch_size = 128`
- `stride = 64`
- `batch_size = 32`

Reconstruction and smoothing hyperparameters:
- Dominance rebalance trigger: `max_prob > 0.7`
- Rebalance weight formula constant: `+0.1` in `1/(global_probs+0.1)`
- Gaussian smoothing: `kernel_size=[15,15]`, `sigma=[5.0,5.0]`

Spectral correction multipliers in reconstruction:
- Vegetation channel multiplier: `(1 + ndvi)`
- Water channel multipliers: `(1 + ndwi)` and `(1 - clip(ndvi,0,1)*0.5)`
- Urban channel multiplier: `1.1`

NDVI demo-mode thresholds (`classify_with_indices`):
- `ndwi > 0.1` -> Water
- else `ndvi > 0.5` -> Forest
- else `ndvi > 0.3` -> Vegetation
- else Urban

## D) GEE fetch hyperparameters (`pipeline/data_fetch.py`)
- `MAX_CLOUD_COVER = 20` (Landsat cloud filter)
- `DEFAULT_SCALE = 10` meters
- Cache path: `data/satellite_images`

Sentinel-2 collection and masking:
- Dataset: `COPERNICUS/S2_SR_HARMONIZED`
- Cloudiness filter: `CLOUDY_PIXEL_PERCENTAGE < 10`
- SCL keep mask classes: `{4,5,6,7}`

Thumbnail extraction:
- Default dimensions: `512`
- RGB visualization range: `min=0.0`, `max=0.3`
- NDVI/NDWI thumbnail range: `min=-1.0`, `max=1.0`

Landsat-8 optical scaling:
- Multiply `0.0000275`, then add `-0.2`

Cache validity safeguards:
- Reject cached image if `size < 100` or `max < 1e-6`

## E) Dashboard runtime tunables (`dashboard/app.py`)
- Region size slider: min `1`, max `50`, default `5` (km half-width)
- Patch size options: `[128, 224, 64]` (default `128`)
- Stride options: `[64, 32, 96, 112, 128, 224]` (default `64`)
- Year selectors range: `2016` to `2025`
- Default coordinate inputs:
  - latitude `28.6139`
  - longitude `77.2090`
- Demo mode checkbox default: `False`

## F) Environmental metric coefficients (`pipeline/environmental_metrics.py`)
PRI coefficients:
- Urban: `+1.0`
- Forest: `-0.8`
- Vegetation: `-0.5`
- Water: `-0.6`

Environmental health score coefficients:
- SSI component weight: `0.35`
- PRI component weight: `0.35`
- LDI component weight: `0.30`

Sub-score scaling constants:
- `ssi_score = max(0, 100 - 50*SSI)`
- `pri_score = max(0, min(100, 50 - PRI))`
- `ldi_score = max(0, 100 - 5*abs(LDI))`

# Pipeline Explanation
1. **Data loading**
   - User picks location and years in dashboard.
   - Geolocation resolves to a bounding box.
   - Satellite images are fetched from GEE (Sentinel-2 first, Landsat fallback).

2. **Preprocessing**
   - Normalize image values.
   - Keep RGB channels for model path.
   - Split into overlapping patches; keep patch metadata.

3. **Feature extraction**
   - CNN extracts learned features from RGB patches.
   - NDVI/NDWI channels are available when `use_indices=True`.

4. **Model training**
   - Base model trained on EuroSAT.
   - Optional fine-tuning on GEE-derived dataset.

5. **Prediction / classification**
   - Run batch inference on patches.
   - Convert logits to probabilities.
   - Reconstruct full map from overlapping patch probabilities.
   - Group classes into `Urban/Forest/Vegetation/Water`.

6. **Evaluation and analysis**
   - Compute distributions, confidence summaries.
   - Compute transitions between T1 and T2.
   - Compute environmental metrics and health score.
   - Visualize all outputs in Streamlit dashboard.

# Code Structure
There is no single `main.py`/`model.py` split. Equivalent responsibilities are:

- `dashboard/app.py`
  - End-user interface and full runtime orchestration
  - Calls data fetch, classification, transition, and metrics modules

- `train_model.py`
  - Base model training entry point for EuroSAT

- `finetune_gee.py`
  - GEE dataset generation + fine-tuning entry point

- `pipeline/data_fetch.py`
  - GEE auth/init, Sentinel-2 + Landsat retrieval, cloud masking, caching, NDVI/NDWI support

- `pipeline/preprocessing.py`
  - Normalization, patch extraction, tensor batch preparation

- `pipeline/classification.py`
  - Model loading, patch inference, probability reconstruction, distributions, confidence maps

- `pipeline/transition_analysis.py`
  - Transition matrices, change maps, major transitions

- `pipeline/environmental_metrics.py`
  - SSI, PRI, green cover change, urban expansion, LDI, environmental health score

- `utils/geolocation.py`
  - Geocoding and bounding box construction

# Important Code Snippets
## Model definition (EfficientNet head replacement)
```python
def create_model(num_classes=10):
    model = EfficientNet.from_pretrained('efficientnet-b0')
    in_features = model._fc.in_features
    model._fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, num_classes)
    )
    return model
```

## Training loop (base training core)
```python
for images, labels in train_loader:
    images, labels = images.to(device), labels.to(device)
    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
```

## Feature extraction logic (NDVI/NDWI in Sentinel-2 fetch)
```python
rgb = img.select(["B4", "B3", "B2"]).divide(10000)
ndvi = img.normalizedDifference(["B8", "B4"]).rename("NDVI")
ndwi = img.normalizedDifference(["B3", "B8"]).rename("NDWI")
return rgb.addBands(ndvi).addBands(ndwi)
```

## Prediction logic (softmax + reconstruction)
```python
outputs = model(tensor_batch)
probs = torch.softmax(outputs, dim=1)
confs, preds = torch.max(probs, dim=1)
```

# Evaluation Metrics and Formulas
Below formulas are taken directly from implemented logic or inferred from exact code operations.

## 1) Training Accuracy (train/val/test)
- **What it measures**: fraction of correctly classified samples.
- **Code logic**: compares predicted class (`argmax`) with true labels.
$$
\text{Accuracy}(\%) = \frac{\text{# correct predictions}}{\text{# total samples}} \times 100
$$

## 2) Cross-Entropy Loss
- **What it measures**: classification error on logits.
- **Code logic**: `nn.CrossEntropyLoss()`.
- **Inferred formula** (per sample):
$$
\mathcal{L}_{CE} = -\log\left(\frac{e^{z_y}}{\sum_{c=1}^{C} e^{z_c}}\right)
$$
where \(z\) are logits and \(y\) is the true class index.

## 3) Class Distribution Percentage
- **What it measures**: area share per class in final map.
- **Code logic** (`compute_distribution`):
$$
\text{ClassPct}_k = \frac{N_k}{N_{\text{pixels}}} \times 100
$$
where \(N_k\) is pixel count of class \(k\).

## 4) Transition Matrix (raw)
- **What it measures**: pixel flow from class \(i\) at \(T1\) to class \(j\) at \(T2\).
- **Code logic** (`compute_transition_matrix`):
$$
T_{i,j} = \sum \mathbf{1}\{M_{T1}=i \land M_{T2}=j\}
$$

## 5) Row-normalized Transition Matrix
- **What it measures**: where pixels from one source class move.
- **Code logic** (`normalize_matrix`):
$$
\hat{T}_{i,j} = \frac{T_{i,j}}{\sum_j T_{i,j}} \times 100
$$

## 6) Global-normalized Transition Matrix
- **What it measures**: total-area percentage per transition.
- **Code logic** (`normalize_matrix_global`):
$$
\tilde{T}_{i,j} = \frac{T_{i,j}}{\sum_{i,j} T_{i,j}} \times 100
$$

## 7) Changed Area Percentage
- **What it measures**: fraction of pixels that changed class.
- **Code logic** (`compute_change_map`, `full_transition_analysis`):
$$
\text{ChangedPct} = \frac{\sum \mathbf{1}\{M_{T1} \neq M_{T2}\}}{N_{\text{pixels}}} \times 100
$$

## 8) Confidence Mean / Min
- **What it measures**: certainty summary from softmax outputs.
- **Code logic**:
$$
\text{conf}_n = \max_c p_{n,c}, \quad
\text{ConfidenceMean} = \frac{1}{N}\sum_n \text{conf}_n, \quad
\text{ConfidenceMin} = \min_n \text{conf}_n
$$

# Environmental Indices (if applicable)
Implemented in `pipeline/environmental_metrics.py`.

Let:
- \(U\): urban percentage
- \(F\): forest percentage
- \(V\): vegetation percentage
- \(W\): water percentage
- \(G = F + V\): green cover

## 1) Sustainability Stress Index (SSI)
- **Represents**: pressure from urban area relative to natural cover.
- **Formula**:
$$
SSI = \frac{U}{F + V + W}
$$
- **Explanation**: higher SSI means higher stress.

## 2) Pollution Risk Index (PRI)
- **Represents**: weighted urban pressure offset by natural buffers.
- **Formula**:
$$
PRI = (1.0)U - (0.8)F - (0.5)V - (0.6)W
$$
- **Explanation**: higher PRI means more pollution risk.

## 3) Green Cover Change
- **Represents**: change in natural green area between two periods.
- **Formula**:
$$
G_{T1} = F_{T1} + V_{T1}, \quad G_{T2} = F_{T2} + V_{T2}
$$
$$
\Delta G = G_{T2} - G_{T1}
$$
$$
\Delta G_{\%} = 
\begin{cases}
\frac{\Delta G}{G_{T1}} \times 100, & G_{T1} > 0 \\
0, & G_{T1}=0
\end{cases}
$$

## 4) Urban Expansion
- **Represents**: urban growth/shrink between \(T1\) and \(T2\).
- **Formula**:
$$
\Delta U = U_{T2} - U_{T1}
$$
$$
\Delta U_{\%} = 
\begin{cases}
\frac{\Delta U}{U_{T1}} \times 100, & U_{T1} > 0 \\
0, & U_{T1}=0
\end{cases}
$$

## 5) Land Degradation Index (LDI)
- **Represents**: combined loss of green and water cover.
- **Variables**:
$$
\text{GreenLoss} = G_{T1} - G_{T2}, \quad \text{WaterLoss} = W_{T1} - W_{T2}
$$
- **Formula in code**:
$$
LDI = \text{GreenLoss} + \text{WaterLoss}
$$

## 6) Environmental Health Score (0–100)
- **Represents**: aggregate health from SSI, PRI, and LDI.
- **Sub-scores**:
$$
SSI_{score} = \max(0,\ 100 - 50\cdot SSI)
$$
$$
PRI_{score} = \max(0,\ \min(100,\ 50 - PRI))
$$
$$
LDI_{score} = \max(0,\ 100 - 5\cdot |LDI|)
$$
- **Final weighted score**:
$$
Health = 0.35\cdot SSI_{score} + 0.35\cdot PRI_{score} + 0.30\cdot LDI_{score}
$$
Then clipped to \([0,100]\).

# Results
The repository produces the following practical outputs:
- Land cover maps for two time periods
- Pixel-wise confidence maps
- Class distribution summaries
- Transition matrices and major land cover transitions
- Environmental indices (SSI, PRI, LDI, Health Score)

Training scripts also provide:
- Base model checkpoint (`models/efficientnet_model.pth`)
- Fine-tuned checkpoint (`models/finetuned_model.pth`)
- Training/validation history (`models/training_history.json`)

# Future Improvements
- Add a dedicated labeled real-world validation dataset for stronger benchmarking.
- Track precision/recall/F1 as persisted metrics in training logs.
- Add ablation studies (RGB-only vs RGB+indices) in controlled experiments.
- Introduce temporal modeling with >2 timestamps for trend forecasting.
- Add uncertainty calibration (temperature scaling) for confidence reliability.
- Improve geocoding robustness with optional offline coordinate lists.

# Conclusion
This project delivers a complete machine vision pipeline for environmental monitoring using satellite imagery. It integrates data retrieval, preprocessing, classification, temporal transition analysis, and environmental scoring into a single dashboard-driven workflow. The design supports both baseline model training (EuroSAT) and adaptation to real imagery (GEE-derived fine-tuning), making it suitable for technical demonstrations, academic reporting, and future research extensions.
