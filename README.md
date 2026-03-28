# 🌍 Land Cover Monitoring System

A deep learning-based system for **land cover classification and environmental change detection** using satellite imagery from Google Earth Engine.

---

## 🚀 Overview

This project analyzes satellite images from two different years to:

* Classify land cover (Urban, Vegetation, Water, Forest)
* Detect environmental changes over time
* Visualize results through an interactive dashboard

It combines **deep learning + remote sensing + geospatial analysis**.

---

## 🛰️ Key Features

* 🌐 Fetch satellite data using Google Earth Engine (GEE)
* 🧠 EfficientNet-B0 model for classification
* 🌱 NDVI & NDWI spectral indices for improved accuracy
* 🧩 Patch-based inference with overlap
* 📊 Change detection (year-to-year comparison)
* 📈 Interactive Streamlit dashboard
* 🔥 Real-time visualization (maps, confidence, transitions)

---

## 🧠 Model Details

* **Architecture:** EfficientNet-B0
* **Input:** 224×224 RGB patches
* **Training Dataset:** EuroSAT
* **Classes:**

  * Urban
  * Forest
  * Vegetation
  * Water

---

## 🌍 Data Pipeline

* Satellite Sources:

  * Sentinel-2 (primary)
  * Landsat-8 (fallback)

* Bands Used:

  * RGB (B4, B3, B2)
  * NDVI (vegetation index)
  * NDWI (water index)

* Cloud Masking:

  * Sentinel-2 → SCL-based filtering
  * Landsat-8 → QA_PIXEL masking

---

## 🧩 Processing Workflow

1. Fetch satellite image (GEE)
2. Compute NDVI & NDWI
3. Divide image into overlapping patches
4. Run model inference on patches
5. Merge predictions into full map
6. Apply spectral correction (NDVI/NDWI)
7. Generate:

   * Land cover maps
   * Confidence maps
   * Change detection analysis

---

## 📊 Outputs

* 🗺️ Land Cover Classification Maps
* 🔍 Model Confidence Heatmaps
* 📉 Land Cover Distribution
* 🔄 Transition Matrix (Change Analysis)

---

## ⚠️ Limitations

* Model trained on EuroSAT → domain shift on real-world data
* Patch-based inference may introduce block artifacts
* Accuracy can vary depending on location and image quality

---

## 📥 Model Weights

Due to GitHub size limits, the trained model is hosted externally.

👉 Download from:
https://drive.google.com/file/d/1zSOECnW7mE08SjbgUo5mDXbMD_wJtZT6/view?usp=sharing

Place the file in:

```bash
models/efficientnet_model.pth
```

---

## ▶️ How to Run

```bash
git clone https://github.com/payal836/land-cover-monitoring.git
cd land-cover-monitoring

pip install -r requirements.txt
streamlit run dashboard/app.py
```


---

## 🔮 Future Improvements

* Fine-tune model on real satellite imagery
* Use segmentation models (U-Net, DeepLab)
* Improve spatial consistency
* Add more land cover classes

---

## 👩‍💻 Author

**Payal Ahuja**
Computer Science Engineering Student

---

## 💡 Tech Stack

* Python
* PyTorch
* Streamlit
* Google Earth Engine
* NumPy / OpenCV

---
