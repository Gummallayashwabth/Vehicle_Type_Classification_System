# Vehicle Type Classification System
# CNN-Based Traffic Image Analysis | Machine Learning Project — Phase 2


# Project Overview

This project implements a CNN-based vehicle type classification system that identifies vehicle categories (Car, Truck, Bus, Motorcycle) from traffic images. It compares a custom-designed CNN against two transfer learning architectures — MobileNetV2 and EfficientNetB0 — and includes Grad-CAM explainability, error analysis, and deployment evaluation.

Idea 28 of 75 from the CNN-Based Image Dataset Project Idea Book  
Applied field: Transportation and Traffic Intelligence

---

Research Questions

 Research Question 

RQ1  How accurately can CNN-based models classify vehicle types from traffic images? |
RQ2  Which model (custom CNN vs transfer learning) gives the best accuracy-efficiency trade-off? |
RQ3  How do preprocessing, augmentation, and class-imbalance handling affect robustness? |
RQ4  Do Grad-CAM visualisations show models focusing on meaningful vehicle features? |
RQ5  What are the main failure patterns and deployment limitations? |



Dataset: [Vehicle Type Recognition — Kaggle]

(https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition)

| Property | Value |
|----------|-------|
| Classes | 4 (Car, Truck, Bus, Motorcycle) |
| Image type | RGB colour images |
| Input size (model) | 224 × 224 pixels |
| Source | Kaggle (kaggleashwin) |

---

## 🏗️ Project Structure


vehicle-type-classification/
│
├── vehicle_type_classification.ipynb   ← Main Kaggle notebook (full implementation)
├── proposal.docx                       ← Project proposal document
├── README.md                           ← This file
│
├── outputs/                            ← Generated figures (auto-created during run)
│   ├── 01_class_distribution.png
│   ├── 02_sample_images.png
│   ├── 03_augmented_samples.png
│   ├── 04_cnn_training_curves.png
│   ├── 05_mobilenet_training_curves.png
│   ├── 06_efficientnet_training_curves.png
│   ├── cm_Custom_CNN.png
│   ├── cm_MobileNetV2.png
│   ├── cm_EfficientNetB0.png
│   ├── roc_Custom_CNN.png
│   ├── roc_MobileNetV2.png
│   ├── roc_EfficientNetB0.png
│   ├── 11_gradcam_custom_cnn.png
│   ├── 12_error_analysis.png
│   ├── 13_final_summary.png
│   ├── model_comparison.csv
│   └── best_model_final.keras


## 🔬 Methodology

### Data Pipeline
1. Load dataset from Kaggle; explore class distribution
2. Clean dataset (remove corrupted/duplicate images)
3. Stratified split: **70% train / 15% validation / 15% test**
4. Resize to 224×224 and normalise pixel values to [0, 1]
5. Apply data augmentation to training set only

### Data Augmentation
- Horizontal flip, rotation (±20°), width/height shift (15%)
- Zoom [0.85–1.15], brightness [0.8–1.2], shear (10%)

### Models
| Model | Type | Training Strategy |
|-------|------|-------------------|
| Custom CNN | 4 conv blocks + GAP head | Train from scratch |
| MobileNetV2 | Transfer learning | Phase 1: head-only → Phase 2: fine-tune last 30 layers |
| EfficientNetB0 | Transfer learning | Phase 1: head-only → Phase 2: fine-tune last 30 layers |

### Evaluation
- Accuracy, Precision, Recall, F1-Score (per class, macro, weighted)
- Confusion Matrix, ROC-AUC (one-vs-rest)
- Inference time per image (ms)
- Grad-CAM explainability
- Misclassification error analysis

---

## 🚀 How to Run

### Option A — Kaggle Notebook (Recommended)
1. Go to [https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition](https://www.kaggle.com/datasets/kaggleashwin/vehicle-type-recognition)
2. Click **"New Notebook"** on the dataset page
3. Upload `vehicle_type_classification.ipynb` or copy the code
4. Enable GPU: Settings → Accelerator → **GPU T4 x2**
5. Click **"Run All"**

## 📊 Expected Results

| Model | Expected Accuracy | Expected Macro F1 |
|-------|-------------------|-------------------|
| Custom CNN | 70–82% | 0.68–0.80 |
| MobileNetV2 | 88–94% | 0.87–0.93 |
| EfficientNetB0 | 90–96% | 0.89–0.95 |

*Actual results will vary based on dataset split and GPU/hardware.*

---

## 📈 Output Figures

The notebook automatically saves the following figures to `/kaggle/working/outputs/`:

- **Class distribution** — bar chart and pie chart
- **Sample images** — 5 samples per vehicle class
- **Augmented samples** — training data after augmentation
- **Training curves** — accuracy and loss per epoch for all 3 models
- **Confusion matrices** — heatmaps for all 3 models
- **ROC curves** — one-vs-rest AUC for all 3 models
- **Grad-CAM** — explainability visualisations (original, heatmap, overlay)
- **Error analysis** — misclassified images with true/predicted labels
- **Comparison dashboard** — final accuracy, F1, and inference time summary

## 🔍 Grad-CAM Explainability

Grad-CAM (Gradient-weighted Class Activation Mapping) highlights which image regions most influenced the model's prediction. This is used to:
- Verify that correct predictions focus on vehicle body features
- Identify why misclassifications occur (background attention, occlusion)
- Support trustworthy deployment discussion

---
