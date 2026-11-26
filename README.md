# 🌱 Smart Agriculture Crop Recommendation using Ensemble Learning

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ensemble%20ML-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Submission%20Ready-2E7D32)

> **Project #22 — B.Tech AI & Data Science Machine Learning Project**  
> An end-to-end, leakage-free multiclass classification system and Streamlit web application that recommends the most suitable crop among **22 agricultural classes** based on soil macronutrients (`N`, `P`, `K`), soil pH, and local climatic parameters (`temperature`, `humidity`, `rainfall`).

---

## Table of Contents
1. [Problem Statement & Motivation](#1-problem-statement--motivation)
2. [System Architecture & ML Pipeline](#2-system-architecture--ml-pipeline)
3. [Dataset Overview & Key EDA Findings](#3-dataset-overview--key-eda-findings)
4. [Preprocessing & Data Leakage Prevention](#4-preprocessing--data-leakage-prevention)
5. [Models Evaluated](#5-models-evaluated)
6. [Experimental Results & Model Selection](#6-experimental-results--model-selection)
7. [Feature Importance & Error Analysis](#7-feature-importance--error-analysis)
8. [Streamlit Web Application](#8-streamlit-web-application)
9. [Repository Structure](#9-repository-structure)
10. [Installation & Usage](#10-installation--usage)
11. [Limitations & Responsible AI](#11-limitations--responsible-ai)
12. [Future Scope](#12-future-scope)
13. [Conclusion](#13-conclusion)
14. [References](#14-references)

---

## 1. Problem Statement & Motivation

Selecting an unsuitable crop for local soil chemistry and weather patterns leads to poor yield, wasted fertilizer, and financial stress for farmers. This project frames crop recommendation as a **22-class supervised classification problem**:

- **Input:** A 7-dimensional numerical soil and climate profile `[N, P, K, temperature, humidity, ph, rainfall]`.
- **Output:** The recommended crop class along with **Top-3 calibrated class probabilities** and transparent side-by-side predictions from four trained classifiers.

---

## 2. System Architecture & ML Pipeline

```text
Crop_recommendation.csv (2,200 x 8)
        │
        ▼
[Phase 1] Data Quality Checks & EDA (Distributions, Correlations, Rainfall Niches)
        │
        ▼
[Phase 2] 80:20 Stratified Split (random_state=42) ──► Held-Out Test Set (440 rows, 20/class)
        │                                                       │
        ▼                                                       │ (Locked until final evaluation)
Training Set (1,760 rows, 80/class)                             │
        │                                                       │
        ├──► KNN Pipeline [StandardScaler -> KNN]               │
        ├──► Random Forest (100 trees)                          │
        ├──► Extra Trees (100 trees)                            │
        └──► Soft Voting Ensemble (KNN + RF + ET)               │
        │                                                       │
        ▼                                                       ▼
[Phase 5] 5-Fold Stratified CV (X_train only) ──────► Final Test Evaluation & 22x22 Confusion Matrix
        │
        ▼
[Phase 6-7] Feature Importance, Error Analysis & Export -> models/best_crop_model.joblib
        │
        ▼
[Phase 8] Streamlit Web App (app.py — Inference Only, Zero Retraining)
```

---

## 3. Dataset Overview & Key EDA Findings

- **Source:** [Crop Recommendation Dataset on Kaggle (Atharva Ingle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) — curated and augmented from Indian agricultural/ICAR climate and fertilizer records.
- **Verified Schema (`data/Crop_recommendation.csv`):**
  - **Dimensions:** `2,200` rows × `8` columns (`7` numerical inputs + `1` target `label`)
  - **Data Quality:** `0` missing values, `0` exact duplicate rows
  - **Class Balance:** `22` unique crop classes with **exactly `100` samples per crop**

### Feature Summary & Agricultural Significance

| Feature | Unit / Scale | Verified Range (Min – Max) | Mean ± Std | Skewness | Agricultural Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`N`** | Soil Nitrogen ratio | `0.00 – 140.00` | `50.55 ± 36.92` | `+0.51` | Drives vegetative leaf growth & chlorophyll synthesis |
| **`P`** | Soil Phosphorus ratio | `5.00 – 145.00` | `53.36 ± 32.99` | `+1.01` | Supports root development, flowering & energy transfer |
| **`K`** | Soil Potassium ratio | `5.00 – 205.00` | `48.15 ± 50.65` | `+2.38` | Regulates water balance, drought tolerance & fruit quality |
| **`temperature`** | °C | `8.83 – 43.68` | `25.62 ± 5.06` | `+0.18` | Controls germination rate & metabolic speed |
| **`humidity`** | % | `14.26 – 99.98` | `71.48 ± 22.26` | `-1.09` | Governs transpiration & atmospheric moisture stress |
| **`ph`** | 0–14 scale | `3.50 – 9.94` | `6.47 ± 0.77` | `+0.28` | Controls chemical bioavailability of soil nutrients |
| **`rainfall`** | mm | `20.21 – 298.56` | `103.46 ± 54.96` | `+0.97` | Determines natural water supply across agro-climatic zones |

### Key EDA Insights
1. **Severe Scale Disparity:** `ph` spans `~6.4` units (`std = 0.77`) while `rainfall` spans `~278` units (`std = 54.96`) and `K` spans `200` units (`std = 50.65`). This proves why distance-based models like KNN require feature scaling.
2. **Legitimate Crop-Specific Outliers:** High `K` values (up to `205`) represent genuine fruit crop profiles (e.g., apples, grapes) rather than sensor corruption; therefore, global outlier removal was intentionally avoided.
3. **Strongest Feature Correlations:** `P` vs `K` (`r = +0.736`), `N` vs `P` (`r = -0.231`), and `temperature` vs `humidity` (`r = +0.205`).
4. **Rainfall Niche Separation & Overlap:** Water-intensive crops (`rice`: mean `236.18 mm`, `coconut`: `175.69 mm`, `jute`: `174.79 mm`) separate sharply from arid/semi-arid crops (`muskmelon`: `24.69 mm`, `lentil`: `45.68 mm`, `mungbean`: `48.40 mm`), with a narrow overlap band around `182–200 mm` between rice and jute.

---

## 4. Preprocessing & Data Leakage Prevention

Strict leakage-prevention rules were enforced throughout development:

- **Canonical Feature Ordering:** Locked to `["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]` across the notebook, `.joblib` artifact, and `app.py`.
- **80:20 Stratified Split (`random_state=42`):** Partitioned **before** any scaling, yielding `1,760` training rows (`80` per crop) and `440` held-out test rows (`20` per crop) with `0` index overlap.
- **No Global Scaling:** `X_train` and `X_test` remain in raw agricultural units for tree ensembles (which are invariant to monotonic feature scaling).
- **Pipeline-Encapsulated Scaling for KNN:** `StandardScaler` is placed strictly inside `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])`, guaranteeing scaling statistics ($\mu, \sigma$) are computed exclusively on training folds (verified via `n_samples_seen_ == 1760`) and never leak test/validation data during 5-fold cross-validation.
- **Held-Out Test Integrity:** `X_test` and `y_test` were never used for cross-validation or hyperparameter tuning.

---

## 5. Models Evaluated

1. **K-Nearest Neighbors (`KNN`):** `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])` — non-parametric, distance-based baseline ($k=5$, Euclidean distance).
2. **Random Forest (`Random Forest`):** `RandomForestClassifier(n_estimators=100, random_state=42)` — bagging ensemble using bootstrap sampling and Gini-optimal splits over random feature subsets.
3. **Extra Trees (`Extra Trees`):** `ExtraTreesClassifier(n_estimators=100, random_state=42)` — extremely randomized trees that sample split thresholds randomly rather than exhaustively, reducing variance and training time.
4. **Soft Voting Ensemble (`Soft Voting`):** `VotingClassifier(estimators=[('knn', knn_pipeline), ('rf', random_forest), ('et', extra_trees)], voting='soft')` — averages 22-class predicted probability distributions across all three diverse base models.

---

## 6. Experimental Results & Model Selection

All four models were evaluated using **5-Fold Stratified Cross-Validation** strictly on `(X_train, y_train)` (`1,760` rows) and benchmarked on the identical held-out test set `(X_test, y_test)` (`440` rows):

| Model | 5-Fold Stratified CV Acc | Held-Out Test Acc | Errors (`/440`) | Macro Precision | Macro Recall | Macro F1 | Train Time (s) | Infer Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN (`Pipeline`)** | `0.9653 ± 0.0121` | `0.9795` | `9` | `0.9804` | `0.9795` | `0.9793` | `0.02374` | `0.01160` |
| **Random Forest** | `0.9938 ± 0.0061` | `0.9955` | `2` | `0.9957` | `0.9955` | `0.9955` | `0.65332` | `0.02486` |
| **Extra Trees (Selected)** | **`0.9938 ± 0.0033`** | **`0.9955`** | **`2`** | **`0.9957`** | **`0.9955`** | **`0.9955`** | **`0.36554`** | `0.03102` |
| **Soft Voting** | `0.9869 ± 0.0058` | `0.9977` | `1` | `0.9978` | `0.9977` | `0.9977` | `1.47724` | `0.10979` |

### Why **Extra Trees** Was Selected Over Soft Voting
Rather than automatically assuming the ensemble is best, model selection was driven by cross-validation generalization:
- **Higher & More Stable Generalization:** On 5-Fold Stratified CV across `X_train`, **Extra Trees** (`0.9938 ± 0.0033`) and **Random Forest** (`0.9938 ± 0.0061`) both outperformed equal-weighted **Soft Voting** (`0.9869 ± 0.0058`). Because KNN (`0.9653` CV) receives an equal `1/3` vote, its weaker probability estimates pulled Soft Voting down on some validation folds despite Soft Voting edging out 1 additional test row (`439/440` vs `438/440`).
- **Lowest Variance & Faster Training:** Between the two tied top CV models, **Extra Trees** achieved nearly half the fold-to-fold standard deviation (`±0.0033` vs `±0.0061`) and trained almost twice as fast (`0.36554s` vs `0.65332s`).
- **Full Transparency in Deployment:** All four fitted models (`KNN`, `Random Forest`, `Extra Trees`, and `Soft Voting`) are saved in `models/best_crop_model.joblib` and displayed side-by-side in the Streamlit app.

---

## 7. Feature Importance & Error Analysis

### Feature Importance (Gini Impurity Reduction)
- **Top Drivers:** `rainfall`, `humidity`, and macronutrients (`K`, `P`, `N`) account for the largest impurity reductions in both Random Forest and Extra Trees because they cleanly separate broad climatic and soil-fertility niches.
- **Boundary Refiners:** `temperature` and `ph` separate crops with overlapping moisture and nutrient requirements.
- **Causal Caveat:** Feature importance reflects **predictive usefulness within this dataset**, not biological causation. Strongly correlated features (`P` and `K`, `r = +0.736`) share split credit.

### Actual Misclassifications (`Extra Trees` — `2 / 440` Errors)
Inspecting the full `22 × 22` confusion matrix confirmed `20/20` accuracy on 20 of the 22 crop classes, with only **2 off-diagonal errors**:
1. **`rice` → `jute` (1 sample):** Both are warm, humid, high-rainfall monsoon crops whose rainfall ranges overlap between `182–200 mm` with similar NPK profiles.
2. **`lentil` → `mothbeans` (1 sample):** Both are low-rainfall, nitrogen-fixing legumes adapted to semi-arid climates with overlapping low-N and pH ranges.

---

## 8. Streamlit Web Application

`app.py` is a polished, single-file Streamlit interface that loads `models/best_crop_model.joblib` using `@st.cache_resource` (zero retraining at runtime).

### Features
- Seven interactive sliders calibrated to the verified dataset ranges (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`).
- Prominent **Recommend Crop** button displaying the primary recommendation (`Extra Trees`) and confidence score.
- **Top-3 Crop Probabilities** horizontal bar chart and formatted probability table.
- **Multi-Model Comparison Table** showing live predictions and confidence from `KNN`, `Random Forest`, `Extra Trees`, and `Soft Voting`, plus a consensus indicator.
- Graceful error handling if `models/best_crop_model.joblib` is missing and a clear Responsible AI advisory disclaimer.

### Sample Test Profiles for Live Demo
| Demo Scenario | `N` | `P` | `K` | `Temp (°C)` | `Humidity (%)` | `pH` | `Rainfall (mm)` | Expected Crop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **High-Rainfall Monsoon** | `90` | `42` | `43` | `21.0` | `82.0` | `6.5` | `230.0` | `rice` |
| **Low-Rainfall Dry** | `100` | `18` | `50` | `29.0` | `92.0` | `6.4` | `25.0` | `muskmelon` |

---

## 9. Repository Structure

```text
Smart-Agriculture-Crop-Recommendation/
│
├── data/
│   └── Crop_recommendation.csv       # Raw dataset (2,200 rows, 22 balanced crops)
│
├── models/
│   └── best_crop_model.joblib        # Serialized fitted models, feature order & metadata
│
├── notebooks/
│   └── crop_recommendation.ipynb     # End-to-end EDA, preprocessing, CV, evaluation & export
│
├── app.py                            # Single-file Streamlit web application (inference only)
├── requirements.txt                  # Exact tested Python dependency versions
├── README.md                         # Project documentation & verified experimental summary
├── REPORT_AND_VIVA_GUIDE.md          # Complete 17-section academic report + Top 10 Viva Q&A
└── .gitignore                        # Excludes virtual environments and cache files
```

---

## 10. Installation & Usage

### Prerequisites
- Python `3.10+` (Windows 64-bit CPython recommended)

### 1. Clone & Set Up Virtual Environment (Windows Git Bash)
```bash
git clone https://github.com/Viraj5138/Smart-Agriculture-Crop-Recommendation.git
cd Smart-Agriculture-Crop-Recommendation

py -3 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook (Optional — artifact is already included)
```bash
python -m ipykernel install --user --name=crop-rec-env --display-name="Python (Crop Rec)"
jupyter notebook notebooks/crop_recommendation.ipynb
```
Execute all cells top to bottom to reproduce all EDA plots, cross-validation metrics, confusion matrix, error analysis, and regenerate `models/best_crop_model.joblib`.

### 3. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

---

## 11. Limitations & Responsible AI

- **Curated Dataset Nature:** `Crop_recommendation.csv` has perfectly balanced classes (`100`/crop), zero missing values, and clean clusters. Real-world field sensor data contains noise, missing readings, and class imbalance, meaning real-world accuracy will be lower than `99.55%`.
- **Missing Agronomic Variables:** Does not incorporate soil texture (clay/loam/sandy), drainage, organic carbon, salinity, pest/disease history, or prior crop rotation.
- **No Irrigation or Market Context:** Rainfall alone ignores canal/drip/borewell irrigation availability, and agronomic suitability does not account for seed/fertilizer costs, MSP, or local market demand.
- **Advisory Role Only:** This application is strictly an **educational decision-support tool** and must not replace certified local soil testing (e.g., Soil Health Card labs) or guidance from qualified agricultural experts.

---

## 12. Future Scope

- Integrate live district-level weather APIs (e.g., IMD / OpenWeather) and IoT NPK/soil-moisture sensors.
- Incorporate soil texture, irrigation availability, and market price data for profit-aware recommendations.
- Experiment with **weighted Soft Voting** (assigning higher weights to tree ensembles than KNN) and probability calibration on larger, real-world noisy agricultural datasets.

---

## 13. Conclusion

This project demonstrates a complete, academically rigorous machine learning workflow—from data verification and leak-free preprocessing to cross-validated model selection, error analysis, serialization, and web deployment. Using 5-Fold Stratified Cross-Validation prevented over-relying on a single held-out split and objectively identified **Extra Trees** (`0.9938 ± 0.0033` CV accuracy, `0.9955` held-out test accuracy, `0.9955` Macro F1, `0.36554s` training time) as the strongest and most stable model, while deploying all four models inside an interactive Streamlit application for transparent comparison.

---

## 14. References

1. Ingle, A. (2020). *Crop Recommendation Dataset*. Kaggle. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
