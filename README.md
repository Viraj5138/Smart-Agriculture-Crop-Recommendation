
# Smart Agriculture Crop Recommendation using Ensemble Learning

**Project #22 — B.Tech AI & Data Science Machine Learning Project**

## Overview
An end-to-end machine learning decision-support system that recommends the most suitable crop to cultivate among **22 crop classes** based on seven soil nutrient and climatic parameters (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`). The project benchmarks three individual classifiers (**K-Nearest Neighbors**, **Random Forest**, **Extra Trees**) alongside a **Soft Voting Ensemble**, selects the best model via leak-free **5-Fold Stratified Cross-Validation**, and deploys the trained artifact in a **Streamlit** web application.

## Problem Statement
Selecting an unsuitable crop for local soil fertility and climate leads to poor yield and wasted agricultural inputs. Given seven measurable soil and environmental features, this multiclass classification system predicts the best-fitting crop along with top-3 class probabilities to support data-driven planting decisions.

## Dataset Description & Source
- **Source:** [Crop Recommendation Dataset — Kaggle (Atharva Ingle)](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset)
- **Verified Characteristics (`data/Crop_recommendation.csv`):**
  - **2,200** records, **8** columns (`7` numerical features + `1` target `label`)
  - **0** missing values, **0** duplicate rows
  - **22** balanced crop classes (**100** samples per crop)

### Input Features
| Feature | Unit / Scale | Verified Range (Min – Max) | Agricultural Role |
| :--- | :--- | :---: | :--- |
| `N` | Soil Nitrogen ratio | `0.00 – 140.00` | Vegetative leaf growth & chlorophyll synthesis |
| `P` | Soil Phosphorus ratio | `5.00 – 145.00` | Root formation, flowering & energy transfer |
| `K` | Soil Potassium ratio | `5.00 – 205.00` | Water balance, drought resistance & fruit quality |
| `temperature` | °C | `8.83 – 43.68` | Germination speed & metabolic rate |
| `humidity` | % | `14.26 – 99.98` | Transpiration & atmospheric moisture stress |
| `ph` | 0–14 scale | `3.50 – 9.94` | Soil nutrient bioavailability |
| `rainfall` | mm | `20.21 – 298.56` | Natural water availability |

## Repository Structure
```text
Smart-Agriculture-Crop-Recommendation/
├── data/
│   └── Crop_recommendation.csv
├── models/
│   └── best_crop_model.joblib
├── notebooks/
│   └── crop_recommendation.ipynb
├── app.py
├── requirements.txt
├── README.md
└── REPORT_AND_VIVA_GUIDE.md