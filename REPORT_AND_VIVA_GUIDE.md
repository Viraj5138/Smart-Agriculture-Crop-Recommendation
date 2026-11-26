# Project Report & Viva Guide
## Smart Agriculture Crop Recommendation using Ensemble Learning (Project #22)

---

### 1. Abstract
This project develops a supervised multiclass machine learning system to recommend the most suitable crop among 22 agricultural classes using seven soil and climatic parameters: Nitrogen (N), Phosphorus (P), Potassium (K), Temperature, Humidity, Soil pH, and Rainfall. Using the 2,200-sample `Crop_recommendation.csv` dataset and a leak-free 80:20 stratified train-test split (`random_state=42`), we benchmarked three individual models—K-Nearest Neighbors (inside a `StandardScaler` Pipeline), Random Forest, and Extra Trees—against a Soft Voting Ensemble via 5-Fold Stratified Cross-Validation. Extra Trees achieved the strongest cross-validation generalization (`0.9938 ± 0.0033`) alongside `0.9955` held-out test accuracy (`438/440`, Macro F1 `0.9955`) and fast training (`0.36554s`), while Soft Voting reached `0.9977` on the held-out test split (`0.9869 ± 0.0058` CV). All fitted models were serialized via `joblib` and deployed in an interactive Streamlit web application providing top-3 crop probabilities and multi-model comparisons.

### 2. Introduction
Agriculture remains the economic backbone of India, yet crop selection often relies on generational intuition rather than quantitative soil and weather profiling. Precision agriculture applies data science to match soil chemistry and local climate to optimal crops, reducing fertilizer waste, water stress, and yield failure. Ensemble learning is particularly well-suited for tabular agronomic data because it captures non-linear interactions across nutrients, pH, and rainfall without requiring manual feature engineering.

### 3. Problem Statement
Given a 7-dimensional numerical vector `[N, P, K, temperature, humidity, ph, rainfall]`, formulate and deploy a reproducible, leakage-free multiclass classification pipeline that predicts the optimal crop class $y \in \{1, \dots, 22\}$ and outputs calibrated class probability rankings for decision support.

### 4. Objectives
1. Perform comprehensive data validation and Exploratory Data Analysis (EDA) on `Crop_recommendation.csv`.
2. Design a leak-free preprocessing workflow using stratified splitting and scikit-learn `Pipeline`.
3. Train and benchmark KNN, Random Forest, Extra Trees, and a Soft Voting Classifier on identical splits.
4. Conduct 5-Fold Stratified Cross-Validation, confusion matrix inspection, feature importance analysis, and error analysis.
5. Serialize fitted models into `models/best_crop_model.joblib` and deploy a single-file Streamlit web application (`app.py`).

### 5. Dataset Description
- **File:** `data/Crop_recommendation.csv` (Kaggle — Atharva Ingle, augmented from Indian agricultural/ICAR records).
- **Dimensions:** `2,200` rows × `8` columns (`7` numerical features, `1` categorical target `label`).
- **Quality:** `0` missing values, `0` exact duplicates, `22` crop classes with exactly `100` records per class.
- **Feature Summary:**
  - `N`: `0.00–140.00` (mean `50.55`, std `36.92`, skew `+0.51`)
  - `P`: `5.00–145.00` (mean `53.36`, std `32.99`, skew `+1.01`)
  - `K`: `5.00–205.00` (mean `48.15`, std `50.65`, skew `+2.38`)
  - `temperature`: `8.83–43.68 °C` (mean `25.62`, std `5.06`, skew `+0.18`)
  - `humidity`: `14.26–99.98 %` (mean `71.48`, std `22.26`, skew `-1.09`)
  - `ph`: `3.50–9.94` (mean `6.47`, std `0.77`, skew `+0.28`)
  - `rainfall`: `20.21–298.56 mm` (mean `103.46`, std `54.96`, skew `+0.97`)

### 6. Methodology
1. **Canonical Feature Locking:** Feature order fixed to `["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]` across notebook, saved artifact, and Streamlit app.
2. **Stratified Splitting:** 80:20 stratified train-test split (`1,760` train = `80`/class; `440` test = `20`/class; `random_state=42`, `0` index overlap).
3. **Leakage Prevention:** No global scaling before splitting. `StandardScaler` is encapsulated strictly inside the KNN `Pipeline` so scaling statistics fit only on training folds. `X_test` is never touched during cross-validation or model selection.
4. **Validation & Selection:** 5-Fold Stratified CV on `(X_train, y_train)` determines primary generalization ranking, verified against held-out test accuracy, Macro Precision/Recall/F1, and fold-to-fold stability.

### 7. Exploratory Data Analysis
- **Scale Disparity:** `ph` spans `~6.4` units while `rainfall` spans `~278` units and `K` spans `200` units, proving why distance-based KNN requires standardization.
- **Multimodal Distributions & True Outliers:** High values in `K` (`~200`) represent genuine fruit crop profiles (e.g., apples, grapes), not sensor errors, so outlier deletion was intentionally avoided.
- **Correlations:** Strongest linear correlation is `P` vs `K` (`r = +0.736`), followed by `N` vs `P` (`r = -0.231`) and `temperature` vs `humidity` (`r = +0.205`).
- **Rainfall Separation:** High-rainfall crops (`rice` mean `236.18 mm`, `coconut` `175.69 mm`, `jute` `174.79 mm`) contrast sharply with low-rainfall crops (`muskmelon` `24.69 mm`, `lentil` `45.68 mm`, `mungbean` `48.40 mm`), with a notable overlap band around `182–200 mm` between rice and jute.

### 8. Algorithms Used
1. **K-Nearest Neighbors (`Pipeline([StandardScaler, KNeighborsClassifier])`):** Non-parametric lazy learner classifying samples via majority vote among the $k=5$ closest standardized training points in Euclidean space.
2. **Random Forest (`n_estimators=100, random_state=42`):** Bagging ensemble training 100 decision trees on bootstrap samples and choosing optimal Gini splits across random feature subsets.
3. **Extra Trees (`n_estimators=100, random_state=42`):** Extremely Randomized Trees ensemble selecting split thresholds randomly rather than exhaustively, reducing variance and training time.
4. **Soft Voting Classifier (`voting='soft'`):** Combines KNN, Random Forest, and Extra Trees by averaging their 22-class predicted probability vectors and selecting the class with the highest mean probability.

### 9. Experimental Results
| Model | Mean 5-Fold CV Acc | Std CV Acc | Test Acc | Macro Precision | Macro Recall | Macro F1 | Train (s) | Infer (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN** | `0.9653` | `0.0121` | `0.9795` | `0.9804` | `0.9795` | `0.9793` | `0.02374` | `0.01160` |
| **Random Forest** | `0.9938` | `0.0061` | `0.9955` | `0.9957` | `0.9955` | `0.9955` | `0.65332` | `0.02486` |
| **Extra Trees** | **`0.9938`** | **`0.0033`** | **`0.9955`** | **`0.9957`** | **`0.9955`** | **`0.9955`** | **`0.36554`** | `0.03102` |
| **Soft Voting** | `0.9869` | `0.0058` | `0.9977` | `0.9978` | `0.9977` | `0.9977` | `1.47724` | `0.10979` |

### 10. Model Comparison
- **Tree Ensembles vs. KNN:** Random Forest and Extra Trees outperformed KNN by `+2.85%` in 5-fold CV and `+1.60%` on the held-out test set because decision trees prioritize discriminative features (`rainfall`, `humidity`, `K`) instead of weighting all 7 dimensions equally.
- **Extra Trees vs. Soft Voting:** Although Soft Voting achieved `439/440` (`0.9977`) on the single held-out split, equal-weighted KNN (`0.9653` CV) lowered Soft Voting's 5-fold CV mean to `0.9869`. **Extra Trees** was objectively selected as the best model because it achieved the highest CV mean (`0.9938`), lowest CV variance (`±0.0033`), and fastest tree training time (`0.36554s`).

### 11. Feature Importance
Extracted from both `Random Forest` and `Extra Trees` (see Phase 6.1 plots and table in `notebooks/crop_recommendation.ipynb`):
- `rainfall`, `humidity`, and macronutrients (`K`, `P`, `N`) carry the largest Gini impurity reduction because they cleanly separate macro-climatic and nutrient niches across the 22 crops.
- `temperature` and `ph` refine boundary decisions between agronomically similar crops.
- **Caveat:** Feature importance quantifies predictive contribution to tree splits—not biological causation—and correlated features (`P` and `K`, `r = +0.736`) share split credit.

### 12. Error Analysis
Inspecting the `22 × 22` confusion matrix of the selected **Extra Trees** model (`438/440` correct, `2` errors):
1. **`rice` misclassified as `jute`:** Both are warm, humid, monsoon crops whose rainfall distributions overlap in the `182–200 mm` band with similar soil nutrient levels.
2. **`lentil` misclassified as `mothbeans`:** Both are nitrogen-fixing, low-rainfall legumes thriving in semi-arid conditions with overlapping low-N and pH profiles.

### 13. Application Description
`app.py` is a single-file Streamlit web application that loads `models/best_crop_model.joblib` via `@st.cache_resource` (zero retraining). Users adjust seven dataset-calibrated sliders (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`) and click **Recommend Crop** to view the primary recommendation (`Extra Trees`), a Top-3 probability bar chart and table, side-by-side predictions from all four models (`KNN`, `Random Forest`, `Extra Trees`, `Soft Voting`), and an advisory disclaimer.

### 14. Limitations
1. Curated/augmented dataset with clean, balanced clusters (`100`/class) yields higher benchmark accuracy than noisy real-world farm sensors.
2. Omits soil texture (clay/loam/sandy), organic carbon, salinity, and drainage.
3. Omits pest/disease cycles and prior crop rotation history.
4. Omits irrigation infrastructure and seasonal water availability.
5. Omits economic factors (input costs, MSP, local market demand).
6. Does not capture micro-climatic or geographic altitude variations.
7. Must serve strictly as an advisory decision-support tool alongside certified local soil testing and agricultural experts.

### 15. Future Scope
- Integrate real-time weather APIs (e.g., IMD/OpenWeather) and IoT NPK/moisture soil sensors.
- Incorporate district-level soil texture, irrigation availability, and market price forecasts for profit-aware recommendations.
- Evaluate weighted soft voting (giving higher weights to tree ensembles over KNN) and probability calibration on larger, real-world field datasets.

### 16. Conclusion
We successfully designed, validated, and deployed a leakage-free, reproducible crop recommendation system. Systematic 5-Fold Stratified Cross-Validation prevented over-relying on a single test split and justified selecting **Extra Trees** (`0.9938 ± 0.0033` CV, `0.9955` test accuracy, `0.36554s` training) while preserving all four models in the deployed Streamlit interface for transparent comparison.

### 17. References
1. Ingle, A. (2020). *Crop Recommendation Dataset*. Kaggle. https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset
2. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
3. Geurts, P., Ernst, D., & Wehenkel, L. (2006). Extremely randomized trees. *Machine Learning*, 63(1), 3–42.
4. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

---

## Top 10 Viva Questions & Answers

**1. How does K-Nearest Neighbors (KNN) work, and why did it score lower than the tree models here?**
KNN is a non-parametric, lazy learner that stores standardized training points and classifies a query sample by taking the majority class among its $k=5$ closest neighbors using Euclidean distance. It scored `0.9795` test (`0.9653` CV) versus `0.9955` (`0.9938` CV) for tree ensembles because KNN treats all 7 features with equal distance weight, whereas tree models isolate the most discriminative features (like `rainfall` and `humidity`) at top splits.

**2. Explain how Random Forest works (bagging, bootstrap sampling, decision trees, and voting).**
Random Forest trains 100 independent decision trees using **Bagging (Bootstrap Aggregating)**. Each tree trains on a bootstrap sample (drawn with replacement from the `1,760` training rows) and evaluates only a random subset of features at each node split to pick the optimal Gini cutoff. Combining predictions across all 100 decorrelated trees drastically reduces the high variance (overfitting) of a single deep tree.

**3. How does Extra Trees differ from Random Forest, and why did Extra Trees win in our evaluation?**
Unlike Random Forest, which searches every possible threshold to find the single best Gini split, **Extra Trees** (Extremely Randomized Trees) chooses candidate split thresholds **randomly** and trains each tree on the full training sample by default (`bootstrap=False`). This extra randomization reduced variance (lowest CV std: `0.0033` vs `0.0061`) and nearly halved training time (`0.36554s` vs `0.65332s`) while matching Random Forest's `0.9938` CV accuracy and `0.9955` test accuracy.

**4. What is Ensemble Learning, and why did we combine KNN, Random Forest, and Extra Trees?**
Ensemble learning combines multiple models to achieve stronger or more reliable generalization than individual learners. Combining a distance-based learner (`KNN`) with two randomized tree ensembles (`Random Forest`, `Extra Trees`) introduces **model diversity**—their errors occur on different borderline samples, allowing consensus averaging.

**5. What is the difference between Soft Voting and Hard Voting? Why use Soft Voting for 22 classes?**
**Hard voting** counts only each model's final predicted class label, discarding confidence and easily causing 1–1–1 ties across 22 classes. **Soft voting** averages the full 22-class probability vectors (`predict_proba`) across all base models and picks the highest average probability. It breaks ties smoothly, rewards confident consensus, and directly provides ranked Top-3 crop probabilities.

**6. Why did we use `StandardScaler` for KNN, and why didn't Random Forest or Extra Trees need it?**
KNN relies on Euclidean distance; without scaling, `rainfall` (`20–299 mm`) would completely drown out `ph` (`3.5–9.9`). `StandardScaler` standardizes every feature to mean `0` and standard deviation `1`. Tree models split one feature at a time using threshold inequalities (`x <= t`), which are invariant to monotonic rescaling—so raw units work identically and remain directly interpretable.

**7. What is data leakage, and how did your `Pipeline` prevent it?**
Data leakage occurs when information from validation or test data influences training or preprocessing—for example, fitting `StandardScaler` on the full dataset before splitting or before cross-validation. Wrapping `StandardScaler` inside `Pipeline([('scaler', StandardScaler()), ('knn', KNeighborsClassifier())])` guarantees that scaling parameters ($\mu, \sigma$) are fit strictly on the `1,760` training rows (verified via `n_samples_seen_ = 1760`) and strictly on each 4/5 training fold during CV.

**8. Why did we use 5-Fold Stratified Cross-Validation instead of relying only on the 80:20 test split?**
A single 440-sample split can swing by 1–2 samples due to luck—for instance, Soft Voting scored `439/440` (`0.9977`) on the test split, yet scored `0.9869` across 5-Fold Stratified CV on `X_train`. Stratified CV preserves exact class proportions in every fold and measures both mean generalization and fold-to-fold stability (standard deviation), preventing us from picking a model based on a single-split fluke.

**9. What did the 22 × 22 Confusion Matrix reveal about your best model?**
For Extra Trees, `438/440` samples lay on the main diagonal (`20/20` perfect accuracy on 20 of 22 crops). Only two off-diagonal entries were non-zero: `rice -> jute` (1 sample) and `lentil -> mothbeans` (1 sample)—both corresponding to real agronomic overlaps in rainfall and nutrient requirements.

**10. What does Feature Importance measure, and does it prove causation?**
Tree feature importance (Mean Decrease in Impurity) measures how much each feature reduces Gini impurity across all splits in the forest. It does **not** prove biological causation—it only reflects predictive usefulness within this dataset, and correlated features (like `P` and `K`, `r = +0.736`) can split importance credit between each other.
