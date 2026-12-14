# Cognifyz Restaurant Intelligence – Machine Learning & Geospatial Analysis

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.6-F7931E?logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.3-150458?logo=pandas&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An end-to-end machine learning and spatial analytics suite built on a `9,551`-record global restaurant dataset (`Dataset.csv`). Completed for the Cognifyz Machine Learning Internship, this repository implements four standalone, reproducible Python pipelines covering **rating prediction**, **content-based restaurant recommendation**, **multi-class cuisine classification**, and **location-based market analysis**.

---

## Project Overview

This repository organizes four independent data science tasks into clean, modular scripts under `src/`:

1. **Task 1 (`src/task1_rating_prediction.py`):** Predicts restaurant `Aggregate rating` without target leakage using a Random Forest Regressor pipeline.
2. **Task 2 (`src/task2_restaurant_recommendation.py`):** Recommends restaurants matching user cuisine, location, and price-range preferences via TF-IDF and cosine similarity.
3. **Task 3 (`src/task3_cuisine_classification.py`):** Classifies primary restaurant cuisines across 14 categories using a stratified Random Forest Classifier.
4. **Task 4 (`src/task4_location_analysis.py`):** Analyzes geographical concentration, rating distributions, and cost variations across 141 cities and 1,208 localities.

---

## Project Structure

```text
cognifyz_technologies-ml_projects/
├── README.md
├── TECHNICAL_DOCUMENTATION.md
├── CV_PROJECT_DESCRIPTIONS.md
├── CONTRIBUTING.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/                          # Curated visualization gallery for README
│   ├── task1_actual_vs_predicted.png
│   ├── task1_feature_importance.png
│   ├── task2_sample_recommendations.png
│   ├── task3_confusion_matrix.png
│   ├── task4_geo_map.png
│   ├── task4_top_locations.png
│   └── task4_city_ratings_and_costs.png
├── data/
│   └── README.md                    # Instructions for placing Dataset.csv locally
├── models/
│   └── README.md                    # Local .joblib model output documentation
├── outputs/
│   └── README.md                    # Local metrics, reports, CSVs, and charts
├── src/
│   ├── __init__.py
│   ├── task1_rating_prediction.py
│   ├── task2_restaurant_recommendation.py
│   ├── task3_cuisine_classification.py
│   └── task4_location_analysis.py
└── tests/
    └── test_project.py              # Unit tests for preprocessing and core logic
```

---

## Project Tasks

### Task 1: Restaurant Rating Prediction
- **Problem Type:** Supervised Regression (`Aggregate rating`).
- **Model & Pipeline:** `RandomForestRegressor` (`n_estimators=150`, `random_state=42`) paired with a `ColumnTransformer` (`SimpleImputer` + `OneHotEncoder(handle_unknown="ignore", min_frequency=10)`).
- **Preprocessing & Leakage Prevention:** Excludes `Rating color` and `Rating text` (direct proxies of the target rating), along with identifiers (`Restaurant ID`, `Restaurant Name`, `Address`, `Locality Verbose`) and the constant `Switch to order menu` column. Extracts `Primary Cuisine` and `Cuisine Count` from `Cuisines`.
- **Evaluation:** Evaluated on an 80:20 split (`7,640` train / `1,911` test) using MAE, MSE, RMSE, and R², plus Gini feature importance ranking (`Votes` accounts for `94.54%` of importance).

### Task 2: Restaurant Recommendation System
- **Problem Type:** Content-Based Information Retrieval (no user-item interaction history in `Dataset.csv`).
- **Approach:** Combines `Cuisines`, `City`, `Locality`, and `price_<Price range>` into a content profile vectorized via `TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`, then ranks restaurants using `cosine_similarity` with `Aggregate rating` and `Votes` as tie-breakers.
- **Example Query Output** (`North Indian, Mughlai` | `New Delhi` | `Price Range 3`):
  - Returns **Veda** (`3.9`), **Zaffran** (`3.9`), **Desi Vibes** (`3.9`), **Punjabi By Nature** (`3.7`), and **Pind Balluchi** (`3.6`), all located in `Connaught Place, New Delhi` (Price Range `3`, Cosine Similarity `0.5776`).

### Task 3: Cuisine Classification
- **Problem Type:** Multi-Class Supervised Classification (`14` classes).
- **Model & Preprocessing:** Drops the `9` rows missing `Cuisines` (`9,542` usable records), extracts the primary (first listed) cuisine, and groups rare categories (`< 200` occurrences) into `Other`. Trains a `RandomForestClassifier` (`n_estimators=150`, `random_state=42`) on a stratified 80:20 split (`7,633` train / `1,909` test) without any cuisine input features.
- **Evaluation:** Produces weighted precision, weighted recall, weighted F1-score, macro F1-score, full per-class classification report, and a 14×14 confusion matrix heatmap.

### Task 4: Location-Based Restaurant Analysis
- **Problem Type:** Exploratory Geospatial & Descriptive Analytics.
- **Approach:** Filters out `499` placeholder `(0, 0)` coordinate rows to map `9,052` valid geo-located venues globally and across a zoomed Delhi NCR cluster, and aggregates city- and locality-level counts, average ratings, average costs, and price ranges.
- **Key Insights:** `83.21%` of all dataset records (`7,947` restaurants) are located in Delhi NCR (`New Delhi`, `Gurgaon`, `Noida`, `Faridabad`, `Ghaziabad`). `Connaught Place, New Delhi` is the densest locality (`122` venues, `3.69` average rating, `Rs. 1,175.00` average cost for two).

---

## Results and Performance

### Task 1 – Rating Prediction (`1,911` Test Samples)

| Metric | Value |
| :--- | :---: |
| **MAE** | `0.1909` |
| **MSE** | `0.0854` |
| **RMSE** | `0.2922` |
| **R² Score** | `0.9625` |

### Task 3 – Cuisine Classification (`1,909` Test Samples, `14` Classes)

| Metric | Value |
| :--- | :---: |
| **Accuracy** | `0.3546` |
| **Weighted Precision** | `0.2957` |
| **Weighted Recall** | `0.3546` |
| **Weighted F1-Score** | `0.3086` |
| **Macro F1-Score** | `0.1703` |

> **Performance Caveat (Task 3):** Predicting a restaurant's primary cuisine purely from location, pricing, ratings, and delivery flags is inherently noisy because diverse cuisines share identical neighborhoods and price tiers. Furthermore, `North Indian` (`31.4%`) and `Other` (`19.4%`) dominate class frequency, skewing predictions away from overlapping minority classes such as `South Indian` (`0.00` F1) and `Mughlai` (`0.03` F1).

*(Note: Task 2 is an unsupervised TF-IDF cosine-similarity retriever and Task 4 is descriptive spatial analysis, so predictive accuracy metrics are not applicable to those two tasks.)*

---

## Visual Demonstrations

### Task 1: Rating Prediction & Feature Importance
| Actual vs. Predicted Ratings | Top 12 Influential Features |
| :---: | :---: |
| ![Actual vs Predicted Ratings](assets/task1_actual_vs_predicted.png) | ![Top Feature Importances](assets/task1_feature_importance.png) |

### Task 2 & Task 3: Recommendations & Cuisine Confusion Matrix
| Sample Recommendations (Query 1) | 14-Class Cuisine Confusion Matrix |
| :---: | :---: |
| ![Sample Restaurant Recommendations](assets/task2_sample_recommendations.png) | ![Cuisine Classification Confusion Matrix](assets/task3_confusion_matrix.png) |

### Task 4: Geographical Distribution, Density & City Comparisons
| Global & Delhi NCR Spatial Distribution | Top Cities & Localities by Count |
| :---: | :---: |
| ![Global and Delhi NCR Map](assets/task4_geo_map.png) | ![Top Cities and Localities](assets/task4_top_locations.png) |

![Average Rating and Cost in Top 10 Indian Cities](assets/task4_city_ratings_and_costs.png)

---

## Installation Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/sattwik-18/cognifyz_technologies-ml_projects.git
cd cognifyz_technologies-ml_projects
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the Dataset Locally

Because `Dataset.csv` is excluded from Git tracking (see [data/README.md](data/README.md)), place your local copy of `Dataset.csv` inside the `data/` directory:

```text
data/Dataset.csv
```

---

## Usage Instructions

Run any of the four standalone tasks from the repository root:

```bash
python src/task1_rating_prediction.py
python src/task2_restaurant_recommendation.py
python src/task3_cuisine_classification.py
python src/task4_location_analysis.py
```

Trained models (`.joblib`) are saved locally to `models/`, and evaluation reports, CSV summaries, and PNG charts are written to `outputs/`.

### Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Technologies Used

- **Language:** Python 3.12
- **Data Manipulation:** Pandas, NumPy
- **Machine Learning & NLP:** Scikit-learn (`RandomForestRegressor`, `RandomForestClassifier`, `TfidfVectorizer`, `cosine_similarity`, `ColumnTransformer`, `OneHotEncoder`, `SimpleImputer`)
- **Visualization:** Matplotlib, Seaborn
- **Model Serialization:** Joblib

---

## Limitations and Future Improvements

- **Rating Prediction (Task 1):** `Votes` drives `94.54%` of feature importance largely by separating unrated (`0.0`) venues from rated venues; predicting fine-grained differences among rated restaurants without review text remains noisy.
- **Recommendation System (Task 2):** Soft TF-IDF matching can return cross-city fallback matches when a requested city has sparse dataset coverage (e.g., Bangalore has 20 listings vs. 5,473 in New Delhi). Adding optional hard city/price pre-filters and incorporating `Restaurant Name` or review embeddings would improve precision.
- **Cuisine Classification (Task 3):** Non-text tabular metadata lacks menu/dish signals needed to separate co-located cuisines cleanly. Multi-label classification or text features from restaurant names/menus would meaningfully improve macro F1.
- **Location Analysis (Task 4):** `83.21%` geographic concentration in Delhi NCR creates regional skew, `499` rows have `(0, 0)` coordinates, and `Average Cost for two` spans 12 currencies requiring single-currency comparisons. Interactive web maps (e.g., Folium) and geocoding of `(0, 0)` rows are natural next steps.

---

## Author and Acknowledgements

- **Author:** [sattwik-18](https://github.com/sattwik-18) *(replace or extend with full name/links as preferred)*
- **Acknowledgements:** Tasks and problem statements are based on the Cognifyz Technologies Machine Learning Internship program. This repository is an independent personal implementation and is not officially endorsed by or affiliated with Cognifyz Technologies.

---

## Documentation & License

- Detailed technical architecture and metrics: [TECHNICAL_DOCUMENTATION.md](TECHNICAL_DOCUMENTATION.md)
- Resume-ready summaries and bullet points: [CV_PROJECT_DESCRIPTIONS.md](CV_PROJECT_DESCRIPTIONS.md)
- Code license: [MIT License](LICENSE) (applies to original code and documentation only; third-party datasets are excluded)
