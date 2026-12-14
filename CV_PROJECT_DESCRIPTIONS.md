# CV Project Descriptions – Cognifyz Machine Learning Internship

Concise, technically accurate project summaries and resume-ready bullet points grounded strictly in the implemented scripts and verified outputs.

---

## Overall Project Summary (Optional Header)

**Restaurant Analytics & Machine Learning Suite (Python, Scikit-learn, Pandas, Matplotlib/Seaborn)**
Built an end-to-end suite of four modular machine learning and spatial data analysis pipelines (`src/task1_rating_prediction.py` – `src/task4_location_analysis.py`) on a `9,551`-record global restaurant dataset (`data/Dataset.csv`), covering regression modeling, content-based recommendation, multi-class classification, and geospatial analytics.

---

## Task 1: Restaurant Rating Prediction

**Summary:**
Developed a leak-free supervised regression pipeline using Scikit-learn and Random Forest Regressor to predict restaurant `Aggregate rating` from location, pricing, cuisine, service, and engagement features.

**Resume Bullet Points:**
- Built a leak-free Scikit-learn regression pipeline (`ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `RandomForestRegressor`) on `9,551` restaurant records (80:20 split), excluding target-proxy columns (`Rating color`, `Rating text`) and engineering primary cuisine and cuisine-count features.
- Achieved **R² = `0.9625`**, **MAE = `0.1909`**, and **RMSE = `0.2922`** on the `1,911`-sample holdout test set, persisting the trained pipeline with `joblib`.
- Identified key rating drivers via feature importance analysis (`Votes`: `94.5%` importance, followed by `Longitude`, `Latitude`, and `Average Cost for two`) and visualized actual-vs-predicted performance with Matplotlib and Seaborn.

---

## Task 2: Content-Based Restaurant Recommendation System

**Summary:**
Implemented a content-based restaurant recommendation engine using TF-IDF vectorization and cosine similarity to match user cuisine, location, and price-range preferences across `9,551` venues.

**Resume Bullet Points:**
- Engineered a content-based filtering recommender combining `Cuisines`, `City`, `Locality`, and `Price range` profiles with `TfidfVectorizer` (unigrams/bigrams) and `cosine_similarity` in Scikit-learn.
- Designed a query ranking interface returning top-N restaurants ordered by cosine similarity with `Aggregate rating` and `Votes` tie-breaking, and serialized the vectorizer and TF-IDF matrix via `joblib`.
- Validated system relevance across multi-city test queries (e.g., returning `Connaught Place` North Indian/Mughlai venues at `0.5776` similarity and `Indiranagar, Bangalore` Italian/Pizza venues at `0.5007` similarity).

---

## Task 3: Multi-Class Cuisine Classification

**Summary:**
Created a stratified multi-class classification pipeline using Random Forest Classifier to predict a restaurant's primary cuisine category from non-cuisine metadata while handling missing labels and class imbalance.

**Resume Bullet Points:**
- Preprocessed `9,542` labeled restaurant records by extracting primary cuisines, consolidating rare categories (`< 200` samples) into an `Other` class (`14` total classes), and applying an 80:20 stratified train-test split.
- Trained a `RandomForestClassifier` pipeline with median/mode imputation and frequency-thresholded `OneHotEncoder`, achieving **`35.46%` accuracy** and **`0.3086` weighted F1-score** on `1,909` test records.
- Diagnosed class-imbalance and feature-overlap limitations across `14` cuisine classes using a confusion matrix heatmap and per-class precision/recall/F1 reports.

---

## Task 4: Location-Based Restaurant & Market Analysis

**Summary:**
Conducted exploratory geospatial and statistical analysis across `141` cities and `1,208` localities to uncover geographic concentration, rating patterns, and cost distributions.

**Resume Bullet Points:**
- Cleaned and analyzed `9,551` restaurant records using Pandas, filtering `499` invalid `(0, 0)` coordinates to map `9,052` valid geo-located venues globally and across a zoomed Delhi NCR cluster.
- Aggregated city- and locality-level metrics (`Restaurant_Count`, `Avg_Rating`, `Avg_Cost_For_Two`, `Avg_Price_Range`, `Avg_Votes`), identifying that **`83.21%`** of listings are concentrated in Delhi NCR and `Connaught Place` is the densest locality (`122` venues, `3.69` avg rating).
- Produced currency-normalized city cost and rating visualizations (`INR`) and uncovered dataset sampling biases between densely covered NCR cities (`1.87–2.85` avg rating) and selectively sampled non-NCR cities (`4.16–4.54` avg rating).

