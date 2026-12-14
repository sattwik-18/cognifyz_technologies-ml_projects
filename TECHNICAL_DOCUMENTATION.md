# Technical Documentation – Cognifyz Machine Learning Internship Project

This document provides the exact technical specification, preprocessing pipeline, modeling configuration, evaluation results, and observed limitations for all four tasks implemented on `Dataset.csv` (`9,551` records, `21` columns).

---

## Dataset Overview

- **Source File:** `data/Dataset.csv` (read with `encoding="utf-8-sig"`)
- **Shape:** `9,551` rows × `21` columns
- **Missing Values:** Only `Cuisines` has missing values (`9` rows); all other 20 columns are non-null.
- **Data Quality Notes:**
  - `Switch to order menu` is constant (`"No"` for all `9,551` rows).
  - `2,148` restaurants have `Aggregate rating == 0.0` (`Rating text == "Not rated"`).
  - `499` restaurants contain placeholder `(0, 0)` values in `Latitude` / `Longitude`.
  - `141` unique cities, `1,208` unique localities, `15` country codes, and `12` local currencies.

---

## Task 1: Restaurant Rating Prediction (`src/task1_rating_prediction.py`)

### 1. Objective & Problem Type
- **Objective:** Predict a restaurant's numerical `Aggregate rating` (`0.0` to `4.9`) from non-leaking restaurant attributes.
- **Problem Type:** Supervised Regression.

### 2. Exact Model / Algorithm Used
- **Estimator:** `sklearn.ensemble.RandomForestRegressor`
- **Hyperparameters:** `n_estimators=150`, `random_state=42`, `n_jobs=-1` (all other parameters default).
- **Pipeline Wrapper:** `sklearn.pipeline.Pipeline` combining a `ColumnTransformer` preprocessor and the regressor.

### 3. Libraries & Technologies
- `pandas` (data loading, feature preparation)
- `numpy` (numerical operations, RMSE calculation)
- `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `train_test_split`, `RandomForestRegressor`, regression metrics)
- `matplotlib` (`Agg` backend) & `seaborn` (actual-vs-predicted scatter plot and feature importance bar chart)
- `joblib` (model persistence)
- `json` & `pathlib` (metrics serialization and file paths)

### 4. Input Features & Target Variable
- **Target Variable (`y`):** `Aggregate rating` (`float64`).
- **Engineered Input Features:**
  - `Primary Cuisine`: First comma-separated cuisine from `Cuisines` (missing values filled with `"Unknown"`).
  - `Cuisine Count`: Number of listed cuisines (`0` when `Cuisines` is missing).
- **Numeric Input Features (7):** `Country Code`, `Longitude`, `Latitude`, `Average Cost for two`, `Price range`, `Votes`, `Cuisine Count`.
- **Categorical Input Features (7):** `City`, `Locality`, `Currency`, `Has Table booking`, `Has Online delivery`, `Is delivering now`, `Primary Cuisine`.
- **Excluded Columns (Leakage / Identifiers / Constant):** `Rating color`, `Rating text` (direct encodings of the target rating), `Restaurant ID`, `Restaurant Name`, `Address`, `Locality Verbose`, `Switch to order menu`, and raw `Cuisines`.

### 5. Preprocessing & Encoding Techniques
- **Missing Value Handling:**
  - `Cuisines` missing entries (`9` rows) filled with `"Unknown"` (`Cuisine Count = 0`).
  - Numeric pipeline: `SimpleImputer(strategy="median")`.
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")`.
- **Categorical Encoding:** `OneHotEncoder(handle_unknown="ignore", min_frequency=10)` so infrequent categories (`< 10` training occurrences) collapse into `infrequent_sklearn` rather than creating sparse high-cardinality columns.

### 6. Training Methodology
- **Train-Test Split:** `80:20` via `train_test_split(X, y, test_size=0.2, random_state=42)` → `7,640` training samples, `1,911` test samples.
- **Reproducibility:** Fixed `RANDOM_STATE = 42` for both splitting and Random Forest bootstrapping/feature subsampling.
- **Artifact Saved:** `models/task1_rating_model.joblib`.

### 7. Actual Evaluation Metrics & Results
From `outputs/task1_metrics.json` and `outputs/task1_feature_importance.csv`:
- **MAE:** `0.1909`
- **MSE:** `0.0854`
- **RMSE:** `0.2922`
- **R² Score:** `0.9625`
- **Top 10 Most Influential Features (Gini Importance):**
  1. `Votes`: `0.9454`
  2. `Longitude`: `0.0125`
  3. `Latitude`: `0.0095`
  4. `Average Cost for two`: `0.0050`
  5. `Country Code`: `0.0030`
  6. `Cuisine Count`: `0.0019`
  7. `Primary Cuisine_North Indian`: `0.0013`
  8. `Primary Cuisine_Chinese`: `0.0008`
  9. `Locality_infrequent_sklearn`: `0.0008`
  10. `Price range`: `0.0007`

### 8. How the Implementation Works
1. `prepare_features(df)` computes `Primary Cuisine` and `Cuisine Count` statelessly and drops `Aggregate rating`, leakage columns, identifiers, and constant columns.
2. Data is split 80:20 before fitting any imputer or encoder to prevent data leakage.
3. `ColumnTransformer` preprocesses numeric and categorical features inside the `Pipeline`, and `RandomForestRegressor` trains on the transformed training matrix.
4. Predictions on `X_test` are evaluated with MAE, MSE, RMSE, and R²; feature importances are extracted from `regressor.feature_importances_` mapped to `OneHotEncoder.get_feature_names_out()`.
5. Saves `outputs/task1_metrics.json`, `outputs/task1_feature_importance.csv`, `outputs/task1_actual_vs_predicted.png`, `outputs/task1_feature_importance.png`, and `models/task1_rating_model.joblib`.

### 9. Limitations & Key Findings
- `Votes` accounts for `94.54%` of total feature importance. A major driver is the structural split in the dataset: `2,148` unrated restaurants (`Aggregate rating = 0.0`) have zero or near-zero votes, making `Votes` an immediate separator between `0.0` and rated restaurants (`1.8–4.9`).
- Among rated restaurants with moderate vote counts, predictions are noticeably noisier (for instance, sample test ratings of `2.1` and `4.1` were predicted as `3.32` and `3.35`), because user sentiment, food quality, and service cannot be observed from static metadata alone.

---

## Task 2: Restaurant Recommendation System (`src/task2_restaurant_recommendation.py`)

### 1. Objective & Problem Type
- **Objective:** Recommend top-N restaurants matching a user's preferred cuisine, location, and price range.
- **Problem Type:** Content-Based Information Retrieval / Recommendation System (unsupervised similarity matching; no user-item interaction history exists in `Dataset.csv`).

### 2. Exact Model / Algorithm Used
- **Text Vectorization:** `sklearn.feature_extraction.text.TfidfVectorizer(stop_words="english", ngram_range=(1, 2))`
- **Similarity Metric:** `sklearn.metrics.pairwise.cosine_similarity`

### 3. Libraries & Technologies
- `pandas` (data cleaning, profile construction, ranking/formatting)
- `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`)
- `matplotlib` (`Agg` backend) (visualization of sample query recommendations)
- `joblib` (saving vectorizer, TF-IDF sparse matrix, and restaurant metadata)
- `pathlib`

### 4. Input Features & Matching Criteria
- **Profile Attributes Used:** `Cuisines`, `City`, `Locality`, `Price range` (encoded as token `price_<Price range>`).
- **Display / Tie-Breaking Fields:** `Restaurant Name`, `Cuisines`, `City`, `Locality`, `Price range`, `Aggregate rating`, `Votes`.
- **User Query Inputs:** `cuisine` (string), `location` (string), `price_range` (integer `1–4` or `None`), `top_n` (default `5`).

### 5. Preprocessing & Encoding Techniques
- Missing values in `Cuisines`, `City`, and `Locality` are filled with `"Unknown"` and stripped of surrounding whitespace; missing `Price range` defaults to `1` and is cast to `int`.
- Attributes are concatenated into `content_profile`: `"{Cuisines} {City} {Locality} price_{Price range}"`.
- `TfidfVectorizer` converts all `9,551` content profiles into a sparse TF-IDF matrix using unigrams and bigrams (`ngram_range=(1, 2)`) with English stop words removed.

### 6. System Construction Methodology
- Because this is content-based retrieval rather than supervised learning, the vectorizer is fitted across all `9,551` restaurant profiles (`build_recommender`), and the resulting artifacts (`vectorizer`, `tfidf_matrix`, and restaurant metadata DataFrame) are serialized to `models/task2_recommender.joblib`.
- At query time, `recommend_restaurants(...)` builds a query string from the user's non-empty preferences, transforms it with `vectorizer.transform([query_text])`, computes cosine similarity against `tfidf_matrix`, and sorts results by:
  1. `Similarity Score` (descending, rounded to 4 decimals)
  2. `Aggregate rating` (descending)
  3. `Votes` (descending)

### 7. Actual Evaluation / Demonstration Results
From `outputs/task2_recommendations_report.txt` and `outputs/task2_sample_recommendations.csv` (top 5 per query):
- **Query 1 (`North Indian, Mughlai` | `New Delhi` | `Price Range 3`):**
  - Top 5: `Veda` (`3.9`), `Zaffran` (`3.9`), `Desi Vibes` (`3.9`), `Punjabi By Nature` (`3.7`), `Pind Balluchi` (`3.6`) — all in `Connaught Place, New Delhi`, Price `3`, Similarity `0.5776`.
- **Query 2 (`Cafe, Desserts` | `Gurgaon` | `Price Range 2`):**
  - #1: `Red Mango` (`Cafe, Desserts`, `Cyber Hub, DLF Cyber City, Gurgaon`, Price `2`, Rating `3.6`, Similarity `0.4057`), followed by `Stop My Starvation` (`New Delhi`, `0.3884`), `Dove And Mouse` (`Noida`, `0.3771`), and two `Cake Point` branches (`Gurgaon`, `0.3562`).
- **Query 3 (`Italian, Pizza` | `Bangalore` | `Price Range 3`):**
  - #1: `Toit` (`Italian, American, Pizza`, `Indiranagar, Bangalore`, Price `4`, Rating `4.8`, Similarity `0.5007`), followed by `Pizza Hut` (`New Delhi`) and `Baking Bad` (`Gurgaon`) at similarities `0.2954–0.2997`.
- **Query 4 (`Japanese, Sushi` | `Makati City` | `Price Range 3`):**
  - #1: `Izakaya Kikufuji` (`Japanese`, `Makati City`, Rating `4.5`, Similarity `0.5953`), #2: `Le Petit Souffle` (`French, Japanese, Desserts`, `Makati City`, Rating `4.8`, Similarity `0.5885`), followed by matches in `Sioux City` and `Gurgaon`.

### 8. How the Implementation Works
1. `prepare_data()` cleans text columns and creates `content_profile`.
2. `build_recommender()` fits the `TfidfVectorizer` and generates `tfidf_matrix`.
3. `recommend_restaurants()` projects user criteria into TF-IDF space, computes cosine similarity against all 9,551 restaurants, ranks candidates by similarity with rating/vote tie-breaking, and returns the top-N table.
4. Outputs saved: `models/task2_recommender.joblib`, `outputs/task2_sample_recommendations.csv`, `outputs/task2_recommendations_report.txt`, and `outputs/task2_sample_recommendations.png`.

### 9. Limitations & Key Findings
- **Soft vs. Hard Filtering:** Pure TF-IDF cosine similarity treats location and price range as soft weighted tokens rather than strict filters. When a requested city has few entries in the dataset (e.g., `Bangalore` has `20` restaurants vs. `5,473` in `New Delhi`), exact cuisine matches in other cities appear below the top local hit(s).
- **Exact Duplicate Chain Profiles:** Multiple branches of a chain in the same locality (e.g., `Cake Point` in `DLF Phase 3`) or distinct restaurants sharing identical cuisines, locality, and price range receive identical similarity scores, making secondary sorting by `Aggregate rating` and `Votes` essential.

---

## Task 3: Cuisine Classification (`src/task3_cuisine_classification.py`)

### 1. Objective & Problem Type
- **Objective:** Classify a restaurant's primary cuisine category from non-cuisine attributes.
- **Problem Type:** Multi-Class Supervised Classification (`14` classes).

### 2. Exact Model / Algorithm Used
- **Estimator:** `sklearn.ensemble.RandomForestClassifier`
- **Hyperparameters:** `n_estimators=150`, `random_state=42`, `n_jobs=-1` (default `class_weight=None`).
- **Pipeline Wrapper:** `sklearn.pipeline.Pipeline` with `ColumnTransformer`.

### 3. Libraries & Technologies
- `pandas` (data loading, primary cuisine extraction, rare-class grouping)
- `scikit-learn` (`Pipeline`, `ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`, `train_test_split`, `RandomForestClassifier`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`)
- `matplotlib` (`Agg` backend) & `seaborn` (confusion matrix heatmap)
- `joblib`, `json`, `pathlib`

### 4. Input Features & Target Variable
- **Target Variable (`y`):** Primary cuisine (first listed item in `Cuisines`), with classes having `< 200` instances (`MIN_CUISINE_COUNT = 200`) grouped into `"Other"`.
  - **14 Final Classes (out of `9,542` usable rows):** `North Indian` (`2,992`), `Other` (`1,847`), `Chinese` (`855`), `Fast Food` (`672`), `Bakery` (`621`), `Cafe` (`617`), `American` (`278`), `South Indian` (`262`), `Mithai` (`246`), `Street Food` (`236`), `Continental` (`235`), `Italian` (`234`), `Pizza` (`232`), `Mughlai` (`215`).
- **Numeric Input Features (7):** `Country Code`, `Longitude`, `Latitude`, `Average Cost for two`, `Price range`, `Aggregate rating`, `Votes`.
- **Categorical Input Features (8):** `City`, `Locality`, `Currency`, `Has Table booking`, `Has Online delivery`, `Is delivering now`, `Rating color`, `Rating text`.
- **Excluded Columns:** `Cuisines` (target source), `Restaurant ID`, `Restaurant Name`, `Address`, `Locality Verbose`, `Switch to order menu`.

### 5. Preprocessing & Encoding Techniques
- **Missing Value Handling:** Dropped the `9` rows where `Cuisines` is null (`9,551 → 9,542` rows) because supervised ground truth is absent.
- **Feature Preprocessing:**
  - Numeric pipeline: `SimpleImputer(strategy="median")`.
  - Categorical pipeline: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore", min_frequency=10)`.

### 6. Training Methodology
- **Train-Test Split:** `80:20` stratified split via `train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` → `7,633` training samples, `1,909` test samples.
- **Artifact Saved:** `models/task3_cuisine_model.joblib`.

### 7. Actual Evaluation Metrics & Results
From `outputs/task3_metrics.json` and `outputs/task3_classification_report.txt` (`1,909` test samples):
- **Accuracy:** `0.3546` (`35.46%`)
- **Weighted Precision:** `0.2957`
- **Weighted Recall:** `0.3546`
- **Weighted F1-Score:** `0.3086`
- **Macro F1-Score:** `0.1703`
- **Per-Class Test Performance Highlights:**
  - Highest F1: `North Indian` (Precision `0.42`, Recall `0.70`, F1 `0.53`, support `599`), `Other` (Precision `0.40`, Recall `0.44`, F1 `0.42`, support `370`), `Mithai` (F1 `0.24`), `Cafe` (F1 `0.21`), `American` (F1 `0.17`), `Fast Food` (F1 `0.17`).
  - Lowest F1: `South Indian` (Precision `0.00`, Recall `0.00`, F1 `0.00`, support `52`), `Mughlai` (F1 `0.03`, support `43`), `Italian` (F1 `0.07`, support `47`), `Chinese` (F1 `0.08`, support `171`).

### 8. How the Implementation Works
1. `prepare_data()` drops rows missing `Cuisines`, extracts the primary cuisine, collapses cuisines with fewer than `200` occurrences into `"Other"`, and removes `Cuisines` and identifier columns from `X`.
2. Stratified 80:20 split preserves exact class proportions across train and test sets.
3. `Pipeline` fits imputers, `OneHotEncoder`, and `RandomForestClassifier` on training data.
4. Evaluates test predictions using accuracy, weighted precision/recall/F1, macro F1, classification report, and a 14×14 confusion matrix.
5. Saves `models/task3_cuisine_model.joblib`, `outputs/task3_metrics.json`, `outputs/task3_classification_report.txt`, and `outputs/task3_confusion_matrix.png`.

### 9. Limitations & Key Findings
- **Weak Signal in Non-Text Metadata:** Location, price range, delivery flags, and ratings do not uniquely identify a restaurant's cuisine—for example, `North Indian`, `Chinese`, `Mughlai`, and `South Indian` restaurants frequently operate in the exact same localities at identical price ranges.
- **Class Imbalance Bias:** `North Indian` (`31.4%` of usable data) and `Other` (`19.4%`) account for half of all rows, causing the classifier to over-predict those classes (`70%` recall on `North Indian`) and miss minority classes such as `South Indian` (`0%` recall).
- **Single-Label Simplification:** Using only the first listed cuisine discards multi-cuisine labels (e.g., `"North Indian, Chinese"` is labeled solely as `North Indian`), creating label noise against `"Chinese, North Indian"`.

---

## Task 4: Location-Based Analysis (`src/task4_location_analysis.py`)

### 1. Objective & Problem Type
- **Objective:** Perform exploratory geographical and statistical analysis of restaurant distribution, density, ratings, and average costs across cities and localities.
- **Problem Type:** Exploratory Spatial & Descriptive Data Analysis (no predictive ML model).

### 2. Methodology & Aggregation Approach
- Coordinate validation separating placeholder `(0, 0)` coordinates from valid latitude/longitude records.
- Grouped aggregations using `pandas.DataFrame.groupby` by `City` and `(City, Locality)` computing counts, means, and modal currencies.
- Visual spatial mapping (`Longitude` vs `Latitude`) and comparative bar charts.

### 3. Libraries & Technologies
- `pandas` (filtering, `groupby` aggregations, CSV export)
- `matplotlib` (`Agg` backend) & `seaborn` (global & Delhi NCR scatter maps, concentration bar charts, city rating/cost comparisons)
- `pathlib`

### 4. Analyzed Columns & Computed Metrics
- **Spatial Coordinates:** `Latitude`, `Longitude`
- **Grouping Dimensions:** `City` (`141` unique), `Locality` (`1,208` unique; `1,265` unique `(City, Locality)` pairs)
- **Aggregated Statistics:**
  - `Restaurant_Count` (count of `Restaurant ID`)
  - `Avg_Rating` (mean of `Aggregate rating`)
  - `Avg_Cost_For_Two` (mean of `Average Cost for two`)
  - `Avg_Price_Range` (mean of `Price range`)
  - `Avg_Votes` (mean of `Votes`, city summary)
  - `Primary_Currency` (mode of `Currency`, city summary)

### 5. Data Cleaning & Filtering Techniques
- Identified `499` records with `Latitude == 0` or `Longitude == 0` and excluded them from coordinate scatter maps, leaving `9,052` valid geo-located restaurants.
- Retained all `9,551` records for city and locality concentration, rating, and cost statistics.
- Filtered city cost comparison chart to `Primary_Currency == "Indian Rupees(Rs.)"` so cost comparisons are denominated in a single currency (`INR`).

### 6. Actual Analytical Outputs & Key Statistics
From `outputs/task4_analysis_summary.txt`, `outputs/task4_city_summary.csv`, and `outputs/task4_locality_summary.csv`:
- **Valid Geo-Located Restaurants:** `9,052` of `9,551` (`499` zero-coordinate rows excluded from maps).
- **Delhi NCR Concentration:** `83.21%` of the entire dataset (`7,947` restaurants) is in five Delhi NCR cities:
  1. `New Delhi`: `5,473` restaurants | Avg Rating `2.44` | Avg Cost for Two `Rs. 596.09` | Avg Votes `114.8`
  2. `Gurgaon`: `1,118` restaurants | Avg Rating `2.65` | Avg Cost for Two `Rs. 714.02` | Avg Votes `118.2`
  3. `Noida`: `1,080` restaurants | Avg Rating `2.04` | Avg Cost for Two `Rs. 539.49` | Avg Votes `68.0`
  4. `Faridabad`: `251` restaurants | Avg Rating `1.87` | Avg Cost for Two `Rs. 447.61` | Avg Votes `25.8`
  5. `Ghaziabad`: `25` restaurants | Avg Rating `2.85` | Avg Cost for Two `Rs. 602.00` | Avg Votes `94.6`
- **Top 5 Most Restaurant-Dense Localities (all in `New Delhi`):**
  1. `Connaught Place`: `122` | Avg Rating `3.69` | Avg Cost for Two `Rs. 1,175.00`
  2. `Rajouri Garden`: `99` | Avg Rating `3.59` | Avg Cost for Two `Rs. 855.05`
  3. `Shahdara`: `87` | Avg Rating `1.41` | Avg Cost for Two `Rs. 290.80`
  4. `Defence Colony`: `86` | Avg Rating `3.21` | Avg Cost for Two `Rs. 741.28`
  5. `Pitampura`: `85` | Avg Rating `2.87` | Avg Cost for Two `Rs. 449.41`
- **Top Highest-Rated Cities (among cities with `>= 20` listings):**
  - `London` (`4.54`, `20` restaurants), `Orlando` (`4.47`, `20`), `Tampa Bay` (`4.41`, `20`), `Rest of Hawaii` (`4.41`, `20`), `Bangalore` (`4.38`, `20`, avg cost `Rs. 1,232.50`, avg votes `2,805.8`), `Dubai` (`4.37`, `20`).
- **Top 10 Indian Cities by Count (INR cost comparison):**
  - Beyond Delhi NCR (`New Delhi`, `Gurgaon`, `Noida`, `Faridabad`, `Ghaziabad`), the next five cities each have `21` restaurants (`Bhubaneshwar`, `Lucknow`, `Guwahati`, `Ahmedabad`, `Amritsar`), with `Lucknow` (`4.20` avg rating, `Rs. 859.52` avg cost) and `Ahmedabad` (`4.16` avg rating, `Rs. 857.14` avg cost) leading that group.

### 7. How the Implementation Works
1. Loads `Dataset.csv` and partitions out `(0, 0)` placeholder coordinates for map plotting.
2. Computes `city_summary` and `locality_summary` DataFrames and exports them to CSV.
3. Generates three multi-panel visualizations:
   - `outputs/task4_geo_map.png`: Global restaurant coordinates alongside a zoomed Delhi NCR cluster (`Longitude 76.8–77.6`, `Latitude 28.3–28.9`), colored by `Aggregate rating`.
   - `outputs/task4_top_locations.png`: Top 12 cities and top 12 localities by restaurant count.
   - `outputs/task4_city_ratings_and_costs.png`: Average rating and average cost for two (INR) across the top 10 Indian cities.
4. Writes summary statistics to `outputs/task4_analysis_summary.txt`.

### 8. Limitations & Key Findings
- **Extreme Geographic Skew & Sampling Bias:** `83.21%` of rows come from Delhi NCR, where exhaustive listing of small unrated (`0.0`) eateries lowers average city ratings (`1.87–2.85`). Conversely, non-NCR cities typically contain `20–21` curated, high-engagement restaurants (`4.16–4.54` average rating).
- **Multi-Currency Trap:** Raw `Average Cost for two` values span `12` currencies (`Indian Rupees(Rs.)`, `Dollar($)`, `Emirati Diram(AED)`, `Turkish Lira(TL)`, etc.), so cross-city cost comparisons must be grouped or filtered by currency.
- **Missing Spatial Coordinates:** `499` rows (`5.22%`) have `(0, 0)` coordinates and cannot be mapped without geocoding street addresses.
