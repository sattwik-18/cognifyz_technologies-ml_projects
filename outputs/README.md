# Outputs Directory

Generated metrics, CSV summaries, text reports, and local plots are written to `outputs/` when executing the scripts in `src/`. Local run artifacts are excluded from Git via `.gitignore`, while curated presentation charts for the repository README are stored in `assets/`.

## Files Generated Locally

- **Task 1 (`src/task1_rating_prediction.py`):**
  - `task1_metrics.json` — MAE, MSE, RMSE, R², and top 10 feature importances
  - `task1_feature_importance.csv` — Full feature importance ranking
  - `task1_actual_vs_predicted.png` — Scatter plot of actual vs. predicted ratings
  - `task1_feature_importance.png` — Bar chart of top 12 influential features
- **Task 2 (`src/task2_restaurant_recommendation.py`):**
  - `task2_sample_recommendations.csv` — Top 5 results for 4 sample queries
  - `task2_recommendations_report.txt` — Formatted text report of sample queries
  - `task2_sample_recommendations.png` — Bar chart of Query 1 recommendations
- **Task 3 (`src/task3_cuisine_classification.py`):**
  - `task3_metrics.json` — Accuracy, weighted precision/recall/F1, and macro F1
  - `task3_classification_report.txt` — Per-class precision, recall, F1, and support
  - `task3_confusion_matrix.png` — 14×14 confusion matrix heatmap
- **Task 4 (`src/task4_location_analysis.py`):**
  - `task4_city_summary.csv` — Aggregated counts, ratings, costs, and votes per city
  - `task4_locality_summary.csv` — Aggregated counts, ratings, and costs per locality
  - `task4_analysis_summary.txt` — Summary statistics and top-5 tables
  - `task4_geo_map.png` — Global and Delhi NCR coordinate scatter maps
  - `task4_top_locations.png` — Top 12 cities and localities by restaurant count
  - `task4_city_ratings_and_costs.png` — Average rating and cost for two across top 10 Indian cities

