# Models Directory

Trained `.joblib` model artifacts are excluded from Git tracking (via `.gitignore`) because Scikit-learn Random Forest binaries exceed typical repository size limits (e.g., `task3_cuisine_model.joblib` is ~203 MB).

Running the task scripts locally regenerates these artifacts automatically inside `models/`:

| Script | Generated Artifact | Description |
| :--- | :--- | :--- |
| `python src/task1_rating_prediction.py` | `models/task1_rating_model.joblib` | Fitted preprocessing + `RandomForestRegressor` pipeline |
| `python src/task2_restaurant_recommendation.py` | `models/task2_recommender.joblib` | Fitted `TfidfVectorizer`, sparse TF-IDF matrix, and restaurant metadata |
| `python src/task3_cuisine_classification.py` | `models/task3_cuisine_model.joblib` | Fitted preprocessing + `RandomForestClassifier` pipeline |

