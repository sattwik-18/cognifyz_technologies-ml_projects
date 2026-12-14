"""
Task 1: Restaurant Rating Prediction

Predicts the numerical ``Aggregate rating`` of a restaurant using a
Random Forest Regressor inside a Scikit-learn preprocessing pipeline.
Excludes ``Rating color`` and ``Rating text`` to prevent data leakage.
"""

from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the restaurant dataset with clear error reporting if missing."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. See data/README.md for setup instructions."
        )
    return pd.read_csv(data_path, encoding="utf-8-sig")


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Prepare feature matrix X and target y without data leakage."""
    data = df.copy()

    # Stateless extraction from Cuisines (handles missing values safely)
    cuisines_filled = data["Cuisines"].fillna("Unknown").astype(str)
    data["Primary Cuisine"] = cuisines_filled.str.split(",").str[0].str.strip()
    data["Cuisine Count"] = np.where(
        data["Cuisines"].isna(), 0, cuisines_filled.str.split(",").str.len()
    )

    target = data["Aggregate rating"]

    # Drop target, leakage proxies, constant column, and high-cardinality identifiers
    drop_cols = [
        "Aggregate rating",
        "Rating color",
        "Rating text",
        "Restaurant ID",
        "Restaurant Name",
        "Address",
        "Locality Verbose",
        "Switch to order menu",
        "Cuisines",
    ]
    features = data.drop(columns=[col for col in drop_cols if col in data.columns])
    return features, target


def build_pipeline() -> tuple[Pipeline, list[str], list[str]]:
    """Construct the preprocessing and Random Forest Regressor pipeline."""
    numeric_features = [
        "Country Code",
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Votes",
        "Cuisine Count",
    ]
    categorical_features = [
        "City",
        "Locality",
        "Currency",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Primary Cuisine",
    ]

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=10)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=150, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
        ]
    )
    return model, numeric_features, categorical_features


def main() -> None:
    """Train, evaluate, and save the restaurant rating prediction model and outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = prepare_features(df)

    # 80:20 train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    model, numeric_features, categorical_features = build_pipeline()

    print("Training Random Forest Regressor for Task 1...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_test, y_pred)

    print(f"Dataset shape: {df.shape}")
    print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"MAE : {mae:.4f}")
    print(f"MSE : {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2  : {r2:.4f}")

    comparison = pd.DataFrame(
        {
            "Actual Rating": y_test.values[:10],
            "Predicted Rating": np.round(y_pred[:10], 2),
        }
    )
    print("\nSample Actual vs Predicted Ratings:")
    print(comparison.to_string(index=False))

    # Extract Gini feature importances aligned with transformed feature names
    ohe = model.named_steps["preprocessor"].named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(ohe.get_feature_names_out(categorical_features))
    all_feature_names = numeric_features + cat_names
    importances = model.named_steps["regressor"].feature_importances_

    feat_imp = (
        pd.DataFrame({"Feature": all_feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
    print("\nTop 10 Most Influential Features:")
    print(feat_imp.head(10).to_string(index=False))

    metrics_payload = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "mae": round(float(mae), 4),
        "mse": round(float(mse), 4),
        "rmse": round(rmse, 4),
        "r2": round(float(r2), 4),
        "top_features": feat_imp.head(10).to_dict(orient="records"),
    }
    (OUTPUT_DIR / "task1_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    feat_imp.to_csv(OUTPUT_DIR / "task1_feature_importance.csv", index=False)
    joblib.dump(model, MODEL_DIR / "task1_rating_model.joblib")

    # Visualization 1: Actual vs Predicted Ratings
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(y_test, y_pred, alpha=0.4, s=20, color="#2563eb", edgecolors="none")
    lims = [0, 5]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Actual Aggregate Rating")
    ax.set_ylabel("Predicted Aggregate Rating")
    ax.set_title(f"Task 1: Actual vs Predicted Ratings (R² = {r2:.4f}, RMSE = {rmse:.4f})")
    ax.legend()
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1_actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # Visualization 2: Top 12 Feature Importances
    top_n = feat_imp.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(top_n["Feature"], top_n["Importance"], color="#10b981")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Task 1: Top 12 Most Influential Features for Rating Prediction")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task1_feature_importance.png", dpi=150)
    plt.close(fig)

    print("\nSaved model to models/task1_rating_model.joblib")
    print("Saved plots and metrics to outputs/")


if __name__ == "__main__":
    main()

