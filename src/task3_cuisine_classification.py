"""
Task 3: Cuisine Classification

Predicts the primary (first-listed) cuisine category of a restaurant using a
Random Forest Classifier. Infrequent cuisines (<200 samples) are grouped into 'Other'.
"""

from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = PROJECT_ROOT / "models"
MIN_CUISINE_COUNT = 200  # Group rare primary cuisines (<200 samples) into 'Other'


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the restaurant dataset with clear error reporting if missing."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. See data/README.md for setup instructions."
        )
    return pd.read_csv(data_path, encoding="utf-8-sig")


def prepare_data(
    df: pd.DataFrame, min_cuisine_count: int = MIN_CUISINE_COUNT
) -> tuple[pd.DataFrame, pd.Series]:
    """Extract primary cuisine target, group rare classes, and prepare leak-free features."""
    # Drop rows missing Cuisines because supervised ground truth is unavailable
    data = df.dropna(subset=["Cuisines"]).copy()

    primary_cuisine = data["Cuisines"].astype(str).str.split(",").str[0].str.strip()
    counts = primary_cuisine.value_counts()
    common_cuisines = set(counts[counts >= min_cuisine_count].index)
    target = primary_cuisine.where(primary_cuisine.isin(common_cuisines), "Other")

    # Exclude Cuisines (target source), identifiers, constant columns, and free-text address
    drop_cols = [
        "Cuisines",
        "Restaurant ID",
        "Restaurant Name",
        "Address",
        "Locality Verbose",
        "Switch to order menu",
    ]
    features = data.drop(columns=[col for col in drop_cols if col in data.columns])
    return features, target


def build_pipeline() -> Pipeline:
    """Construct the preprocessing and Random Forest Classifier pipeline."""
    numeric_features = [
        "Country Code",
        "Longitude",
        "Latitude",
        "Average Cost for two",
        "Price range",
        "Aggregate rating",
        "Votes",
    ]
    categorical_features = [
        "City",
        "Locality",
        "Currency",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Rating color",
        "Rating text",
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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=150,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> None:
    """Train, evaluate, and save the cuisine classification model and outputs."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset()
    X, y = prepare_data(df)

    print(f"Usable rows after dropping missing Cuisines: {len(X)}")
    print(f"Number of target classes (including 'Other'): {y.nunique()}")
    print("\nClass distribution:")
    print(y.value_counts().to_string())

    # 80:20 stratified train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = build_pipeline()

    print("\nTraining Random Forest Classifier for Task 3...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision_w = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall_w = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print(f"\nAccuracy           : {accuracy:.4f}")
    print(f"Weighted Precision : {precision_w:.4f}")
    print(f"Weighted Recall    : {recall_w:.4f}")
    print(f"Weighted F1-Score  : {f1_w:.4f}")
    print(f"Macro F1-Score     : {f1_macro:.4f}")

    cls_report = classification_report(y_test, y_pred, zero_division=0)
    print("\nClassification Report:")
    print(cls_report)

    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    metrics_payload = {
        "usable_samples": int(len(X)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "num_classes": int(y.nunique()),
        "min_cuisine_count": MIN_CUISINE_COUNT,
        "accuracy": round(float(accuracy), 4),
        "weighted_precision": round(float(precision_w), 4),
        "weighted_recall": round(float(recall_w), 4),
        "weighted_f1": round(float(f1_w), 4),
        "macro_f1": round(float(f1_macro), 4),
    }
    (OUTPUT_DIR / "task3_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "task3_classification_report.txt").write_text(
        cls_report, encoding="utf-8"
    )
    joblib.dump(model, MODEL_DIR / "task3_cuisine_model.joblib")

    # Plot Confusion Matrix Heatmap
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted Cuisine")
    ax.set_ylabel("Actual Cuisine")
    ax.set_title(f"Task 3: Cuisine Classification Confusion Matrix (Accuracy = {accuracy:.2%})")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task3_confusion_matrix.png", dpi=150)
    plt.close(fig)

    print("Saved model to models/task3_cuisine_model.joblib")
    print("Saved classification report and confusion matrix to outputs/")


if __name__ == "__main__":
    main()

