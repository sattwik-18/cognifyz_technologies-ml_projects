"""
Task 2: Restaurant Recommendation System

Content-based restaurant recommendation engine using TF-IDF vectorization
and cosine similarity over cuisines, city, locality, and price range.
"""

from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and build text profiles for content-based filtering."""
    data = df.copy()
    data["Cuisines"] = data["Cuisines"].fillna("Unknown").astype(str).str.strip()
    data["City"] = data["City"].fillna("Unknown").astype(str).str.strip()
    data["Locality"] = data["Locality"].fillna("Unknown").astype(str).str.strip()
    data["Price range"] = data["Price range"].fillna(1).astype(int)

    # Combine key attributes into a single searchable content profile
    data["price_token"] = "price_" + data["Price range"].astype(str)
    data["content_profile"] = (
        data["Cuisines"]
        + " "
        + data["City"]
        + " "
        + data["Locality"]
        + " "
        + data["price_token"]
    )
    return data


def build_recommender(data: pd.DataFrame) -> tuple[TfidfVectorizer, object]:
    """Fit a TF-IDF vectorizer on restaurant content profiles."""
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(data["content_profile"])
    return vectorizer, tfidf_matrix


def recommend_restaurants(
    data: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    tfidf_matrix: object,
    cuisine: str = "",
    location: str = "",
    price_range: int | None = None,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return top-N recommended restaurants matching user preferences."""
    query_parts = []
    if cuisine:
        query_parts.append(cuisine.strip())
    if location:
        query_parts.append(location.strip())
    if price_range is not None:
        query_parts.append(f"price_{int(price_range)}")

    query_text = " ".join(query_parts)
    if not query_text:
        raise ValueError(
            "At least one preference (cuisine, location, or price_range) must be provided."
        )

    query_vec = vectorizer.transform([query_text])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()

    results = data[
        [
            "Restaurant Name",
            "Cuisines",
            "City",
            "Locality",
            "Price range",
            "Aggregate rating",
            "Votes",
        ]
    ].copy()
    results["Similarity Score"] = similarities.round(4)

    # Rank by cosine similarity first, then rating and votes as tie-breakers
    results = results.sort_values(
        by=["Similarity Score", "Aggregate rating", "Votes"],
        ascending=[False, False, False],
    )

    cols = [
        "Restaurant Name",
        "Cuisines",
        "City",
        "Locality",
        "Price range",
        "Aggregate rating",
        "Similarity Score",
    ]
    return results[cols].head(top_n).reset_index(drop=True)


def main() -> None:
    """Build the recommender, evaluate sample preference queries, and save artifacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset()
    data = prepare_data(raw_df)
    vectorizer, tfidf_matrix = build_recommender(data)

    artifacts = {
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "restaurants": data[
            [
                "Restaurant ID",
                "Restaurant Name",
                "Cuisines",
                "City",
                "Locality",
                "Price range",
                "Aggregate rating",
                "Votes",
                "content_profile",
            ]
        ],
    }
    joblib.dump(artifacts, MODEL_DIR / "task2_recommender.joblib")

    sample_queries = [
        {
            "label": "Query 1: North Indian & Mughlai in New Delhi (Price Range 3)",
            "cuisine": "North Indian, Mughlai",
            "location": "New Delhi",
            "price_range": 3,
            "top_n": 5,
        },
        {
            "label": "Query 2: Cafe & Desserts in Gurgaon (Price Range 2)",
            "cuisine": "Cafe, Desserts",
            "location": "Gurgaon",
            "price_range": 2,
            "top_n": 5,
        },
        {
            "label": "Query 3: Italian & Pizza in Bangalore (Price Range 3)",
            "cuisine": "Italian, Pizza",
            "location": "Bangalore",
            "price_range": 3,
            "top_n": 5,
        },
        {
            "label": "Query 4: Japanese Sushi in Makati City (Price Range 3)",
            "cuisine": "Japanese, Sushi",
            "location": "Makati City",
            "price_range": 3,
            "top_n": 5,
        },
    ]

    all_outputs = []
    report_lines = ["Task 2: Content-Based Restaurant Recommendation System Results\n"]

    for query in sample_queries:
        recs = recommend_restaurants(
            data,
            vectorizer,
            tfidf_matrix,
            cuisine=query["cuisine"],
            location=query["location"],
            price_range=query["price_range"],
            top_n=query["top_n"],
        )
        print(f"\n=== {query['label']} ===")
        print(recs.to_string(index=False))

        report_lines.append(f"=== {query['label']} ===")
        report_lines.append(recs.to_string(index=False))
        report_lines.append("")

        recs_copy = recs.copy()
        recs_copy.insert(0, "Query", query["label"])
        all_outputs.append(recs_copy)

    combined = pd.concat(all_outputs, ignore_index=True)
    combined.to_csv(OUTPUT_DIR / "task2_sample_recommendations.csv", index=False)
    (OUTPUT_DIR / "task2_recommendations_report.txt").write_text(
        "\n".join(report_lines), encoding="utf-8"
    )

    # Visualization: Query 1 Top 5 Recommendations
    q1_recs = all_outputs[0].iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(q1_recs["Restaurant Name"], q1_recs["Aggregate rating"], color="#f59e0b")
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("Aggregate Rating")
    ax.set_title("Task 2: Top 5 Recommendations for 'North Indian, Mughlai | New Delhi | Price 3'")
    for bar, sim in zip(bars, q1_recs["Similarity Score"]):
        ax.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"Rating: {bar.get_width():.1f} | Sim: {sim:.3f}",
            va="center",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task2_sample_recommendations.png", dpi=150)
    plt.close(fig)

    print("\nSaved recommender artifacts to models/task2_recommender.joblib")
    print("Saved sample recommendations and chart to outputs/")


if __name__ == "__main__":
    main()

