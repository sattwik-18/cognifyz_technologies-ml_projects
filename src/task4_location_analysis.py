"""
Task 4: Location-Based Restaurant Analysis

Performs exploratory geographical analysis of restaurants using coordinates,
city and locality concentrations, average ratings, and average costs.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the restaurant dataset with clear error reporting if missing."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. See data/README.md for setup instructions."
        )
    return pd.read_csv(data_path, encoding="utf-8-sig")


def filter_valid_coordinates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Exclude placeholder (0, 0) coordinates and return valid geo rows and excluded count."""
    invalid_mask = (df["Latitude"] == 0) | (df["Longitude"] == 0)
    return df[~invalid_mask].copy(), int(invalid_mask.sum())


def compute_summaries(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute city-level and locality-level restaurant aggregations."""
    city_summary = (
        df.groupby("City", as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Avg_Rating=("Aggregate rating", "mean"),
            Avg_Cost_For_Two=("Average Cost for two", "mean"),
            Avg_Price_Range=("Price range", "mean"),
            Avg_Votes=("Votes", "mean"),
            Primary_Currency=("Currency", lambda s: s.mode().iloc[0]),
        )
        .sort_values("Restaurant_Count", ascending=False)
        .reset_index(drop=True)
    )
    city_summary["Avg_Rating"] = city_summary["Avg_Rating"].round(2)
    city_summary["Avg_Cost_For_Two"] = city_summary["Avg_Cost_For_Two"].round(2)
    city_summary["Avg_Price_Range"] = city_summary["Avg_Price_Range"].round(2)
    city_summary["Avg_Votes"] = city_summary["Avg_Votes"].round(1)

    locality_summary = (
        df.groupby(["City", "Locality"], as_index=False)
        .agg(
            Restaurant_Count=("Restaurant ID", "count"),
            Avg_Rating=("Aggregate rating", "mean"),
            Avg_Cost_For_Two=("Average Cost for two", "mean"),
            Avg_Price_Range=("Price range", "mean"),
        )
        .sort_values("Restaurant_Count", ascending=False)
        .reset_index(drop=True)
    )
    locality_summary["Avg_Rating"] = locality_summary["Avg_Rating"].round(2)
    locality_summary["Avg_Cost_For_Two"] = locality_summary["Avg_Cost_For_Two"].round(2)
    locality_summary["Avg_Price_Range"] = locality_summary["Avg_Price_Range"].round(2)

    return city_summary, locality_summary


def main() -> None:
    """Run spatial aggregations, generate visualizations, and save summary reports."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    df = load_dataset()
    geo_df, excluded_count = filter_valid_coordinates(df)

    print(f"Total restaurants: {len(df)}")
    print(f"Restaurants with valid coordinates: {len(geo_df)}")
    print(f"Restaurants with missing/zero (0,0) coordinates excluded from maps: {excluded_count}")

    city_summary, locality_summary = compute_summaries(df)
    city_summary.to_csv(OUTPUT_DIR / "task4_city_summary.csv", index=False)
    locality_summary.to_csv(OUTPUT_DIR / "task4_locality_summary.csv", index=False)

    print("\nTop 10 Cities by Restaurant Concentration:")
    print(city_summary.head(10).to_string(index=False))

    print("\nTop 10 Most Restaurant-Dense Localities:")
    print(locality_summary.head(10).to_string(index=False))

    established_cities = city_summary[city_summary["Restaurant_Count"] >= 20].sort_values(
        "Avg_Rating", ascending=False
    )
    print("\nTop 10 Highest-Rated Cities (>= 20 restaurants):")
    print(established_cities.head(10).to_string(index=False))

    # Plot 1: Geographical Distribution (Global + Delhi NCR Zoom)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sc1 = axes[0].scatter(
        geo_df["Longitude"],
        geo_df["Latitude"],
        c=geo_df["Aggregate rating"],
        cmap="viridis",
        alpha=0.55,
        s=14,
    )
    axes[0].set_title("Global Restaurant Locations (Colored by Rating)")
    axes[0].set_xlabel("Longitude")
    axes[0].set_ylabel("Latitude")
    plt.colorbar(sc1, ax=axes[0], label="Aggregate Rating")

    ncr_df = geo_df[
        geo_df["Longitude"].between(76.8, 77.6)
        & geo_df["Latitude"].between(28.3, 28.9)
    ]
    sc2 = axes[1].scatter(
        ncr_df["Longitude"],
        ncr_df["Latitude"],
        c=ncr_df["Aggregate rating"],
        cmap="viridis",
        alpha=0.5,
        s=12,
    )
    axes[1].set_title(f"Delhi NCR Restaurant Cluster (n = {len(ncr_df)})")
    axes[1].set_xlabel("Longitude")
    axes[1].set_ylabel("Latitude")
    plt.colorbar(sc2, ax=axes[1], label="Aggregate Rating")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task4_geo_map.png", dpi=150)
    plt.close(fig)

    # Plot 2: Top 12 Cities and Top 12 Localities by Concentration
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    top_cities = city_summary.head(12).iloc[::-1]
    axes[0].barh(top_cities["City"], top_cities["Restaurant_Count"], color="#3b82f6")
    axes[0].set_title("Top 12 Cities by Restaurant Count")
    axes[0].set_xlabel("Number of Restaurants")

    top_localities = locality_summary.head(12).iloc[::-1]
    loc_labels = top_localities["Locality"] + " (" + top_localities["City"] + ")"
    axes[1].barh(loc_labels, top_localities["Restaurant_Count"], color="#8b5cf6")
    axes[1].set_title("Top 12 Most Restaurant-Dense Localities")
    axes[1].set_xlabel("Number of Restaurants")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task4_top_locations.png", dpi=150)
    plt.close(fig)

    # Plot 3: Average Rating and Average Cost for Two across Top 10 Indian Cities (INR)
    inr_cities = (
        city_summary[city_summary["Primary_Currency"] == "Indian Rupees(Rs.)"]
        .head(10)
        .iloc[::-1]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    axes[0].barh(inr_cities["City"], inr_cities["Avg_Rating"], color="#10b981")
    axes[0].set_xlim(0, 5)
    axes[0].set_title("Average Rating in Top 10 Indian Cities")
    axes[0].set_xlabel("Average Aggregate Rating")

    axes[1].barh(inr_cities["City"], inr_cities["Avg_Cost_For_Two"], color="#f59e0b")
    axes[1].set_title("Average Cost for Two (INR) in Top 10 Indian Cities")
    axes[1].set_xlabel("Average Cost for Two (INR)")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "task4_city_ratings_and_costs.png", dpi=150)
    plt.close(fig)

    ncr_share = (
        df["City"]
        .isin(["New Delhi", "Gurgaon", "Noida", "Faridabad", "Ghaziabad"])
        .mean()
        * 100
    )
    summary_lines = [
        "Task 4: Location-Based Analysis Summary",
        f"Total restaurants: {len(df)}",
        f"Unique cities: {df['City'].nunique()}, Unique localities: {df['Locality'].nunique()}",
        f"Zero/missing (0,0) coordinates excluded from map: {excluded_count}",
        f"Delhi NCR share of dataset (New Delhi, Gurgaon, Noida, Faridabad, Ghaziabad): {ncr_share:.2f}%",
        "",
        "Top 5 Cities:",
        city_summary.head(5).to_string(index=False),
        "",
        "Top 5 Localities:",
        locality_summary.head(5).to_string(index=False),
    ]
    (OUTPUT_DIR / "task4_analysis_summary.txt").write_text(
        "\n".join(summary_lines), encoding="utf-8"
    )

    print(f"\nDelhi NCR share of total restaurants: {ncr_share:.2f}%")
    print("Saved location summaries and charts to outputs/")


if __name__ == "__main__":
    main()

