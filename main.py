"""Main entry point: runs Sections 1-10 end-to-end."""

from datetime import date
import sys

import matplotlib.pyplot as plt

from data_prep import (
    ROUTE_POINTS,
    build_training_dataset,
    clean_and_engineer_features,
    load_nasa_catalog,
)
from eda_and_models import run_eda, train_and_evaluate_models
from trip_advisor import plan_trip


def main():
    print("=== Mountain Road Risk Predictor: Northern Pakistan ===")
    print(f"Loaded {len(ROUTE_POINTS)} route stops: {', '.join(ROUTE_POINTS.keys())}\n")

    # Section 2: Load NASA Global Landslide Catalog
    catalog_df = load_nasa_catalog("data/nasa_landslides.csv")

    # Section 3: Build training dataset (live APIs + CSV/rule fallback)
    raw_df = build_training_dataset(catalog_df, fallback_path="data/fallback_data.csv")

    # Section 4: Clean nulls and engineer 6 features
    clean_df = clean_and_engineer_features(raw_df)

    # Section 5: Exploratory Data Analysis (plots saved in images/)
    run_eda(clean_df, output_dir="images")

    # Sections 6-8: Train Logistic Regression, Random Forest, and MLP; pick best model
    _, best_model, best_scaler = train_and_evaluate_models(clean_df, output_dir="images")

    # Section 9: Run Tour Safety Advisor for the main Northern Pakistan route
    main_route = ["Islamabad", "Abbottabad", "Besham", "Chilas", "Gilgit", "Hunza", "Skardu"]
    plan_trip(main_route, date.today().strftime("%Y-%m-%d"), best_model, scaler=best_scaler, output_dir="images")

    # Section 10: Honest limitations reminder
    print("\n=== Limitations (see README.md for full details) ===")
    print("- Catalog underreporting: only reported landslides appear in NASA GLC.")
    print("- Sampled negatives are unverified non-events, and dataset size is small.")
    print("- Weather forecasts have uncertainty; never substitute for NHA/PDMA advisories.")

    if "--no-show" not in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
