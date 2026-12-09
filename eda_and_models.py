"""Section 5-8: Seaborn EDA, Logistic Regression, Random Forest, MLP, and Risk Levels."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from data_prep import FEATURE_COLS, RANDOM_STATE


def run_eda(df, output_dir="images"):
    """Section 5: Generate and save 4 exploratory data analysis plots using Seaborn."""
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[FEATURE_COLS + ["landslide"]].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_correlation_heatmap.png"), dpi=150)
    plt.close()

    # 2. 7-day rainfall by landslide vs. no-landslide boxplot
    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="landslide", y="rain_7day", hue="landslide", legend=False, palette="Set2")
    plt.xticks([0, 1], ["No Landslide (0)", "Landslide (1)"])
    plt.title("7-Day Rainfall by Landslide Occurrence")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_rainfall_boxplot.png"), dpi=150)
    plt.close()

    # 3. Class distribution countplot
    plt.figure(figsize=(5, 4))
    sns.countplot(data=df, x="landslide", hue="landslide", legend=False, palette="pastel")
    plt.xticks([0, 1], ["No Landslide (0)", "Landslide (1)"])
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "eda_class_distribution.png"), dpi=150)
    plt.close()

    # 4. Geographic scatter plot of sample locations
    if "latitude" in df.columns and "longitude" in df.columns:
        plt.figure(figsize=(7, 5))
        sns.scatterplot(data=df, x="longitude", y="latitude", hue="landslide", palette={0: "steelblue", 1: "crimson"})
        plt.title("Sample Locations Across Northern Pakistan")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "eda_location_scatter.png"), dpi=150)
        plt.close()

    print(f"[EDA] Saved exploratory plots to '{output_dir}/'.")


def train_and_evaluate_models(df, output_dir="images"):
    """Sections 6-7: Train Logistic Regression, Random Forest, and MLP; compare results."""
    X = df[FEATURE_COLS]
    y = df["landslide"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    # Standardize features for Logistic Regression and MLP
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
        "Random Forest": (RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE), False),
        "MLP (16, 8)": (MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=3000, random_state=RANDOM_STATE), True),
    }

    results = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    for ax, (name, (model, needs_scaling)) in zip(axes, models.items()):
        X_tr = X_train_scaled if needs_scaling else X_train
        X_te = X_test_scaled if needs_scaling else X_test

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        cm = confusion_matrix(y_test, preds)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds, zero_division=0), 4),
            "Recall": round(recall_score(y_test, preds, zero_division=0), 4),
        })

        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, "model_confusion_matrices.png"), dpi=150)

    results_df = pd.DataFrame(results).sort_values(by=["Accuracy", "Recall"], ascending=False).reset_index(drop=True)
    print("\n=== Model Comparison (80/20 Stratified Split) ===")
    print(results_df.to_string(index=False))

    # Plot Accuracy, Precision, and Recall comparison bar chart
    metrics = ["Accuracy", "Precision", "Recall"]
    x = np.arange(len(results_df))
    width = 0.25
    fig_cmp, ax_cmp = plt.subplots(figsize=(8, 4.5))
    for i, metric in enumerate(metrics):
        bars = ax_cmp.bar(x + (i - 1) * width, results_df[metric], width, label=metric)
        ax_cmp.bar_label(bars, fmt="%.2f", padding=2, fontsize=8)
    ax_cmp.set_xticks(x)
    ax_cmp.set_xticklabels(results_df["Model"])
    ax_cmp.set_ylim(0, 1.12)
    ax_cmp.set_ylabel("Score")
    ax_cmp.set_title("Model Performance Comparison (80/20 Split)")
    ax_cmp.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_comparison.png"), dpi=150)

    best_name = results_df.loc[0, "Model"]
    best_model, needs_scaling = models[best_name]
    print(f"\n[Best Model] Selected '{best_name}' for trip risk predictions.")
    return best_name, best_model, scaler if needs_scaling else None


def probability_to_risk(prob):
    """Section 8: Convert predicted landslide probability into Low / Medium / High."""
    if prob < 0.33:
        return "Low"
    if prob <= 0.66:
        return "Medium"
    return "High"
