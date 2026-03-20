from __future__ import annotations

from pathlib import Path
from typing import Dict

import argparse
import sys

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent

# Avoid shadowing Python's standard-library statistics module when this file
# is executed directly (python src/statistics.py).
if str(CURRENT_DIR) in sys.path:
    sys.path.remove(str(CURRENT_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ttest_ind
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from src.preprocessing import preprocess_and_split
from src.utils import DATA_PROCESSED_DIR, FEATURE_COLUMNS, STATISTICS_OUTPUT_DIR, ensure_project_dirs, write_json


sns.set_theme(style="whitegrid")


def run_statistical_analysis(
    input_csv: Path = DATA_PROCESSED_DIR / "model_dataset.csv",
    output_dir: Path = STATISTICS_OUTPUT_DIR,
) -> Dict[str, Path]:
    ensure_project_dirs()

    input_csv = Path(input_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        preprocess_and_split(DATA_PROCESSED_DIR / "features.csv")

    df = pd.read_csv(input_csv)
    if "fatigue_label" not in df.columns:
        raise ValueError("fatigue_label column is required for statistical analysis.")

    results: Dict[str, Path] = {}

    corr_df = df[FEATURE_COLUMNS + ["fatigue_label"]].corr(numeric_only=True)
    corr_path = output_dir / "correlation_matrix.csv"
    corr_df.to_csv(corr_path)
    results["correlation_matrix_csv"] = corr_path

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_df, cmap="coolwarm", annot=True, fmt=".2f", square=True)
    plt.title("Feature Correlation Heatmap")
    heatmap_path = output_dir / "correlation_heatmap.png"
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=200)
    plt.close()
    results["correlation_heatmap"] = heatmap_path

    n_features = len(FEATURE_COLUMNS)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, feature in enumerate(FEATURE_COLUMNS):
        sns.histplot(df, x=feature, hue="fatigue_label", kde=True, ax=axes[idx], element="step")
        axes[idx].set_title(f"Distribution: {feature}")

    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    distributions_path = output_dir / "feature_distributions.png"
    plt.savefig(distributions_path, dpi=200)
    plt.close()
    results["feature_distributions"] = distributions_path

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = np.array(axes).reshape(-1)

    for idx, feature in enumerate(FEATURE_COLUMNS):
        sns.boxplot(
            data=df,
            x="fatigue_label",
            y=feature,
            hue="fatigue_label",
            ax=axes[idx],
            palette="Set2",
            dodge=False,
        )
        if axes[idx].legend_ is not None:
            axes[idx].legend_.remove()
        axes[idx].set_title(f"Fatigue vs {feature}")

    for idx in range(n_features, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    fatigue_vs_path = output_dir / "fatigue_vs_features.png"
    plt.savefig(fatigue_vs_path, dpi=200)
    plt.close()
    results["fatigue_vs_features"] = fatigue_vs_path

    scaler = StandardScaler()
    pca_features = scaler.fit_transform(df[FEATURE_COLUMNS])
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(pca_features)

    pca_df = pd.DataFrame(
        {
            "pc1": comps[:, 0],
            "pc2": comps[:, 1],
            "fatigue_label": df["fatigue_label"].values,
        }
    )

    pca_csv_path = output_dir / "pca_components.csv"
    pca_df.to_csv(pca_csv_path, index=False)
    results["pca_components_csv"] = pca_csv_path

    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=pca_df, x="pc1", y="pc2", hue="fatigue_label", palette="viridis", s=25)
    plt.title("PCA Projection of Eye Features")
    plt.tight_layout()
    pca_plot_path = output_dir / "pca_scatter.png"
    plt.savefig(pca_plot_path, dpi=200)
    plt.close()
    results["pca_scatter"] = pca_plot_path

    ttest_rows = []
    low_df = df[df["fatigue_label"] == 0]
    high_df = df[df["fatigue_label"] == 2]

    for feature in FEATURE_COLUMNS:
        if len(low_df) > 2 and len(high_df) > 2:
            statistic, p_value = ttest_ind(
                low_df[feature],
                high_df[feature],
                equal_var=False,
                nan_policy="omit",
            )
        else:
            statistic, p_value = np.nan, np.nan

        ttest_rows.append(
            {
                "feature": feature,
                "t_statistic": statistic,
                "p_value": p_value,
            }
        )

    ttest_df = pd.DataFrame(ttest_rows)
    ttest_path = output_dir / "hypothesis_ttest_low_vs_high.csv"
    ttest_df.to_csv(ttest_path, index=False)
    results["ttest_csv"] = ttest_path

    rf = RandomForestClassifier(n_estimators=250, random_state=42)
    rf.fit(df[FEATURE_COLUMNS], df["fatigue_label"])
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance": rf.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    importance_path = output_dir / "feature_importance.csv"
    importance_df.to_csv(importance_path, index=False)
    results["feature_importance_csv"] = importance_path

    plt.figure(figsize=(10, 5))
    sns.barplot(
        data=importance_df,
        x="importance",
        y="feature",
        hue="feature",
        palette="Blues_r",
        dodge=False,
        legend=False,
    )
    plt.title("Feature Importance Ranking")
    plt.tight_layout()
    importance_plot_path = output_dir / "feature_importance.png"
    plt.savefig(importance_plot_path, dpi=200)
    plt.close()
    results["feature_importance_plot"] = importance_plot_path

    summary_path = output_dir / "statistics_summary.json"
    write_json(
        summary_path,
        {
            "samples": int(len(df)),
            "features": FEATURE_COLUMNS,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "top_feature_importance": importance_df.head(3).to_dict(orient="records"),
        },
    )
    results["summary_json"] = summary_path

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run statistical analysis for fatigue features.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_PROCESSED_DIR / "model_dataset.csv"),
        help="Processed model dataset CSV path.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(STATISTICS_OUTPUT_DIR),
        help="Output folder for statistical plots and tables.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_statistical_analysis(Path(args.input), Path(args.output_dir))
    print("Generated statistical outputs:")
    for key, value in outputs.items():
        print(f"  - {key}: {value}")


if __name__ == "__main__":
    main()
