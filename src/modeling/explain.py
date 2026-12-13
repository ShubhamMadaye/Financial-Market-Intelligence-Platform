
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

from train import MARKET_FEATURES, SENTIMENT_FEATURES

MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")
SHAP_REPORT_PATH = Path("reports/shap_summary.md")


def run_shap_explainability(
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    report_path: Path = SHAP_REPORT_PATH,
) -> None:
    """Calculate native XGBoost TreeSHAP values and create a summary plot."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "news_enhanced_model.json"
    test_path = models_dir / "test_split.parquet"

    if not model_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Model or test split not found. Run train.py first."
        )

    model = xgb.Booster()
    model.load_model(str(model_path))

    test_df = pd.read_parquet(test_path)

    feature_cols = MARKET_FEATURES + SENTIMENT_FEATURES
    X_test = test_df[feature_cols].astype(float)

    dtest = xgb.DMatrix(
        X_test,
        feature_names=feature_cols,
    )

    # Native TreeSHAP calculation.
    # The final column contains the expected value (bias).
    contributions = model.predict(
        dtest,
        pred_contribs=True,
    )

    shap_values = contributions[:, :-1]

    if shap_values.shape[1] != len(feature_cols):
        raise ValueError("Unexpected SHAP contribution dimensions.")

    # Mean absolute SHAP importance.
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    importance_df = (
        pd.DataFrame({
            "feature": feature_cols,
            "mean_abs_shap": mean_abs_shap,
        })
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Create a SHAP-style summary scatter plot.
    fig, ax = plt.subplots(figsize=(11, 7))

    ordered_indices = importance_df.index.to_numpy()
    feature_order = importance_df["feature"].tolist()

    rng = np.random.default_rng(42)

    for position, feature in enumerate(feature_order):
        feature_index = feature_cols.index(feature)

        values = shap_values[:, feature_index]
        feature_values = X_test[feature].to_numpy()

        if np.ptp(feature_values) > 0:
            normalized_values = (
                (feature_values - feature_values.min())
                / np.ptp(feature_values)
            )
        else:
            normalized_values = np.full(len(feature_values), 0.5)

        jitter = rng.uniform(-0.22, 0.22, size=len(values))

        scatter = ax.scatter(
            values,
            position + jitter,
            c=normalized_values,
            cmap="coolwarm",
            s=13,
            alpha=0.65,
            vmin=0,
            vmax=1,
        )

    ax.set_yticks(range(len(feature_order)))
    ax.set_yticklabels(feature_order)
    ax.set_xlabel("SHAP value (impact on model output)")
    ax.set_ylabel("Features")
    ax.set_title("SHAP Summary - News-Enhanced XGBoost Model")
    ax.axvline(0, linewidth=0.8, linestyle="--")
    ax.invert_yaxis()

    colorbar = fig.colorbar(scatter, ax=ax)
    colorbar.set_label("Feature value (normalized)")

    fig.tight_layout()
    plot_path = figures_dir / "shap_summary.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Save numerical feature importance report.
    lines = [
        "# SHAP Feature Importance (News-Enhanced Model)\n",
        "SHAP values were calculated using XGBoost's native "
        "`pred_contribs=True` TreeSHAP implementation.\n",
        "| Rank | Feature | Mean Absolute SHAP |",
        "| ---: | :--- | ---: |",
    ]

    for index, row in importance_df.iterrows():
        lines.append(
            f"| {index + 1} | `{row['feature']}` | "
            f"{row['mean_abs_shap']:.8f} |"
        )

    lines.append(
        "\nVisualization saved to `reports/figures/shap_summary.png`."
    )

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("Native TreeSHAP calculation completed.")
    print(f"Plot saved to: {plot_path}")
    print(f"Report saved to: {report_path}")


if __name__ == "__main__":
    run_shap_explainability()
