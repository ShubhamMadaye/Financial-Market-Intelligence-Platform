from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb

FEATURES_PATH = Path("data/processed/market_features.parquet")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")
COMP_REPORT_PATH = Path("reports/volatility_model_comparison.md")
SHAP_REPORT_PATH = Path("reports/volatility_shap_summary.md")

MARKET_FEATURES = [
    "daily_return",
    "return_lag_1",
    "return_lag_2",
    "return_lag_5",
    "rolling_vol_5d",
    "rolling_vol_21d",
    "volume_change",
]

SENTIMENT_FEATURES = [
    "mean_sentiment",
    "sentiment_lag_1",
    "sentiment_lag_2",
    "sentiment_lag_3",
    "sentiment_rolling_3d",
    "article_count",
    "article_count_lag_1",
]

TARGET = "future_vol_5d"


def evaluate_regression(booster: xgb.Booster, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute RMSE, MAE, and R2 for volatility regression."""
    dmat = xgb.DMatrix(X, feature_names=list(X.columns))
    preds = booster.predict(dmat)
    y_arr = np.asarray(y, dtype=float)
    err = preds - y_arr
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def run_volatility_experiment(
    features_path: Path = FEATURES_PATH,
    models_dir: Path = MODELS_DIR,
    figures_dir: Path = FIGURES_DIR,
    comp_report_path: Path = COMP_REPORT_PATH,
    shap_report_path: Path = SHAP_REPORT_PATH,
) -> None:
    """Train and evaluate baseline vs. news-enhanced XGBoost models for 5-day realised volatility."""
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    comp_report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Forward 5-day realised volatility (t+1 to t+5), annualized
    df[TARGET] = (
        df.groupby("ticker")["daily_return"]
        .transform(lambda s: s.shift(-1).rolling(5).std().shift(-4) * np.sqrt(252))
    )

    all_features = MARKET_FEATURES + SENTIMENT_FEATURES
    df = df.dropna(subset=all_features + [TARGET]).copy()
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Chronological 70% / 15% / 15% split by unique trading dates
    unique_dates = sorted(df["date"].unique())
    n_dates = len(unique_dates)
    train_end = unique_dates[int(n_dates * 0.70)]
    val_end = unique_dates[int(n_dates * 0.85)]

    train_df = df[df["date"] <= train_end]
    val_df = df[(df["date"] > train_end) & (df["date"] <= val_end)]
    test_df = df[df["date"] > val_end]

    params = {
        "objective": "reg:squarederror",
        "max_depth": 4,
        "eta": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
    }

    dtrain_base = xgb.DMatrix(train_df[MARKET_FEATURES], label=train_df[TARGET], feature_names=MARKET_FEATURES)
    dtrain_enh = xgb.DMatrix(train_df[all_features], label=train_df[TARGET], feature_names=all_features)

    baseline = xgb.train(params, dtrain_base, num_boost_round=200)
    enhanced = xgb.train(params, dtrain_enh, num_boost_round=200)

    baseline.save_model(models_dir / "vol_baseline_model.json")
    enhanced.save_model(models_dir / "vol_news_enhanced_model.json")

    results = {
        "Baseline (Val)": evaluate_regression(baseline, val_df[MARKET_FEATURES], val_df[TARGET]),
        "News-Enhanced (Val)": evaluate_regression(enhanced, val_df[all_features], val_df[TARGET]),
        "Baseline (Test)": evaluate_regression(baseline, test_df[MARKET_FEATURES], test_df[TARGET]),
        "News-Enhanced (Test)": evaluate_regression(enhanced, test_df[all_features], test_df[TARGET]),
    }

    lines = [
        "# Volatility Prediction Model Comparison (`future_vol_5d`)\n",
        f"- **Train:** {train_df['date'].min()} to {train_df['date'].max()} ({len(train_df)} rows)",
        f"- **Validation:** {val_df['date'].min()} to {val_df['date'].max()} ({len(val_df)} rows)",
        f"- **Test:** {test_df['date'].min()} to {test_df['date'].max()} ({len(test_df)} rows)\n",
        "| Model & Split | RMSE | MAE | R² |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        lines.append(f"| {name} | {m['rmse']:.6f} | {m['mae']:.6f} | {m['r2']:.4f} |")

    comp_report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Native XGBoost TreeSHAP on test set
    dtest = xgb.DMatrix(test_df[all_features], feature_names=all_features)
    contribs = enhanced.predict(dtest, pred_contribs=True)
    shap_values = contribs[:, :-1]  # exclude bias term

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = (
        pd.DataFrame({"feature": all_features, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    # Bar plot of mean |SHAP|
    fig, ax = plt.subplots(figsize=(9, 5.5))
    top_df = importance_df.iloc[::-1]
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="steelblue", edgecolor="black")
    ax.set_title("SHAP Feature Importance — Volatility Prediction (Test Set)")
    ax.set_xlabel("Mean |SHAP|")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "volatility_shap_summary.png", dpi=150)
    plt.close(fig)

    shap_lines = [
        "# SHAP Feature Importance (Volatility News-Enhanced Model)\n",
        "SHAP values were calculated using XGBoost's native `pred_contribs=True` TreeSHAP implementation.\n",
        "| Rank | Feature | Mean Absolute SHAP |",
        "| ---: | :--- | ---: |",
    ]
    for idx, row in importance_df.iterrows():
        shap_lines.append(f"| {idx + 1} | `{row['feature']}` | {row['mean_abs_shap']:.6f} |")

    shap_lines.append("\nVisualization saved to `reports/figures/volatility_shap_summary.png`.")
    shap_report_path.write_text("\n".join(shap_lines) + "\n", encoding="utf-8")

    print(f"Volatility experiment complete. Reports saved to {comp_report_path} and {shap_report_path}")


if __name__ == "__main__":
    run_volatility_experiment()
