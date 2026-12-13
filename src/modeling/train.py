
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

FEATURES_PATH = Path("data/processed/market_features.parquet")
MODELS_DIR = Path("models")
REPORT_PATH = Path("reports/model_comparison.md")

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

TARGET = "next_day_return"


def evaluate_model(
    model: xgb.Booster,
    X: pd.DataFrame,
    y: pd.Series,
) -> dict[str, float]:
    """Calculate regression and directional accuracy metrics."""
    dmatrix = xgb.DMatrix(X, feature_names=list(X.columns))
    predictions = model.predict(dmatrix)
    actual = y.to_numpy(dtype=float)

    errors = actual - predictions

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    ss_res = np.sum(errors ** 2)
    ss_tot = np.sum((actual - np.mean(actual)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    directional_accuracy = np.mean(
        (predictions > 0) == (actual > 0)
    )

    return {
        "rmse": float(rmse),
        "mae": float(mae),
        "r2": float(r2),
        "dir_acc": float(directional_accuracy),
    }


def train_model(
    train_df: pd.DataFrame,
    features: list[str],
) -> xgb.Booster:
    """Train a regression model using XGBoost's native API."""
    X_train = train_df[features]
    y_train = train_df[TARGET]

    dtrain = xgb.DMatrix(
        X_train,
        label=y_train,
        feature_names=features,
    )

    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "max_depth": 4,
        "eta": 0.05,
        "seed": 42,
        "tree_method": "hist",
        "nthread": 4,
    }

    return xgb.train(
        params=params,
        dtrain=dtrain,
        num_boost_round=200,
        verbose_eval=False,
    )


def train_and_evaluate(
    features_path: Path = FEATURES_PATH,
    models_dir: Path = MODELS_DIR,
    report_path: Path = REPORT_PATH,
) -> None:
    """Train baseline and news-enhanced models chronologically."""
    models_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(features_path)

    required_columns = (
        MARKET_FEATURES + SENTIMENT_FEATURES + [TARGET, "date", "ticker"]
    )
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df["date"] = pd.to_datetime(df["date"])

    feature_columns = MARKET_FEATURES + SENTIMENT_FEATURES + [TARGET]

    # Ensure all model inputs are numeric.
    for col in feature_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove missing and infinite values.
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=feature_columns).copy()
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    unique_dates = np.sort(df["date"].unique())
    n_dates = len(unique_dates)

    if n_dates < 10:
        raise ValueError(
            f"Only {n_dates} unique dates available. "
            "More dates are needed for chronological splitting."
        )

    # Exact chronological 70% / 15% / 15% split by unique dates.
    train_index = int(n_dates * 0.70) - 1
    val_index = int(n_dates * 0.85) - 1

    train_end = unique_dates[train_index]
    val_end = unique_dates[val_index]

    train_df = df[df["date"] <= train_end].copy()
    val_df = df[
        (df["date"] > train_end) & (df["date"] <= val_end)
    ].copy()
    test_df = df[df["date"] > val_end].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One of the chronological data splits is empty.")

    print(f"Training rows:   {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Testing rows:    {len(test_df)}")

    # Save test data for explainability.
    test_df.to_parquet(
        models_dir / "test_split.parquet",
        index=False,
    )

    # Model 1: Market-only baseline.
    print("\nTraining baseline model...")
    baseline = train_model(train_df, MARKET_FEATURES)

    # Model 2: Market + financial news sentiment.
    enhanced_features = MARKET_FEATURES + SENTIMENT_FEATURES

    print("Training news-enhanced model...")
    enhanced = train_model(train_df, enhanced_features)

    # Save native XGBoost models.
    baseline.save_model(str(models_dir / "baseline_model.json"))
    enhanced.save_model(str(models_dir / "news_enhanced_model.json"))

    results = {
        "Baseline (Val)": evaluate_model(
            baseline, val_df[MARKET_FEATURES], val_df[TARGET]
        ),
        "News-Enhanced (Val)": evaluate_model(
            enhanced, val_df[enhanced_features], val_df[TARGET]
        ),
        "Baseline (Test)": evaluate_model(
            baseline, test_df[MARKET_FEATURES], test_df[TARGET]
        ),
        "News-Enhanced (Test)": evaluate_model(
            enhanced, test_df[enhanced_features], test_df[TARGET]
        ),
    }

    lines = [
        "# Model Comparison Report\n",
        (
            f"- **Train:** {train_df['date'].min().date()} to "
            f"{train_df['date'].max().date()} ({len(train_df)} rows)"
        ),
        (
            f"- **Validation:** {val_df['date'].min().date()} to "
            f"{val_df['date'].max().date()} ({len(val_df)} rows)"
        ),
        (
            f"- **Test:** {test_df['date'].min().date()} to "
            f"{test_df['date'].max().date()} ({len(test_df)} rows)\n"
        ),
        "| Model & Split | RMSE | MAE | R² | Directional Accuracy |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for name, metrics in results.items():
        lines.append(
            f"| {name} | {metrics['rmse']:.6f} | "
            f"{metrics['mae']:.6f} | {metrics['r2']:.4f} | "
            f"{metrics['dir_acc']:.2%} |"
        )

    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("\nTraining completed.")
    print(f"Models saved in: {models_dir}")
    print(f"Comparison report: {report_path}")


if __name__ == "__main__":
    train_and_evaluate()
