from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

from train_volatility import FEATURES_PATH, MARKET_FEATURES, SENTIMENT_FEATURES, TARGET

MODELS_DIR = Path("models")
REPORT_PATH = Path("reports/robustness_report.md")


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def run_robustness_checks(
    features_path: Path = FEATURES_PATH,
    models_dir: Path = MODELS_DIR,
    report_path: Path = REPORT_PATH,
) -> None:
    """Evaluate volatility baseline vs. news-enhanced models across tickers and months."""
    df = pd.read_parquet(features_path)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df[TARGET] = (
        df.groupby("ticker")["daily_return"]
        .transform(lambda s: s.shift(-1).rolling(5).std().shift(-4) * np.sqrt(252))
    )

    all_features = MARKET_FEATURES + SENTIMENT_FEATURES
    df = df.dropna(subset=all_features + [TARGET]).copy()
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    unique_dates = sorted(df["date"].unique())
    val_end = unique_dates[int(len(unique_dates) * 0.85)]
    test_df = df[df["date"] > val_end].copy()
    test_df["month"] = test_df["date"].str.slice(0, 7)

    baseline = xgb.Booster()
    baseline.load_model(models_dir / "vol_baseline_model.json")
    enhanced = xgb.Booster()
    enhanced.load_model(models_dir / "vol_news_enhanced_model.json")

    test_df["pred_base"] = baseline.predict(xgb.DMatrix(test_df[MARKET_FEATURES], feature_names=MARKET_FEATURES))
    test_df["pred_enh"] = enhanced.predict(xgb.DMatrix(test_df[all_features], feature_names=all_features))

    lines = [
        "# Volatility Model Robustness Report (Test Set)\n",
        "## 1. Performance by Ticker\n",
        "| Ticker | N | Base RMSE | Enh RMSE | Base R² | Enh R² | Better Model |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for ticker, grp in test_df.groupby("ticker"):
        mb = calc_metrics(grp[TARGET].values, grp["pred_base"].values)
        me = calc_metrics(grp[TARGET].values, grp["pred_enh"].values)
        better = "News-Enhanced" if me["rmse"] < mb["rmse"] else "Baseline"
        lines.append(
            f"| {ticker} | {len(grp)} | {mb['rmse']:.4f} | {me['rmse']:.4f} | "
            f"{mb['r2']:.4f} | {me['r2']:.4f} | {better} |"
        )

    lines.extend([
        "\n## 2. Performance by Month\n",
        "| Month | N | Base RMSE | Enh RMSE | Base R² | Enh R² | Better Model |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])

    for month, grp in test_df.groupby("month"):
        mb = calc_metrics(grp[TARGET].values, grp["pred_base"].values)
        me = calc_metrics(grp[TARGET].values, grp["pred_enh"].values)
        better = "News-Enhanced" if me["rmse"] < mb["rmse"] else "Baseline"
        lines.append(
            f"| {month} | {len(grp)} | {mb['rmse']:.4f} | {me['rmse']:.4f} | "
            f"{mb['r2']:.4f} | {me['r2']:.4f} | {better} |"
        )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Robustness report saved to {report_path}")


if __name__ == "__main__":
    run_robustness_checks()
