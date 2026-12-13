from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import xgboost as xgb

from train_volatility import MARKET_FEATURES, SENTIMENT_FEATURES, TARGET, evaluate_regression

FEATURES_PATH = Path("data/processed/market_features.parquet")
BASELINE_MODEL_PATH = Path("models/vol_baseline_model.json")
ENHANCED_MODEL_PATH = Path("models/vol_news_enhanced_model.json")
OUT_DIR = Path("reports/robustness")
FIGURES_DIR = OUT_DIR / "figures"

XGB_PARAMS = {
    "objective": "reg:squarederror",
    "max_depth": 4,
    "eta": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "seed": 42,
}


def prepare_volatility_data(features_path: Path = FEATURES_PATH) -> pd.DataFrame:
    """Load market features and construct the 5-day forward realised volatility target."""
    df = pd.read_parquet(features_path)
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df[TARGET] = (
        df.groupby("ticker")["daily_return"]
        .transform(lambda s: s.shift(-1).rolling(5).std().shift(-4) * np.sqrt(252))
    )
    all_features = MARKET_FEATURES + SENTIMENT_FEATURES
    df = df.dropna(subset=all_features + [TARGET]).copy()
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def chronological_splits(df: pd.DataFrame, embargo_days: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split chronologically (70/15/15) with a 5-day embargo before val/test to prevent target overlap."""
    unique_dates = sorted(df["date"].unique())
    n_dates = len(unique_dates)
    train_idx = int(n_dates * 0.70)
    val_idx = int(n_dates * 0.85)

    train_cutoff = unique_dates[max(0, train_idx - embargo_days)]
    val_start = unique_dates[train_idx + 1]
    val_cutoff = unique_dates[max(train_idx + 1, val_idx - embargo_days)]
    test_start = unique_dates[val_idx + 1]

    train_df = df[df["date"] <= train_cutoff].copy()
    val_df = df[(df["date"] >= val_start) & (df["date"] <= val_cutoff)].copy()
    test_df = df[df["date"] >= test_start].copy()
    return train_df, val_df, test_df


def paired_error_test(y: np.ndarray, pred_base: np.ndarray, pred_enh: np.ndarray) -> tuple[float, float]:
    """Paired t-test on squared errors (base - enh); positive t means enh has lower error."""
    se_diff = (y - pred_base) ** 2 - (y - pred_enh) ** 2
    if len(se_diff) < 2 or np.allclose(se_diff, 0):
        return 0.0, 1.0
    t_stat, p_val = stats.ttest_1samp(se_diff, 0.0)
    return float(t_stat), float(p_val)


def run_robustness_checks() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = prepare_volatility_data()
    all_features = MARKET_FEATURES + SENTIMENT_FEATURES

    # Load existing saved models for per-ticker and time-period evaluation
    baseline = xgb.Booster()
    baseline.load_model(BASELINE_MODEL_PATH)
    enhanced = xgb.Booster()
    enhanced.load_model(ENHANCED_MODEL_PATH)

    # Use embargoed chronological splits
    train_df, val_df, test_df = chronological_splits(df, embargo_days=5)

    dtest_base = xgb.DMatrix(test_df[MARKET_FEATURES], feature_names=MARKET_FEATURES)
    dtest_enh = xgb.DMatrix(test_df[all_features], feature_names=all_features)
    test_df["pred_base"] = baseline.predict(dtest_base)
    test_df["pred_enh"] = enhanced.predict(dtest_enh)

    # 1. Per-ticker evaluation
    ticker_rows = []
    for ticker, grp in test_df.groupby("ticker"):
        m_base = evaluate_regression(baseline, grp[MARKET_FEATURES], grp[TARGET])
        m_enh = evaluate_regression(enhanced, grp[all_features], grp[TARGET])
        t_stat, p_val = paired_error_test(grp[TARGET].to_numpy(), grp["pred_base"].to_numpy(), grp["pred_enh"].to_numpy())
        ticker_rows.append({
            "ticker": ticker,
            "n_obs": len(grp),
            "baseline_rmse": m_base["rmse"],
            "enhanced_rmse": m_enh["rmse"],
            "rmse_diff": m_enh["rmse"] - m_base["rmse"],
            "baseline_mae": m_base["mae"],
            "enhanced_mae": m_enh["mae"],
            "mae_diff": m_enh["mae"] - m_base["mae"],
            "baseline_r2": m_base["r2"],
            "enhanced_r2": m_enh["r2"],
            "r2_diff": m_enh["r2"] - m_base["r2"],
            "paired_se_t": t_stat,
            "paired_se_p": p_val,
        })
    ticker_df = pd.DataFrame(ticker_rows).sort_values("r2_diff", ascending=False)
    ticker_df.to_csv(OUT_DIR / "ticker_performance.csv", index=False)

    # 2. Time-period evaluation (3 chronological subperiods of test set)
    test_dates = sorted(test_df["date"].unique())
    sub_bins = np.array_split(test_dates, 3)
    period_rows = []
    for idx, dates_arr in enumerate(sub_bins, start=1):
        sub = test_df[test_df["date"].isin(dates_arr)]
        m_base = evaluate_regression(baseline, sub[MARKET_FEATURES], sub[TARGET])
        m_enh = evaluate_regression(enhanced, sub[all_features], sub[TARGET])
        t_stat, p_val = paired_error_test(sub[TARGET].to_numpy(), sub["pred_base"].to_numpy(), sub["pred_enh"].to_numpy())
        period_rows.append({
            "period": f"Test_P{idx}",
            "start_date": dates_arr[0],
            "end_date": dates_arr[-1],
            "n_obs": len(sub),
            "baseline_rmse": m_base["rmse"],
            "enhanced_rmse": m_enh["rmse"],
            "baseline_mae": m_base["mae"],
            "enhanced_mae": m_enh["mae"],
            "baseline_r2": m_base["r2"],
            "enhanced_r2": m_enh["r2"],
            "r2_diff": m_enh["r2"] - m_base["r2"],
            "paired_se_t": t_stat,
            "paired_se_p": p_val,
        })
    period_df = pd.DataFrame(period_rows)
    period_df.to_csv(OUT_DIR / "period_performance.csv", index=False)

    # 3. Feature ablation (retrained on embargoed train_df, evaluated on test_df)
    ablation_configs = {
        "market_only": MARKET_FEATURES,
        "market_plus_article_count": MARKET_FEATURES + ["article_count", "article_count_lag_1"],
        "market_plus_sentiment_scores": MARKET_FEATURES + [
            "mean_sentiment", "sentiment_lag_1", "sentiment_lag_2", "sentiment_lag_3", "sentiment_rolling_3d"
        ],
        "market_plus_all_news": all_features,
    }
    for feat in SENTIMENT_FEATURES:
        ablation_configs[f"drop_{feat}"] = [f for f in all_features if f != feat]

    ablation_rows = []
    for name, feats in ablation_configs.items():
        dtr = xgb.DMatrix(train_df[feats], label=train_df[TARGET], feature_names=feats)
        model = xgb.train(XGB_PARAMS, dtr, num_boost_round=200)
        m_test = evaluate_regression(model, test_df[feats], test_df[TARGET])
        ablation_rows.append({
            "ablation": name,
            "n_features": len(feats),
            "n_test_obs": len(test_df),
            "test_rmse": m_test["rmse"],
            "test_mae": m_test["mae"],
            "test_r2": m_test["r2"],
        })
    ablation_df = pd.DataFrame(ablation_rows).sort_values("test_r2", ascending=False)
    ablation_df.to_csv(OUT_DIR / "feature_ablation.csv", index=False)

    # 4. Direction of volatility change (future_vol_5d > rolling_vol_5d)
    actual_up = (test_df[TARGET] > test_df["rolling_vol_5d"]).to_numpy()
    base_dir_acc = float(np.mean((test_df["pred_base"].to_numpy() > test_df["rolling_vol_5d"].to_numpy()) == actual_up))
    enh_dir_acc = float(np.mean((test_df["pred_enh"].to_numpy() > test_df["rolling_vol_5d"].to_numpy()) == actual_up))

    # 5. Visualizations
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(ticker_df))
    w = 0.35
    ax.bar(x - w / 2, ticker_df["baseline_r2"], w, label="Baseline (Market Only)", color="steelblue")
    ax.bar(x + w / 2, ticker_df["enhanced_r2"], w, label="News-Enhanced", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(ticker_df["ticker"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Per-Ticker Test R²: Baseline vs. News-Enhanced")
    ax.set_ylabel("R²")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ticker_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(period_df))
    ax.bar(x - w / 2, period_df["baseline_r2"], w, label="Baseline (Market Only)", color="steelblue")
    ax.bar(x + w / 2, period_df["enhanced_r2"], w, label="News-Enhanced", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['period']}\n({r['start_date']}..{r['end_date']})" for _, r in period_df.iterrows()], fontsize=8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_title("Test R² Across Chronological Subperiods")
    ax.set_ylabel("R²")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "period_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ab_plot = ablation_df.iloc[::-1]
    ax.barh(ab_plot["ablation"], ab_plot["test_r2"], color="teal", edgecolor="black")
    ax.set_title("Feature Ablation: Test R² Comparison")
    ax.set_xlabel("Test R²")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_ablation.png", dpi=150)
    plt.close(fig)

    # 6. Summary markdown
    overall_t, overall_p = paired_error_test(
        test_df[TARGET].to_numpy(), test_df["pred_base"].to_numpy(), test_df["pred_enh"].to_numpy()
    )
    summary_lines = [
        "# Volatility Prediction Robustness Summary\n",
        "## 1. Leakage & Split Verification",
        "- `future_vol_5d` is computed strictly from `t+1` to `t+5` daily returns per ticker.",
        "- A **5-day embargo** was applied before validation and test boundaries so no training/validation target overlaps the next split.",
        f"- Identical test observations used for all comparisons: **n = {len(test_df)}** ({test_df['date'].min()} to {test_df['date'].max()}).",
        f"- Overall paired squared-error t-test (Baseline - Enhanced): t = **{overall_t:.4f}**, p = **{overall_p:.4f}**.\n",
        "## 2. Direction of Volatility Change (`future_vol_5d > rolling_vol_5d`)",
        f"- Baseline directional accuracy: **{base_dir_acc:.2%}**",
        f"- News-Enhanced directional accuracy: **{enh_dir_acc:.2%}**\n",
        "## 3. Key Findings",
        "- **Per-ticker:** See `reports/robustness/ticker_performance.csv` and `reports/robustness/figures/ticker_comparison.png`. Note that `JPM` and `PFE` have 0 news articles in the raw news sample.",
        "- **Time periods:** See `reports/robustness/period_performance.csv` and `reports/robustness/figures/period_comparison.png`.",
        "- **Feature ablation:** See `reports/robustness/feature_ablation.csv` and `reports/robustness/figures/feature_ablation.png`.",
    ]
    (OUT_DIR / "robustness_summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print(f"Robustness checks complete. Outputs saved to {OUT_DIR}")


if __name__ == "__main__":
    run_robustness_checks()
