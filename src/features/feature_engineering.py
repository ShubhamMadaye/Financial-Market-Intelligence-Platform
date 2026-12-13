from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

CLEAN_STOCK_PATH = Path("data/processed/cleaned_stock_prices.csv")
DAILY_SENTIMENT_PATH = Path("data/processed/daily_sentiment.csv")
FEATURES_PATH = Path("data/processed/market_features.parquet")
STATS_REPORT_PATH = Path("reports/statistical_analysis.md")


def build_features_and_analyze(
    stock_path: Path = CLEAN_STOCK_PATH,
    sentiment_path: Path = DAILY_SENTIMENT_PATH,
    features_path: Path = FEATURES_PATH,
    report_path: Path = STATS_REPORT_PATH,
) -> pd.DataFrame:
    """Build lagged market/sentiment features and run statistical tests."""
    stocks = pd.read_csv(stock_path)
    sent = pd.read_csv(sentiment_path)

    stocks["date_dt"] = pd.to_datetime(stocks["date"])
    sent["date_dt"] = pd.to_datetime(sent["date"])

    stocks = stocks.sort_values(["ticker", "date_dt"]).reset_index(drop=True)
    trading_days = stocks[["ticker", "date_dt", "date"]].sort_values("date_dt").reset_index(drop=True)

    # Align daily sentiment to same or next trading day
    sent_sorted = sent.sort_values("date_dt").reset_index(drop=True)
    aligned_sent = pd.merge_asof(
        sent_sorted[["ticker", "date_dt", "article_count", "mean_sentiment", "pos_count", "neg_count"]],
        trading_days,
        on="date_dt",
        by="ticker",
        direction="forward",
    ).dropna(subset=["date"])

    # Aggregate in case weekend + Monday articles land on the same trading day
    aligned_sent = (
        aligned_sent.groupby(["ticker", "date"], as_index=False)
        .agg(
            article_count=("article_count", "sum"),
            mean_sentiment=("mean_sentiment", "mean"),
            pos_count=("pos_count", "sum"),
            neg_count=("neg_count", "sum"),
        )
    )

    df = stocks.merge(aligned_sent, on=["ticker", "date"], how="left")
    df[["article_count", "pos_count", "neg_count"]] = df[["article_count", "pos_count", "neg_count"]].fillna(0)
    df["mean_sentiment"] = df["mean_sentiment"].fillna(0.0)

    # Market features & targets
    g = df.groupby("ticker")
    df["daily_return"] = g["close"].pct_change()
    df["next_day_return"] = g["daily_return"].shift(-1)
    df["rolling_vol_5d"] = g["daily_return"].transform(lambda s: s.rolling(5).std() * np.sqrt(252))
    df["rolling_vol_21d"] = g["daily_return"].transform(lambda s: s.rolling(21).std() * np.sqrt(252))
    df["volume_change"] = g["volume"].pct_change()

    for lag in [1, 2, 5]:
        df[f"return_lag_{lag}"] = g["daily_return"].shift(lag)

    # Lagged sentiment features (available at t to predict t+1)
    df["sentiment_lag_1"] = g["mean_sentiment"].shift(1)
    df["sentiment_lag_2"] = g["mean_sentiment"].shift(2)
    df["sentiment_lag_3"] = g["mean_sentiment"].shift(3)
    df["sentiment_rolling_3d"] = g["mean_sentiment"].transform(lambda s: s.rolling(3).mean())
    df["article_count_lag_1"] = g["article_count"].shift(1)

    features_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(features_path, index=False)

    # Statistical tests (on rows with news & valid returns)
    valid = df.dropna(subset=["daily_return", "next_day_return", "rolling_vol_5d", "sentiment_lag_1"]).copy()
    news_days = valid[valid["article_count"] > 0]

    lines = [
        "# Time-Series & Statistical Analysis\n",
        f"- Total trading-day rows: **{len(df)}**",
        f"- Rows with aligned news: **{len(news_days)}**\n",
        "## 1. Correlation: Sentiment vs. Next-Day Return & 5-Day Volatility (News Days)\n",
        "| Feature | Target | Pearson r | Pearson p-value | Spearman rho | Spearman p-value |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]

    for feat in ["mean_sentiment", "sentiment_lag_1", "sentiment_rolling_3d", "article_count"]:
        for target in ["next_day_return", "rolling_vol_5d"]:
            sub = news_days[[feat, target]].dropna()
            pr, pp = stats.pearsonr(sub[feat], sub[target])
            sr, sp = stats.spearmanr(sub[feat], sub[target])
            lines.append(f"| `{feat}` | `{target}` | {pr:.4f} | {pp:.4f} | {sr:.4f} | {sp:.4f} |")

    # Group comparison: positive vs negative sentiment days on next_day_return
    pos_ret = news_days.loc[news_days["mean_sentiment"] >= 0.05, "next_day_return"]
    neg_ret = news_days.loc[news_days["mean_sentiment"] <= -0.05, "next_day_return"]
    t_stat, t_pval = stats.ttest_ind(pos_ret, neg_ret, equal_var=False)

    lines.extend([
        "\n## 2. Positive vs. Negative Sentiment Days (Next-Day Return)",
        f"- Positive sentiment days (n={len(pos_ret)}): mean next-day return = **{pos_ret.mean():.5f}**",
        f"- Negative sentiment days (n={len(neg_ret)}): mean next-day return = **{neg_ret.mean():.5f}**",
        f"- Welch's t-test: t = **{t_stat:.4f}**, p = **{t_pval:.4f}**",
    ])

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved features ({len(df)} rows) to {features_path}")
    print(f"Saved statistical analysis to {report_path}")
    return df


if __name__ == "__main__":
    build_features_and_analyze()
