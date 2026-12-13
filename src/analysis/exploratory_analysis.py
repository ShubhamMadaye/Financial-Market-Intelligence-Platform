from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INTEGRATED_PATH = Path("data/processed/integrated_market_data.parquet")
FIGURES_DIR = Path("reports/figures")
SUMMARY_PATH = Path("reports/eda_summary.md")


def run_eda(
    input_path: Path = INTEGRATED_PATH,
    figures_dir: Path = FIGURES_DIR,
    summary_path: Path = SUMMARY_PATH,
) -> None:
    """Run exploratory data analysis and save plots and summary report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(input_path)
    df["date_dt"] = pd.to_datetime(df["date"])

    # Deduplicate to one row per (ticker, date) for market metrics
    market = df.drop_duplicates(subset=["ticker", "date"]).sort_values(["ticker", "date_dt"]).copy()
    market["rolling_vol_21d"] = (
        market.groupby("ticker")["daily_return"]
        .transform(lambda s: s.rolling(21).std() * np.sqrt(252))
    )

    # 1. Stock price trends (normalized to 100 at start)
    fig, ax = plt.subplots(figsize=(11, 5))
    for ticker, grp in market.groupby("ticker"):
        norm_price = grp["close"] / grp["close"].iloc[0] * 100
        ax.plot(grp["date_dt"], norm_price, label=ticker, linewidth=1.3)
    ax.set_title("Normalized Stock Price Trends (Base = 100)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Price")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "price_trends.png", dpi=150)
    plt.close(fig)

    # 2. Daily returns distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    returns = market["daily_return"].dropna()
    ax.hist(returns, bins=80, edgecolor="black", alpha=0.75)
    ax.axvline(returns.mean(), color="red", linestyle="--", label=f"Mean: {returns.mean():.4f}")
    ax.set_title("Distribution of Daily Stock Returns (All Tickers)")
    ax.set_xlabel("Daily Return")
    ax.set_ylabel("Frequency")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "daily_returns_dist.png", dpi=150)
    plt.close(fig)

    # 3. Average trading volume by ticker
    avg_vol = market.groupby("ticker")["volume"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    avg_vol.plot(kind="bar", ax=ax, color="steelblue", edgecolor="black")
    ax.set_title("Average Daily Trading Volume by Ticker")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Average Volume")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "trading_volume.png", dpi=150)
    plt.close(fig)

    # 4. Historical 21-day annualized volatility
    fig, ax = plt.subplots(figsize=(11, 5))
    for ticker, grp in market.groupby("ticker"):
        ax.plot(grp["date_dt"], grp["rolling_vol_21d"], label=ticker, linewidth=1.1, alpha=0.85)
    ax.set_title("21-Day Rolling Annualized Volatility")
    ax.set_xlabel("Date")
    ax.set_ylabel("Annualized Volatility")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "historical_volatility.png", dpi=150)
    plt.close(fig)

    # 5. News frequency by company
    news_df = df.dropna(subset=["headline"]).copy()
    news_counts = news_df["ticker"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    news_counts.plot(kind="bar", ax=ax, color="darkorange", edgecolor="black")
    ax.set_title("News Article Frequency by Company")
    ax.set_xlabel("Ticker")
    ax.set_ylabel("Article Count")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "news_frequency_by_company.png", dpi=150)
    plt.close(fig)

    # 6. News distribution over time (monthly)
    monthly_news = news_df.set_index("date_dt").resample("ME")["headline"].count()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    monthly_news.plot(kind="line", marker="o", ax=ax, color="teal")
    ax.set_title("Monthly News Article Distribution Over Time")
    ax.set_xlabel("Month")
    ax.set_ylabel("Article Count")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "news_over_time.png", dpi=150)
    plt.close(fig)

    # Compute summary stats for markdown report
    stats = (
        market.groupby("ticker")
        .agg(
            start_close=("close", "first"),
            end_close=("close", "last"),
            mean_return=("daily_return", "mean"),
            return_std=("daily_return", "std"),
            avg_volume=("volume", "mean"),
        )
        .reset_index()
    )
    stats["total_return_pct"] = (stats["end_close"] / stats["start_close"] - 1) * 100
    stats["ann_vol_pct"] = stats["return_std"] * np.sqrt(252) * 100
    stats = stats.merge(
        news_counts.rename("news_count").reset_index().rename(columns={"index": "ticker"}),
        on="ticker",
        how="left",
    ).fillna({"news_count": 0})
    stats["news_count"] = stats["news_count"].astype(int)

    lines = [
        "# Exploratory Data Analysis (EDA) Summary\n",
        "## Market & News Overview by Ticker\n",
        "| Ticker | Start Close | End Close | Total Return (%) | Ann. Volatility (%) | Avg Daily Volume | News Articles |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in stats.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['start_close']:.2f} | {r['end_close']:.2f} | "
            f"{r['total_return_pct']:.2f}% | {r['ann_vol_pct']:.2f}% | "
            f"{r['avg_volume']:,.0f} | {r['news_count']} |"
        )

    lines.extend([
        "\n## Generated Visualizations",
        "- `reports/figures/price_trends.png`",
        "- `reports/figures/daily_returns_dist.png`",
        "- `reports/figures/trading_volume.png`",
        "- `reports/figures/historical_volatility.png`",
        "- `reports/figures/news_frequency_by_company.png`",
        "- `reports/figures/news_over_time.png`",
    ])

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"EDA complete: 6 figures saved to {figures_dir} and summary saved to {summary_path}")


if __name__ == "__main__":
    run_eda()
