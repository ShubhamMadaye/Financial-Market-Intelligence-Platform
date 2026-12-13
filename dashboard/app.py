from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Financial Market Intelligence Platform", layout="wide")

st.title("Financial Market Intelligence Platform")
st.markdown(
    "Interactive portfolio dashboard presenting market analytics, financial news sentiment, "
    "XGBoost return & volatility modeling, TreeSHAP explainability, and robustness checks."
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
ROBUST_DIR = REPORTS_DIR / "robustness"


@st.cache_data
def load_data():
    features = pd.read_parquet(DATA_DIR / "market_features.parquet")
    news_sent = pd.read_csv(DATA_DIR / "news_sentiment.csv")
    ticker_perf = pd.read_csv(ROBUST_DIR / "ticker_performance.csv")
    period_perf = pd.read_csv(ROBUST_DIR / "period_performance.csv")
    ablation = pd.read_csv(ROBUST_DIR / "feature_ablation.csv")
    return features, news_sent, ticker_perf, period_perf, ablation


features_df, news_sent_df, ticker_perf_df, period_perf_df, ablation_df = load_data()

tab_market, tab_news, tab_models, tab_explain, tab_findings = st.tabs([
    "A. Market Overview",
    "B. Financial News Intelligence",
    "C. Model Performance",
    "D. Explainability",
    "E. Research Findings",
])

with tab_market:
    st.header("Market Overview")
    tickers = sorted(features_df["ticker"].unique())
    selected = st.multiselect("Select Tickers", tickers, default=tickers[:4])
    sub = features_df[features_df["ticker"].isin(selected)].copy()
    sub["date_dt"] = pd.to_datetime(sub["date"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Closing Price Trends")
        st.line_chart(sub.pivot(index="date_dt", columns="ticker", values="close"))
    with col2:
        st.subheader("21-Day Rolling Annualized Volatility")
        st.line_chart(sub.pivot(index="date_dt", columns="ticker", values="rolling_vol_21d"))

    col3, col4 = st.columns(2)
    with col3:
        st.subheader("Daily Returns")
        st.line_chart(sub.pivot(index="date_dt", columns="ticker", values="daily_return"))
    with col4:
        st.subheader("Trading Volume")
        st.bar_chart(sub.groupby("ticker")["volume"].mean())

with tab_news:
    st.header("Financial News Intelligence")

    news_tickers = sorted(news_sent_df["ticker"].unique())
    sel_news_tickers = st.multiselect("Filter News by Ticker", news_tickers, default=news_tickers)
    n_sub = news_sent_df[news_sent_df["ticker"].isin(sel_news_tickers)].copy()
    n_sub["date_dt"] = pd.to_datetime(n_sub["date"])

    # KPI Row
    total_art = len(n_sub)
    pos_pct = (n_sub["sentiment_label"] == "positive").mean() * 100 if total_art else 0.0
    neu_pct = (n_sub["sentiment_label"] == "neutral").mean() * 100 if total_art else 0.0
    neg_pct = (n_sub["sentiment_label"] == "negative").mean() * 100 if total_art else 0.0
    mean_comp = n_sub["sentiment_compound"].mean() if total_art else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Articles", f"{total_art:,}")
    k2.metric("Positive", f"{pos_pct:.1f}%")
    k3.metric("Neutral", f"{neu_pct:.1f}%")
    k4.metric("Negative", f"{neg_pct:.1f}%")
    k5.metric("Mean Compound", f"{mean_comp:+.3f}")

    sentiment_colors = alt.Scale(
        domain=["positive", "neutral", "negative"],
        range=["#2ca02c", "#7f7f7f", "#d62728"],
    )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Sentiment Breakdown by Company")
        by_comp = (
            n_sub.groupby(["ticker", "sentiment_label"])
            .size()
            .reset_index(name="count")
        )
        chart_comp = (
            alt.Chart(by_comp)
            .mark_bar()
            .encode(
                x=alt.X("count:Q", title="Article Count"),
                y=alt.Y("ticker:N", sort="-x", title="Ticker"),
                color=alt.Color("sentiment_label:N", scale=sentiment_colors, title="Sentiment"),
                tooltip=["ticker", "sentiment_label", "count"],
            )
            .properties(height=320)
        )
        st.altair_chart(chart_comp, use_container_width=True)

    with col2:
        st.subheader("Monthly News Volume & Sentiment")
        monthly = (
            n_sub.set_index("date_dt")
            .resample("ME")
            .agg(article_count=("headline", "count"), mean_sentiment=("sentiment_compound", "mean"))
            .reset_index()
        )
        chart_monthly = (
            alt.Chart(monthly)
            .mark_bar(color="#4c78a8")
            .encode(
                x=alt.X("date_dt:T", title="Month"),
                y=alt.Y("article_count:Q", title="Articles"),
                tooltip=[alt.Tooltip("date_dt:T", format="%Y-%m"), "article_count", alt.Tooltip("mean_sentiment:Q", format="+.3f")],
            )
            .properties(height=320)
        )
        st.altair_chart(chart_monthly, use_container_width=True)

    st.subheader("5-Day Rolling Volatility by Sentiment Regime (News Days)")
    news_days = features_df[
        (features_df["article_count"] > 0) & (features_df["ticker"].isin(sel_news_tickers))
    ].dropna(subset=["rolling_vol_5d"]).copy()
    news_days["sentiment_regime"] = pd.cut(
        news_days["mean_sentiment"],
        bins=[-1.01, -0.05, 0.05, 1.01],
        labels=["Negative", "Neutral", "Positive"],
    )
    regime_colors = alt.Scale(
        domain=["Negative", "Neutral", "Positive"],
        range=["#d62728", "#7f7f7f", "#2ca02c"],
    )
    box = (
        alt.Chart(news_days)
        .mark_boxplot(extent="min-max", size=45)
        .encode(
            x=alt.X("sentiment_regime:N", sort=["Negative", "Neutral", "Positive"], title="Daily Sentiment Regime"),
            y=alt.Y("rolling_vol_5d:Q", title="5-Day Annualized Volatility"),
            color=alt.Color("sentiment_regime:N", scale=regime_colors, legend=None),
        )
    )
    mean_pts = (
        alt.Chart(news_days)
        .mark_point(shape="diamond", size=90, filled=True, color="black")
        .encode(
            x=alt.X("sentiment_regime:N", sort=["Negative", "Neutral", "Positive"]),
            y=alt.Y("mean(rolling_vol_5d):Q"),
            tooltip=[
                alt.Tooltip("sentiment_regime:N", title="Regime"),
                alt.Tooltip("count(rolling_vol_5d):Q", title="Days"),
                alt.Tooltip("mean(rolling_vol_5d):Q", title="Mean Vol", format=".4f"),
                alt.Tooltip("median(rolling_vol_5d):Q", title="Median Vol", format=".4f"),
            ],
        )
    )
    st.altair_chart((box + mean_pts).properties(height=320), use_container_width=True)

with tab_models:
    st.header("Model Performance (Chronological Splits)")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Return Prediction (`next_day_return`)")
        st.markdown((REPORTS_DIR / "model_comparison.md").read_text(encoding="utf-8"))
    with col2:
        st.subheader("Volatility Prediction (`future_vol_5d`)")
        st.markdown((REPORTS_DIR / "volatility_model_comparison.md").read_text(encoding="utf-8"))

    st.subheader("Per-Ticker Volatility Performance (Test Set)")
    st.dataframe(ticker_perf_df, use_container_width=True)
    st.image(str(ROBUST_DIR / "figures" / "ticker_comparison.png"))

with tab_explain:
    st.header("Explainability & Feature Ablation")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Volatility SHAP Feature Importance")
        st.image(str(FIGURES_DIR / "volatility_shap_summary.png"))
    with col2:
        st.subheader("Feature Ablation (Test R²)")
        st.image(str(ROBUST_DIR / "figures" / "feature_ablation.png"))

    st.subheader("Feature Ablation Table")
    st.dataframe(ablation_df, use_container_width=True)

with tab_findings:
    st.header("Research Findings & Statistical Validation")
    st.markdown((ROBUST_DIR / "robustness_summary.md").read_text(encoding="utf-8"))
    st.subheader("Statistical Caveats & Limitations")
    st.info(
        "1. The paired squared-error t-test (p = 0.0061) is computed on identical ticker-date test observations "
        "(n = 972), but consecutive 5-day forward volatility targets overlap across trading days, which can "
        "underestimate standard errors.\n"
        "2. Multiple feature-ablation comparisons were evaluated without formal multiple-testing correction; "
        "the small R² difference between market_plus_sentiment_scores (0.2525) and market_only (0.2495) "
        "should be treated as exploratory rather than conclusive."
    )
    st.subheader("Time-Period Robustness")
    st.dataframe(period_perf_df, use_container_width=True)
