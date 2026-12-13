import re
from pathlib import Path
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

CLEAN_NEWS_PATH = Path("data/processed/cleaned_news.csv")
NEWS_SENTIMENT_PATH = Path("data/processed/news_sentiment.csv")
DAILY_SENTIMENT_PATH = Path("data/processed/daily_sentiment.csv")


def preprocess_text(text: str) -> str:
    """Normalize whitespace and strip non-printable characters from headline text."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return text


def classify_sentiment(compound: float, pos_thresh: float = 0.05, neg_thresh: float = -0.05) -> str:
    """Map VADER compound score to positive, negative, or neutral."""
    if compound >= pos_thresh:
        return "positive"
    if compound <= neg_thresh:
        return "negative"
    return "neutral"


def run_sentiment_analysis(
    input_path: Path = CLEAN_NEWS_PATH,
    output_path: Path = NEWS_SENTIMENT_PATH,
    daily_output_path: Path = DAILY_SENTIMENT_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score news headlines, classify sentiment, and aggregate daily sentiment by ticker."""
    df = pd.read_csv(input_path)
    df["clean_headline"] = df["headline"].apply(preprocess_text)

    analyzer = SentimentIntensityAnalyzer()
    scores = df["clean_headline"].apply(analyzer.polarity_scores)
    scores_df = pd.DataFrame(scores.tolist())

    df["sentiment_neg"] = scores_df["neg"]
    df["sentiment_neu"] = scores_df["neu"]
    df["sentiment_pos"] = scores_df["pos"]
    df["sentiment_compound"] = scores_df["compound"]
    df["sentiment_label"] = df["sentiment_compound"].apply(classify_sentiment)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # Daily sentiment aggregation by ticker
    daily = (
        df.groupby(["ticker", "date"])
        .agg(
            article_count=("headline", "count"),
            mean_sentiment=("sentiment_compound", "mean"),
            pos_count=("sentiment_label", lambda s: (s == "positive").sum()),
            neg_count=("sentiment_label", lambda s: (s == "negative").sum()),
            neu_count=("sentiment_label", lambda s: (s == "neutral").sum()),
        )
        .reset_index()
    )
    daily.to_csv(daily_output_path, index=False)

    print(f"Saved {len(df)} scored articles to {output_path}")
    print(f"Saved {len(daily)} daily ticker-date aggregates to {daily_output_path}")
    print("\nOverall sentiment distribution:")
    print(df["sentiment_label"].value_counts().to_string())
    print("\nSentiment distribution by company:")
    print(pd.crosstab(df["ticker"], df["sentiment_label"]).to_string())

    return df, daily


if __name__ == "__main__":
    run_sentiment_analysis()
