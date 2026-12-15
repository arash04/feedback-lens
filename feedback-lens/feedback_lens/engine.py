"""Pure analysis functions shared by the dashboard, evaluation and tests."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

MAX_ROWS = 10_000
MAX_BYTES = 5 * 1024 * 1024
MAX_TEXT_LENGTH = 5_000
LABELS = ["Negative", "Neutral", "Positive"]


@dataclass
class Analysis:
    rows: pd.DataFrame
    topics: pd.DataFrame
    quality: dict[str, int]


def read_csv(data: bytes) -> pd.DataFrame:
    if len(data) > MAX_BYTES:
        raise ValueError("Use a CSV smaller than 5 MB.")
    try:
        frame = pd.read_csv(io.BytesIO(data), encoding="utf-8-sig", nrows=MAX_ROWS + 1)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ValueError("Use a valid UTF-8 CSV with a header row.") from exc
    if frame.empty:
        raise ValueError("The CSV has no data rows.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Use at most {MAX_ROWS:,} rows per upload.")
    return frame


@lru_cache(maxsize=1)
def sentiment_model() -> SentimentIntensityAnalyzer:
    return SentimentIntensityAnalyzer()


def score_text(text: str, threshold: float = 0.05) -> tuple[str, float]:
    if not 0 < threshold <= 1:
        raise ValueError("Sentiment threshold must be greater than 0 and at most 1.")
    compound = sentiment_model().polarity_scores(text)["compound"]
    label = "Positive" if compound >= threshold else "Negative" if compound <= -threshold else "Neutral"
    return label, compound


def discover_topics(texts: list[str], count: int = 4) -> tuple[list[str], pd.DataFrame]:
    """Fit TF-IDF + NMF on this batch. Weights are not confidence scores."""
    if not 2 <= count <= 8:
        raise ValueError("Choose between 2 and 8 topics.")
    empty = pd.DataFrame(columns=["theme", "keywords"])
    if len(texts) < 3:
        return ["Unassigned"] * len(texts), empty
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=3000)
    try:
        matrix = vectorizer.fit_transform(texts)
    except ValueError as exc:
        if "empty vocabulary" in str(exc):
            return ["Unassigned"] * len(texts), empty
        raise
    n_topics = min(count, matrix.shape[0], matrix.shape[1])
    if n_topics < 2:
        return ["Unassigned"] * len(texts), empty
    model = NMF(n_components=n_topics, init="nndsvda", random_state=42, max_iter=500)
    weights = model.fit_transform(matrix)
    terms = vectorizer.get_feature_names_out()
    topics = []
    for index, component in enumerate(model.components_):
        keywords = [terms[j] for j in component.argsort()[::-1][:5] if component[j] > 0]
        topics.append({"theme": f"Theme {index + 1}", "keywords": ", ".join(keywords)})
    assignments = [topics[int(np.argmax(row))]["theme"] if row.max() > 1e-10 else "Unassigned" for row in weights]
    return assignments, pd.DataFrame(topics)


def analyse(frame: pd.DataFrame, text_column: str, date_column: str | None = None,
            topic_count: int = 4, threshold: float = 0.05, deduplicate: bool = False) -> Analysis:
    if text_column not in frame.columns:
        raise ValueError("Choose an existing feedback column.")
    if not 0 < threshold <= 1:
        raise ValueError("Sentiment threshold must be greater than 0 and at most 1.")
    if not 2 <= topic_count <= 8:
        raise ValueError("Choose between 2 and 8 topics.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"Use at most {MAX_ROWS:,} rows.")
    if date_column is not None and date_column not in frame.columns:
        raise ValueError("Choose an existing date column.")
    # A canonical output schema prevents uploaded columns from replacing results.
    text = frame[text_column].fillna("").astype(str).str.strip()
    nonblank = text.ne("")
    oversized = text.str.len().gt(MAX_TEXT_LENGTH) & nonblank
    valid = nonblank & ~oversized
    duplicates = text[valid].str.casefold().duplicated()
    keep = valid.copy()
    if deduplicate:
        keep.loc[duplicates.index] = ~duplicates
    rows = pd.DataFrame({"source_row": np.flatnonzero(keep.to_numpy()) + 2,
                         "feedback": text[keep].to_numpy()})
    quality = {"input_rows": len(frame), "blank_rows": int((~nonblank).sum()),
               "oversized_rows": int(oversized.sum()), "duplicate_rows": int(duplicates.sum()),
               "duplicates_removed": int(duplicates.sum()) if deduplicate else 0,
               "invalid_dates": 0, "analysed_rows": len(rows)}
    if date_column:
        parsed = pd.to_datetime(frame.loc[keep, date_column], errors="coerce", utc=True, format="mixed")
        quality["invalid_dates"] = int(parsed.isna().sum())
        rows["date"] = parsed.dt.tz_convert(None).dt.normalize().to_numpy()
    if rows.empty:
        raise ValueError("No usable feedback remains. Choose a text column with nonblank reviews under 5,001 characters.")
    predictions = [score_text(value, threshold) for value in rows["feedback"]]
    rows["sentiment"] = [value[0] for value in predictions]
    rows["sentiment_score"] = [value[1] for value in predictions]
    rows["theme"], topics = discover_topics(rows["feedback"].tolist(), topic_count)
    return Analysis(rows=rows, topics=topics, quality=quality)


def safe_csv(frame: pd.DataFrame) -> bytes:
    """Escape spreadsheet formulas in exported text while preserving numeric data."""
    exported = frame.copy()
    def escape(value):
        if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
            return "'" + value
        return value
    for column in exported.columns:
        exported[column] = exported[column].map(escape)
    return exported.to_csv(index=False, quoting=csv.QUOTE_MINIMAL).encode("utf-8-sig")
