"""Run with: python -m streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from feedback_lens.engine import LABELS, analyse, read_csv, safe_csv

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Feedback Lens", page_icon="◉", layout="wide")
st.markdown("""<style>
.stApp {background: #0d1423;}
[data-testid="stMetric"] {background:#172338; padding:20px; border-radius:12px; border:1px solid #2a3a50;}
h1 {letter-spacing:-1.5px;}
</style>""", unsafe_allow_html=True)
st.caption("FEEDBACK LENS  /  CUSTOMER INTELLIGENCE")
st.title("Turn feedback into a clearer picture.")
st.write("Explore sentiment, discover recurring themes, and find the reviews behind the numbers.")

with st.sidebar:
    st.header("Your data")
    upload = st.file_uploader("Upload feedback CSV", type="csv")
    st.caption("UTF-8 CSV · up to 10,000 rows · 5 MB")
    st.download_button("Download sample CSV", (ROOT / "data/sample_feedback.csv").read_bytes(),
                       "sample_feedback.csv", "text/csv")
    st.divider()
    st.caption("English sentiment baseline. Bahasa Malaysia and mixed-language feedback need separate validation.")

try:
    raw = read_csv(upload.getvalue() if upload else (ROOT / "data/sample_feedback.csv").read_bytes())
except ValueError as exc:
    st.error(str(exc))
    st.stop()

if upload is None:
    st.info("Exploring synthetic demo feedback. Upload your own CSV to begin a separate analysis.")

with st.sidebar:
    columns = raw.columns.tolist()
    text_column = st.selectbox("Feedback column", columns, index=columns.index("feedback") if "feedback" in columns else 0)
    date_options = ["None"] + [col for col in columns if col != text_column]
    date_column = st.selectbox("Date column (ISO dates recommended)", date_options,
                               index=date_options.index("date") if "date" in date_options else 0)
    topic_count = st.slider("Requested themes", 2, 8, 4)
    threshold = st.slider("Sentiment threshold", 0.05, 0.50, 0.05, 0.05,
                          help="Higher values classify more reviews as neutral. This is not a confidence threshold.")
    deduplicate = st.checkbox("Remove duplicate feedback", value=False)

try:
    result = analyse(raw, text_column, None if date_column == "None" else date_column,
                     topic_count, threshold, deduplicate)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

with st.expander("Data quality and processing details"):
    st.json(result.quality)
    st.caption("Blank and oversized reviews are skipped. Duplicate matching ignores case and surrounding spaces. Invalid dates remain in totals but are excluded from the timeline. source_row refers to the CSV record number including its header.")

all_rows = result.rows
filter_a, filter_b, filter_c = st.columns([1, 1, 2])
sentiments = filter_a.multiselect("Sentiment", LABELS, default=LABELS)
themes = filter_b.multiselect("Theme", sorted(all_rows.theme.unique()), default=sorted(all_rows.theme.unique()))
query = filter_c.text_input("Search feedback", placeholder="Search for delivery, payment, support…")
view = all_rows[all_rows.sentiment.isin(sentiments) & all_rows.theme.isin(themes)]
if query:
    view = view[view.feedback.str.contains(query, case=False, regex=False)]

a, b, c, d = st.columns(4)
a.metric("Reviews in view", f"{len(view):,}")
b.metric("Positive", f"{view.sentiment.eq('Positive').mean():.0%}" if len(view) else "—")
c.metric("Negative", f"{view.sentiment.eq('Negative').mean():.0%}" if len(view) else "—")
d.metric("Mean sentiment", f"{view.sentiment_score.mean():+.2f}" if len(view) else "—")
st.caption(f"Showing {len(view):,} of {len(all_rows):,} analysed reviews. All charts and exports use these filters; theme definitions are fitted on the full analysed batch.")

overview, topic_tab, review_tab, method_tab = st.tabs(["Overview", "Themes & priorities", "Review explorer", "How it works"])
with overview:
    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment mix")
        counts = view.sentiment.value_counts().reindex(LABELS, fill_value=0).rename("Reviews")
        st.bar_chart(counts, color="#38bdf8")
    with right:
        st.subheader("Feedback over time")
        if "date" in view.columns and view.date.notna().any():
            timeline = view.dropna(subset=["date"]).groupby(["date", "sentiment"]).size().unstack(fill_value=0)
            st.line_chart(timeline.reindex(columns=LABELS, fill_value=0))
        else:
            st.caption("Choose a valid date column to see the timeline.")
    if len(view):
        negative = int(view.sentiment.eq("Negative").sum())
        st.subheader("Analyst briefing")
        st.write(f"{negative} of {len(view)} visible reviews are classified as negative ({negative / len(view):.0%}). Inspect the themes and read examples before recommending an action.")
    else:
        st.info("No reviews match these filters. Clear the search or select more categories.")
with topic_tab:
    st.subheader("Where to investigate first")
    if len(result.topics):
        summary = view.groupby("theme").agg(reviews=("feedback", "size"),
                    negative_reviews=("sentiment", lambda values: values.eq("Negative").sum()))
        summary["negative_share"] = summary.negative_reviews / summary.reviews
        summary = summary.reset_index().merge(result.topics, on="theme", how="left")
        st.dataframe(summary.sort_values("negative_reviews", ascending=False), hide_index=True,
                     column_config={"negative_share": st.column_config.NumberColumn(format="percent")})
        st.caption("Ranked by negative review count. Keywords describe learned word patterns; an analyst should name and validate each theme. Unassigned reviews have no usable topic weight.")
    else:
        st.info("There is not enough usable vocabulary to discover themes. Sentiment analysis is still available.")
with review_tab:
    st.subheader("Read the evidence")
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("Export filtered analysis", safe_csv(view), "feedback_analysis.csv", "text/csv")
with method_tab:
    st.markdown("""
**Sentiment:** VADER uses a sentiment lexicon and rules for features such as negation and punctuation.
Its compound score ranges from −1 to +1; it is not a probability or a confidence score.

**Themes:** TF-IDF weights words and phrases, then non-negative matrix factorization (NMF)
learns recurring patterns from this batch. Each review receives its strongest theme.
Topic IDs can change when the data or requested theme count changes.

**Limits:** Sarcasm, mixed sentiment, domain language and Bahasa Malaysia may be misread.
The sample is synthetic and demonstrates the workflow; it does not establish real-world accuracy.
This project uses classical NLP and unsupervised machine learning, with no generative AI or API calls.

**Data handling:** Uploaded data is processed in the Python server's memory and is not written
to disk by this app. On a hosted deployment, uploads travel to that server. Reloading or ending
a session does not guarantee immediate memory erasure. Use anonymised feedback for public demos.
""")
