import io
import pandas as pd
import pytest
from feedback_lens.engine import analyse, discover_topics, read_csv, safe_csv, score_text


@pytest.mark.parametrize("text,label", [
    ("Excellent service! I love it.", "Positive"),
    ("Awful service. I hate it.", "Negative"),
    ("The order number is 123.", "Neutral"),
    ("The service was not good.", "Negative"),
])
def test_sentiment_examples(text, label):
    prediction, score = score_text(text)
    assert prediction == label
    assert -1 <= score <= 1


def test_quality_and_source_alignment():
    frame = pd.DataFrame({"text": [None, " Good ", "good", "x" * 5001, "Bad"],
                          "when": [None, "2026-01-01", "2026-01-02", None, "invalid"]})
    result = analyse(frame, "text", "when", deduplicate=True)
    assert result.rows.source_row.tolist() == [3, 6]
    assert result.rows.feedback.tolist() == ["Good", "Bad"]
    assert result.quality == {"input_rows": 5, "blank_rows": 1, "oversized_rows": 1,
                             "duplicate_rows": 1, "duplicates_removed": 1,
                             "invalid_dates": 1, "analysed_rows": 2}
    assert result.rows.date.isna().sum() == 1


def test_no_feedback_is_explicit_error():
    with pytest.raises(ValueError, match="No usable feedback"):
        analyse(pd.DataFrame({"text": [None, " "]}), "text")


def test_empty_vocabulary_still_allows_sentiment():
    result = analyse(pd.DataFrame({"text": ["the and", "and the", "the or"]}), "text")
    assert result.rows.theme.eq("Unassigned").all()
    assert result.topics.empty


def test_topics_reproducible_and_bounded():
    texts = ["delivery parcel courier", "parcel delivery driver", "payment card refund",
             "refund payment card", "support agent helpful", "agent support request"]
    assignments, topics = discover_topics(texts, 3)
    assert len(assignments) == len(texts)
    assert len(topics) == 3
    assert set(assignments).issubset(set(topics.theme))
    assert assignments == discover_topics(texts, 3)[0]


def test_upload_validation():
    with pytest.raises(ValueError):
        read_csv(b"")
    with pytest.raises(ValueError):
        read_csv(b"\xff\xfe")
    with pytest.raises(ValueError, match="10,000"):
        read_csv(b"feedback\n" + b"good\n" * 10001)
    with pytest.raises(ValueError, match="5 MB"):
        read_csv(b"x" * (5 * 1024 * 1024 + 1))
    assert read_csv(b"feedback\nhello\n").shape == (1, 1)


def test_export_escapes_formulas_but_preserves_numbers():
    frame = pd.DataFrame({"feedback": ["=1+1", "  @SUM(A1)", "plain"], "score": [-0.5, 0.0, 0.8]})
    output = pd.read_csv(io.BytesIO(safe_csv(frame)))
    assert output.feedback.tolist() == ["'=1+1", "'  @SUM(A1)", "plain"]
    assert output.score.tolist() == [-0.5, 0.0, 0.8]


def test_configuration_errors():
    frame = pd.DataFrame({"text": ["good"]})
    with pytest.raises(ValueError):
        analyse(frame, "missing")
    with pytest.raises(ValueError):
        analyse(frame, "text", threshold=0)
    with pytest.raises(ValueError):
        analyse(frame, "text", topic_count=0)
