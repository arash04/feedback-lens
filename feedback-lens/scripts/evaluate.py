"""Report an authored illustrative benchmark; never a real-world accuracy claim."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from feedback_lens.engine import LABELS, score_text


def main():
    frame = pd.read_csv(ROOT / "data/evaluation.csv")
    frame["prediction"] = frame.feedback.map(lambda value: score_text(value)[0])
    report = {
        "dataset": "24 manually authored illustrative English examples; no training or tuning performed",
        "warning": "Small synthetic benchmark, not an independent estimate of deployment performance. Mixed sentiment labels are subjective.",
        "rows": len(frame),
        "accuracy": accuracy_score(frame.label, frame.prediction),
        "classification_report": classification_report(frame.label, frame.prediction, labels=LABELS, output_dict=True, zero_division=0),
        "confusion_matrix_labels": LABELS,
        "confusion_matrix_rows_true_columns_predicted": confusion_matrix(frame.label, frame.prediction, labels=LABELS).tolist(),
        "errors": frame.loc[frame.label != frame.prediction].to_dict("records"),
    }
    output = ROOT / "docs/evaluation_results.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
