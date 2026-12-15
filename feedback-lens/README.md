# Feedback Lens

**A customer feedback dashboard built with Python, classical NLP and unsupervised machine learning.**

Customer reviews contain useful signals, but reading a growing spreadsheet one row at a time makes recurring problems hard to see. Feedback Lens turns a CSV into sentiment summaries, learned themes and a searchable evidence table so an analyst can decide where to investigate.

This project demonstrates an end-to-end analytics workflow: input validation → text analysis → theme discovery → dashboard → CSV export. It runs locally without API keys or model downloads after package installation.

## Features

- Upload a UTF-8 CSV and choose the feedback and optional date columns.
- Classify English sentiment as positive, neutral or negative with VADER.
- Discover word patterns using TF-IDF and non-negative matrix factorization (NMF).
- Explore sentiment mix and daily feedback volume.
- Rank themes by the number of negative reviews, then read the underlying examples.
- Filter by sentiment, theme and literal text search; export exactly the filtered rows.
- Inspect blank rows, duplicate text, invalid dates and oversized reviews.
- Start immediately with 48 synthetic feedback records (47 nonblank).

## Quick start

Use Python 3.12 or newer. Python 3.12 is the version configured in CI.

```powershell
# Windows PowerShell, from the extracted project folder
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Python 3.12 is not installed, use `python -m venv .venv` with your installed Python. No environment activation is required with the commands above.

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. Internet access is needed for the initial package installation. The analysis itself makes no API calls.

## Try the demo

1. Launch the app; the synthetic sample loads automatically.
2. Open **Themes & priorities** and find a theme with negative feedback.
3. Filter to **Negative** and select that theme.
4. Use **Review explorer** to check individual examples before drawing conclusions.
5. Export the filtered analysis and open it in Excel or Power BI.
6. Upload your own anonymised CSV and select the correct columns.

All summary metrics, charts, theme counts and exported rows follow the current filters. Theme definitions are learned from the full analysed batch before filtering.

## CSV format

```csv
feedback,date,channel
"The parcel arrived in perfect condition.",2026-11-01,App
"Support was rude and the issue remains unresolved.",2026-11-02,Email
"The order contains two items.",2026-11-03,Web
```

Only a feedback column is required. Columns can have different names: select them in the sidebar. ISO dates such as `2026-11-02` are recommended; ambiguous day/month formats should be converted before uploading. Parsed timestamps are normalised to UTC days.

Limits: 5 MB, 10,000 records, 5,000 characters per review. Blank and oversized reviews are skipped and counted. Duplicate removal is optional and compares case-folded text after trimming surrounding spaces; keep duplicates when repeated messages represent real independent customers. Invalid dates are excluded from the timeline but retained in overall counts. No automatic language detection is performed.

The exported schema is `source_row`, `feedback`, optional `date`, `sentiment`, `sentiment_score`, `theme`. Other source columns are not copied into the analysis export. `source_row` identifies the original CSV record including its header, rather than the physical file line when quoted text contains newlines.

## How the analysis works

| Stage | Method | Interpretation |
| --- | --- | --- |
| Sentiment | VADER lexicon and language rules | Compound score between −1 and +1; not a probability |
| Labels | Default thresholds: ≥0.05 positive, ≤−0.05 negative | Values between the boundaries are neutral |
| Text features | English stopword removal and TF-IDF over words and two-word phrases | Weights terms according to their distribution in this batch |
| Themes | NMF with a fixed random seed | Unsupervised patterns, labelled by their strongest keywords |
| Review assignment | Largest NMF component weight | One primary theme per review; not a confidence estimate |
| Priority table | Negative review count per theme | A triage aid, not proof of severity or root cause |

The number of themes is capped by the available rows and features. Very small datasets or empty vocabularies produce **Unassigned** themes while sentiment still runs. Theme IDs are local to an analysis; do not compare their numeric IDs across uploads. Themes may overlap or be hard to interpret.

**What is AI here?** NMF is unsupervised machine learning that fits patterns to the uploaded corpus. VADER is rule-based NLP, not a trained neural classifier. This is a classical NLP analytics project; it does not use an LLM or generate summaries. The briefing is calculated from counts using a fixed template.

## Validation and evaluation

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/evaluate.py
```

The evaluation command writes `docs/evaluation_results.json` with accuracy, per-class precision/recall/F1, a confusion matrix and misclassified examples. Its 24 manually authored English examples include sarcasm, negation, slang and mixed sentiment. The examples were authored for illustration, not sampled independently. No model training or threshold tuning is performed on them. Scores on this set **do not establish real-world accuracy**.

Tests cover input limits, data alignment after cleaning, sentiment/negation examples, repeatable topic fitting, empty vocabulary, spreadsheet formula escaping and Streamlit interactions. GitHub Actions is configured to run tests and evaluation on pushes and pull requests. A configured workflow is not evidence of a passing run; check the Actions tab after uploading.

See [docs/VALIDATION.md](docs/VALIDATION.md) for the delivery environment's actual validation status and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for model limits.

## Put this project on GitHub

1. Sign in to GitHub and create a new repository called **feedback-lens**. Leave automatic README, license and `.gitignore` creation unchecked because this project already includes those files.
2. Extract the project ZIP and open PowerShell inside the folder containing `app.py`.
3. Replace `YOUR_USERNAME` below with your GitHub username and run:

```powershell
git init -b main
git add .
git commit -m "Build Feedback Lens NLP analytics dashboard"
git remote add origin https://github.com/YOUR_USERNAME/feedback-lens.git
git push -u origin main
```

Git may open a browser for authentication. If it asks for author identity, configure `git config user.name "Your Name"` and `git config user.email "YOUR_GITHUB_EMAIL"` in this repository, then repeat the commit and push. Do not upload `.venv`, private feedback or credentials.

Suggested repository description: **Customer feedback analytics with VADER sentiment, TF-IDF/NMF topic discovery and an interactive Streamlit dashboard.**

Suggested topics: `python`, `nlp`, `sentiment-analysis`, `topic-modeling`, `streamlit`, `data-analytics`, `portfolio-project`.

## Publish a live demo

After pushing the repository, use [Streamlit Community Cloud](https://share.streamlit.io/) to create an app from the repository with `app.py` as its entry point. Select Python 3.12 where available. Keep the sample data synthetic and use anonymised uploads. Add the deployed URL to the repository's About section and this README after deployment succeeds. Hosting availability and account terms depend on the service.

GitHub stores this Python app. GitHub Pages cannot execute the Python backend.

## Make it your own before featuring it

- Read the engine and explain why a compound score differs from confidence.
- Run the tests and evaluation; inspect the actual errors rather than reporting only accuracy.
- Collect a permitted, anonymised feedback dataset and manually label a separate evaluation sample. Preserve its source and license.
- Measure sentiment performance on that sample, including Bahasa Malaysia if that is your target audience.
- Review theme coherence and stability when changing the topic count.
- Add a real dashboard screenshot after launching the app, then include it in this README.
- Write a case study using actual findings and avoid inventing business improvements.

Possible portfolio wording after you have run and understood the project:

> Built a Python customer feedback dashboard using VADER sentiment analysis and TF-IDF/NMF topic discovery, with CSV validation, interactive filtering and export for further analysis.

## Project layout

```text
app.py                     Streamlit dashboard
feedback_lens/engine.py    Validation, NLP, topic fitting and export
data/sample_feedback.csv   Synthetic demo data
data/evaluation.csv        Authored illustrative sentiment examples
scripts/evaluate.py        Evaluation report generation
tests/                     Engine and dashboard tests
docs/                      Model card and validation notes
.github/workflows/         Continuous integration
```

## References

- [VADER source and scoring documentation](https://github.com/cjhutto/vaderSentiment)
- [scikit-learn NMF topic extraction example](https://scikit-learn.org/stable/auto_examples/applications/plot_topics_extraction_with_nmf_lda.html)
- [Streamlit documentation](https://docs.streamlit.io/)

Original project source and synthetic data are provided under the MIT license. Third-party dependencies retain their own licenses.
#   f e e d b a c k - l e n s  
 