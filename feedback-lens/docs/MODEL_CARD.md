# Model and data card

## Intended use

Exploratory analysis of English customer feedback by a human analyst. Use the dashboard to identify examples to investigate; validate themes and labels before making decisions.

## Components

VADER 3.3.2 supplies a lexicon and sentiment rules; this project does not train or fine-tune it. Positive compound scores of at least 0.05 are labelled positive, scores of at most −0.05 negative, and the remainder neutral. The UI supports a larger symmetric threshold. This changes labels and should be documented in any case study.

TF-IDF uses unigrams and bigrams, English stopwords and at most 3,000 features. NMF learns 2–8 requested patterns (capped by available rows and features), with `random_state=42`, `init='nndsvda'` and 500 maximum iterations. No hand-coded business category mapping is used. Largest-weight assignment simplifies reviews that may cover multiple subjects. No labelled accuracy metric is supplied for topic quality; inspect keywords and representative reviews and evaluate stability on your own dataset.

## Data provenance

The 48 sample records and 24 evaluation records were manually authored for this project with AI assistance. They do not represent real customers, ratings or incidents. The sample spans delivery, support, payment, app use and product quality; one row is intentionally blank. Evaluation examples are synthetic and selectively chosen, with no independent sampling. They cannot support population-level performance claims. The mixed-sentiment example has a subjective negative label.

## Known limitations

VADER can misread sarcasm, slang, implicit complaints and domain-specific meanings. Neutral may mean no recognised emotional terms, even when a complaint describes a serious failure. It can misclassify Bahasa Malaysia and code-switched reviews; the app does not detect language. A high score magnitude is not calibrated confidence. Consider a human-labelled evaluation dataset before changing the model or threshold.

Themes describe patterns in word use, not verified causes. The same word can appear in several themes. Small or repetitive batches can yield weak, unstable or empty patterns. Theme IDs may change across batches and cannot be tracked as stable business categories.

## Privacy and deployment

The app does not write uploaded reviews to disk or send them to a model service. They are processed in server memory; a hosted deployment receives the uploads on its host. Infrastructure-level logging and retention depend on hosting configuration. Do not infer secure deletion from session termination. Use anonymised, permitted data, especially on public deployments. The app has no authentication or multi-tenant access controls.

## Evaluation status

No real-world accuracy result is claimed. Run `python scripts/evaluate.py` for the illustrative report. A meaningful extension is a separately labelled evaluation set from the intended domain, with per-class F1, error analysis and topic reviews by a human analyst. Report dataset size, provenance, language, label agreement and threshold alongside metrics.
