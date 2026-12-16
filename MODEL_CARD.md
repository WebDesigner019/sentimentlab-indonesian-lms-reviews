# Model card: SentimentLab

## Models

| | Naive Bayes | Linear SVM |
|---|---|---|
| File | `models/nb.joblib` | `models/svm.joblib` |
| Estimator | `MultinomialNB(fit_prior=False)` | `LinearSVC(class_weight='balanced', random_state=42)` |
| Hyperparameters | alpha = 0.1 | C = 0.3 |
| Vocabulary | 3,947 terms | 3,947 terms |
| SHA-256 | `ccbaaa40406d5317c00fadebda553296aed1bb3773a0ece4d5648fe913e580d1` | `d0ee1500969069b119ba6d041c0cd16d9a47e1a9ef40bb01d981e883ba6f42a3` |

Both are scikit-learn `Pipeline` objects: `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)`
followed by the classifier, saved with joblib under scikit-learn 1.10.0 and Python
3.13. They only load with that scikit-learn version. Input is text that has already been
through `src/preprocess.py`; output is one of `negative`, `neutral`, `positive`. The SVM gives decision
scores, not probabilities. Joblib files can run code when loaded, so load them only from this repository.

## Training data

* Public Google Play reviews of 23 Indonesian university learning-management and student-portal apps,
  2017 to 2026: 3,104 reviews after filtering and deduplication. The reviews are not redistributed.
* App and campus names were replaced by codes and placeholders before training. Only statistics pooled
  across all apps are published (`app/data/`).
* Training set: 2,704 reviews labeled by star rating (1-2 negative, 3 neutral, 4-5 positive):
  1,165 negative, 244 neutral, 1,295 positive.
* Tuning: GridSearchCV, stratified 5-fold cross-validation, macro-F1; the best configuration of each
  family was kept.

## Evaluation

400 reviews (80 per star rating) were held out before training. Their labels were suggested by an AI
assistant reading only the text, with the star rating hidden, and reviewed by one person, who kept every
suggestion. No inter-annotator agreement was measured. Test results are withheld until the accompanying
paper is published.

## Intended use

* Demonstrating and teaching an Indonesian text-classification pipeline.
* Exploring aggregate sentiment in reviews of university apps.

## Out of scope

* Decisions about individual people, such as students, staff or reviewers.
* Ranking, comparing or judging specific universities or apps.
* Text outside the domain: other languages, other kinds of apps, long documents.

## Limitations

* The neutral class is small and often misclassified.
* Bag-of-words features ignore word order, context and sarcasm.
* Sastrawi stemming can merge words with different meanings (`diperbaiki` becomes `baik`).
* Star ratings are noisy training labels; many 3-star reviews are complaints.
* Regional languages and code-mixing are poorly covered by the slang dictionary.
