# SentimentLab

Three-class sentiment classifier (negative, neutral, positive) for Indonesian reviews of university
learning-management and student-portal apps, served as a Streamlit web app.

[![Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://sentimentlab.streamlit.app/)
[![CI](https://github.com/WebDesigner019/sentimentlab-indonesian-lms-reviews/actions/workflows/ci.yml/badge.svg)](https://github.com/WebDesigner019/sentimentlab-indonesian-lms-reviews/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live demo:** [sentimentlab.streamlit.app](https://sentimentlab.streamlit.app/)
(free hosting: if the app has been idle, the first load can take about 30 seconds).

![Overview page](docs/images/overview.png)

## What it does

* Cleans and normalizes informal Indonesian review text (slang, typos, repeated letters) and shows
  every preprocessing step for any review you type.
* Classifies a single review or a whole CSV/XLSX file with Multinomial Naive Bayes or Linear SVM
  on TF-IDF features, and lets you download the results.
* Summarizes 3,104 Google Play reviews from 23 apps with statistics pooled across all apps.

## Pipeline

```
Google Play reviews (23 apps, 3,104 after deduplication)
  │
  ├─ prepare_data.py    filter Indonesian-university apps, deduplicate, star label, hold out 400 test reviews
  ├─ anonymize.py       app names → codes, campus/app/city names in the text → placeholder
  ├─ preprocess.py      case folding → cleaning → tokenization → slang normalization
  │                     → stopword removal (negations kept) → Sastrawi stemming
  ├─ train.py           TF-IDF (1-2 grams) + MultinomialNB / LinearSVC, GridSearchCV (5-fold, macro-F1)
  ├─ build_app_data.py  statistics pooled across apps for the web app (no review text)
  └─ app/app.py         Streamlit app: explore, classify one review or a file
```

## Preprocessing

| Step | What it does |
|---|---|
| Case folding | lowercase everything |
| Cleaning | remove URLs, mentions, hashtags, emoji, digits and punctuation; squeeze repeated letters (`bagusss` → `bagus`) |
| Tokenization | whitespace split |
| Normalization | 140-entry slang dictionary (`gk` → `tidak`, `lemot` → `lambat`, `absen` → `presensi`), common English words mapped to Indonesian |
| Stopword removal | Sastrawi stopword list plus app-specific fillers; negation and intensity words (`tidak`, `belum`, `kurang`, `sangat`, ...) are kept because they flip or scale sentiment |
| Stemming | Sastrawi (Nazief-Adriani), cached per word |

Example: `Aplikasinya sering error pas mau absen, tolong diperbaiki dong` →
`sering error pas mau presensi tolong baik`.

## Features and models

* **Features:** `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)`, fitted inside the
  pipeline so IDF is learned only from the training folds.
* **Candidates:** `MultinomialNB` with learned and with uniform priors; `LinearSVC` with and without
  `class_weight="balanced"`.
* **Tuning:** `GridSearchCV` with `StratifiedKFold(5, shuffle=True, random_state=42)`, scoring
  `f1_macro`; α ∈ {0.05, 0.1, 0.3, 0.5, 1.0} for NB, C ∈ {0.05, 0.1, 0.3, 1.0, 3.0} for SVM.
* **Shipped models** (best cross-validated configuration of each family):

| File | Estimator | Hyperparameters |
|---|---|---|
| `models/nb.joblib` | `MultinomialNB(fit_prior=False)` | α = 0.1 |
| `models/svm.joblib` | `LinearSVC(class_weight="balanced")` | C = 0.3 |

Versions and SHA-256 checksums are in [`models/model_info.json`](models/model_info.json); see also the
[model card](MODEL_CARD.md). Evaluation results are withheld until the accompanying paper is published.

## Web app

| Page | What it does |
|---|---|
| Overview | sentiment split, reviews per year and most frequent words, pooled across all apps; switch between model predictions and star labels |
| Try a review | type a review, get the label with class probabilities (NB) or relative scores (SVM), and see all six preprocessing steps |
| Classify a file | upload a CSV or XLSX, pick the text column, classify every row and download the result |
| About | method, dataset summary and model settings |

![Try a review page](docs/images/try_review.png)

## Run locally

Requires Python 3.13.

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

Start it from the repository root so the theme in `.streamlit/config.toml` is picked up. The app opens
at http://localhost:8501.

Run the checks:

```bash
pip install pytest ruff
ruff check .
pytest
```

## Retraining

The raw reviews are not included, so the pipeline scripts cannot be run from a fresh clone. With the
data in place the order is `prepare_data.py` → `anonymize.py` → `train.py` → `build_app_data.py`.
The saved models only load with the scikit-learn version pinned in `requirements.txt`.

## Project structure

```
├── app/
│   ├── app.py               Streamlit app (4 pages)
│   ├── style.css            custom styling
│   ├── assets/              logo
│   └── data/                pooled counts and words, dataset facts, 20 sample reviews written for the demo
├── src/
│   ├── preprocess.py        6-step preprocessing, exposed step by step for the app
│   ├── slang.py             slang / informal word dictionary
│   ├── prepare_data.py      build the dataset and the test labeling sheet
│   ├── anonymize.py         replace app names with codes, mask names in the text
│   ├── train.py             tune, evaluate and save the models
│   └── build_app_data.py    pooled statistics for the app
├── models/                  nb.joblib, svm.joblib, model_info.json
├── tests/                   pytest: preprocessing, models, privacy guards
├── docs/images/             screenshots
├── .github/workflows/ci.yml ruff + pytest on Python 3.13
├── .devcontainer/           GitHub Codespaces setup (Python 3.13)
├── .streamlit/config.toml   theme
├── MODEL_CARD.md
├── CITATION.cff
├── LICENSE
├── pyproject.toml           ruff and pytest settings
└── requirements.txt         pinned versions
```

## Data and labels

* The data are public Google Play reviews. They are not redistributed in this repository.
* The apps are anonymized and only statistics pooled across all apps are published. The model files
  contain a vocabulary of words and word pairs derived from the training reviews.
* Training labels come from star ratings. The 400 test labels were suggested by an AI assistant from
  the text alone and reviewed by one person.

## Known limitations

* The neutral class is small and hard to separate, so neutral reviews are often misclassified.
* Bag-of-words features ignore word order, context and sarcasm.
* Sastrawi stemming can merge words with different meanings (`diperbaiki`, "to be fixed", becomes
  `baik`, "good").

## Credits and license

Built by Muhammad Mansur Adam.

The code is released under the [MIT License](LICENSE). The trained models and the aggregate files in
`app/data/` are provided for research and demonstration use. Review content belongs to the reviewers.

## Acknowledgements

Thanks to Kurniawati, Juni Marta and Hosilawati, who worked with me on the original course project.
