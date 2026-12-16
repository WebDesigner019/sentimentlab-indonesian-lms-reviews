"""Step 2: train and evaluate Multinomial Naive Bayes vs Linear SVM.

Training data: star-labeled reviews NOT in the test set.
Test data:     400 held-out reviews labeled from their text (labeling/test_labels.xlsx,
               sheet "Label", columns review_id and label). If that file is missing, the
               star-based labels are used instead so the pipeline still runs.

Four configurations are compared, each tuned with 5-fold stratified CV on macro-F1:
  NB             MultinomialNB, learned class priors
  NB-balanced    MultinomialNB, uniform class priors
  SVM            LinearSVC
  SVM-balanced   LinearSVC, class_weight="balanced"

Outputs: models/nb.joblib, models/svm.joblib (the best variant of each family);
         full metrics and the misclassified test reviews in reports/private/ (not committed).

Run:  python src/train.py
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lms_reviews.csv"
TEST_LABELS = ROOT / "labeling" / "test_labels.xlsx"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports" / "private"
LABELS = ["negative", "neutral", "positive"]
SEED = 42


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)


CONFIGS = {
    "NB": (MultinomialNB(), {"clf__alpha": [0.05, 0.1, 0.3, 0.5, 1.0]}),
    "NB-balanced": (MultinomialNB(fit_prior=False), {"clf__alpha": [0.05, 0.1, 0.3, 0.5, 1.0]}),
    "SVM": (LinearSVC(random_state=SEED), {"clf__C": [0.05, 0.1, 0.3, 1.0, 3.0]}),
    "SVM-balanced": (LinearSVC(class_weight="balanced", random_state=SEED),
                     {"clf__C": [0.05, 0.1, 0.3, 1.0, 3.0]}),
}


def load_test_labels(df: pd.DataFrame):
    """Return (labels Series indexed by review_id, source string, label stats)."""
    test = df[df["in_gold"]].set_index("review_id")
    if not TEST_LABELS.exists():
        print(f"{TEST_LABELS.name} not found: using star labels for the test set.")
        return test["star_label"], "star rating (proxy)", {}
    sheet = pd.read_excel(TEST_LABELS, sheet_name="Label").set_index("review_id")
    labels = sheet["label"].astype(str).str.strip().str.lower()
    labels = labels[labels.isin(LABELS)]
    missing = len(test) - len(labels)
    if missing:
        print(f"{missing} test reviews have no valid label and are skipped.")
    star = test.loc[labels.index, "star_label"]
    stats = {"star_vs_text_label_agreement": float((star == labels).mean()),
             "star_vs_text_label_confusion": confusion_matrix(labels, star, labels=LABELS).tolist()}
    return labels, "text-based (AI-suggested, reviewed by one person)", stats


def top_features(pipe: Pipeline, n: int = 15) -> dict:
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    weights = clf.feature_log_prob_ if hasattr(clf, "feature_log_prob_") else clf.coef_
    out = {}
    for i, label in enumerate(clf.classes_):
        w = weights[i]
        if hasattr(clf, "feature_log_prob_"):  # NB: how much more likely than other classes
            w = w - np.delete(weights, i, axis=0).mean(axis=0)
        out[label] = names[np.argsort(w)[::-1][:n]].tolist()
    return out


def main() -> None:
    df = pd.read_csv(DATA)
    df["text_clean"] = df["text_clean"].fillna("")
    train = df[~df["in_gold"]]
    y_gold, gold_source, ann_stats = load_test_labels(df)
    test = df.set_index("review_id").loc[y_gold.index]

    print(f"Train: {len(train)} {train['star_label'].value_counts().to_dict()}")
    print(f"Test: {len(test)} labels from {gold_source} {y_gold.value_counts().to_dict()}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted = {}, {}
    for name, (clf, grid) in CONFIGS.items():
        pipe = Pipeline([("tfidf", tfidf()), ("clf", clf)])
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(train["text_clean"], train["star_label"])
        pred = gs.best_estimator_.predict(test["text_clean"])
        rep = classification_report(y_gold, pred, labels=LABELS, output_dict=True, zero_division=0)
        results[name] = {
            "best_params": gs.best_params_,
            "cv_macro_f1": round(float(gs.best_score_), 4),
            "test_accuracy": round(float(accuracy_score(y_gold, pred)), 4),
            "test_macro_f1": round(float(f1_score(y_gold, pred, average="macro")), 4),
            "per_class": {k: {m: round(float(v), 4) for m, v in rep[k].items()} for k in LABELS},
            "confusion_matrix": confusion_matrix(y_gold, pred, labels=LABELS).tolist(),
            "top_features": top_features(gs.best_estimator_),
        }
        fitted[name] = (gs.best_estimator_, pred)
        r = results[name]
        print(f"{name:13s} CV macro-F1 {r['cv_macro_f1']:.3f} | test acc {r['test_accuracy']:.3f} "
              f"macro-F1 {r['test_macro_f1']:.3f} | neutral F1 {r['per_class']['neutral']['f1-score']:.3f}")

    # Keep the best variant of each family for the app.
    MODELS.mkdir(exist_ok=True)
    best = {}
    for family, key in [("nb", "NB"), ("svm", "SVM")]:
        name = max([k for k in results if k.startswith(key)], key=lambda k: results[k]["cv_macro_f1"])
        joblib.dump({"pipeline": fitted[name][0], "name": name}, MODELS / f"{family}.joblib")
        best[family] = name

    # Misclassified test reviews, for error analysis.
    rows = []
    for name in best.values():
        pred = fitted[name][1]
        wrong = test.assign(true=y_gold.values, pred=pred)[lambda d: d["true"] != d["pred"]]
        rows.append(wrong.assign(model=name)[["model", "app_code", "star_rating", "review_body",
                                               "text_clean", "true", "pred"]])
    REPORTS.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(REPORTS / "misclassified.csv")

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_size": int(len(train)),
        "train_distribution": train["star_label"].value_counts().to_dict(),
        "test_size": int(len(test)),
        "test_label_source": gold_source,
        "test_distribution": y_gold.value_counts().to_dict(),
        "test_label_stats": ann_stats,
        "labels": LABELS,
        "selected": best,
        "results": results,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Saved models {best} and {REPORTS.relative_to(ROOT)}/metrics.json")


if __name__ == "__main__":
    main()
