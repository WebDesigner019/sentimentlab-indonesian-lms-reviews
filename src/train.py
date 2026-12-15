"""Step 2: train and evaluate Multinomial Naive Bayes vs Linear SVM.

Training data: star-labeled reviews NOT in the gold set.
Test data:     the gold set (400 reviews).
  * If labeling/gold_labeling_sheet_prefilled.xlsx has >=90% rows checked = yes (or,
    failing that, labeling/gold_labeling_sheet.xlsx has >=90% final_label filled in),
    the gold set is scored against those text-based labels (the real evaluation).
  * Otherwise it falls back to star-based labels, so the pipeline still runs
    while the team is labeling.

Four configurations are compared, each tuned with 5-fold stratified CV on macro-F1:
  NB             MultinomialNB, learned class priors
  NB-balanced    MultinomialNB, uniform class priors
  SVM            LinearSVC
  SVM-balanced   LinearSVC, class_weight="balanced"

Outputs: models/nb.joblib, models/svm.joblib (the best variant of each family),
         reports/metrics.json, reports/misclassified.csv

Run:  python src/train.py
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lms_reviews.csv"
SHEETS = [ROOT / "labeling" / "gold_labeling_sheet_prefilled.xlsx",  # AI-suggested, reviewed by one person
          ROOT / "labeling" / "gold_labeling_sheet.xlsx"]            # fully manual
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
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


def load_gold_labels(df: pd.DataFrame):
    """Return (labels Series indexed by review_id, source string, annotation stats)."""
    gold = df[df["in_gold"]].set_index("review_id")
    norm = lambda s: s.astype(str).str.strip().str.lower().replace({"nan": ""})
    for path in SHEETS:
        if not path.exists():
            continue
        stats = {"sheet": path.name}
        sheet = pd.read_excel(path, sheet_name="Label").set_index("review_id")
        if "final_label" not in sheet.columns and "label" in sheet.columns:  # simplified checking sheet
            sheet = sheet.rename(columns={"label": "final_label"})
        final = norm(sheet["final_label"])
        usable = final.isin(LABELS)
        if "checked" in sheet.columns:
            usable &= norm(sheet["checked"]).isin(["yes", "y", "ya"])
            source = "AI-suggested, reviewed by one person (final_label)"
        else:
            source = "human (final_label)"
        filled = final[usable]
        if len(filled) < 0.9 * len(gold):
            print(f"{path.name}: {len(filled)}/{len(gold)} usable labels (need 90%).")
            continue
        if "annotator_1" in sheet.columns and "annotator_2" in sheet.columns:
            a1, a2 = norm(sheet["annotator_1"]), norm(sheet["annotator_2"])
            both = a1.isin(LABELS) & a2.isin(LABELS)
            if both.sum() > 0:
                stats["annotator_agreement"] = float((a1[both] == a2[both]).mean())
                stats["cohens_kappa"] = float(cohen_kappa_score(a1[both], a2[both]))
                stats["double_annotated"] = int(both.sum())
        if "suggested_label" in sheet.columns:
            sugg = norm(sheet["suggested_label"]).loc[filled.index]
            stats["suggestion_kept_by_human"] = float((sugg == filled).mean())
        star = gold.loc[filled.index, "star_label"]
        stats["star_vs_human_agreement"] = float((star == filled).mean())
        stats["star_vs_human_confusion"] = confusion_matrix(filled, star, labels=LABELS).tolist()
        return filled, source, stats
    print("Using star labels for the test set until a gold sheet is >=90% done.")
    return gold["star_label"], "star rating (proxy, text labels not available)", {}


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
    y_gold, gold_source, ann_stats = load_gold_labels(df)
    test = df.set_index("review_id").loc[y_gold.index]

    print(f"Train: {len(train)} {train['star_label'].value_counts().to_dict()}")
    print(f"Test (gold): {len(test)} labels from {gold_source} {y_gold.value_counts().to_dict()}")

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

    # Error analysis file for the report (focus: neutral).
    rows = []
    for name in best.values():
        pred = fitted[name][1]
        wrong = test.assign(true=y_gold.values, pred=pred)[lambda d: d["true"] != d["pred"]]
        rows.append(wrong.assign(model=name)[["model", "app_code", "star_rating", "review_body",
                                               "text_clean", "true", "pred"]])
    REPORTS.mkdir(exist_ok=True)
    pd.concat(rows).to_csv(REPORTS / "misclassified.csv")

    meta = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_size": int(len(train)),
        "train_distribution": train["star_label"].value_counts().to_dict(),
        "test_size": int(len(test)),
        "test_label_source": gold_source,
        "test_distribution": y_gold.value_counts().to_dict(),
        "annotation": ann_stats,
        "labels": LABELS,
        "selected": best,
        "results": results,
    }
    (REPORTS / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"Saved models {best} and reports/metrics.json")


if __name__ == "__main__":
    main()
