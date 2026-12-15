"""Step 3: build the small aggregate files the web app reads.

The deployed app never loads review text. Its Overview page reads counts only:
  app/data/overview_counts.csv   reviews per (source, app_code, year, sentiment), with star sums
  app/data/overview_words.csv    the most frequent preprocessed words per (source, app_code, sentiment)
  app/data/dataset_facts.json    totals for the About page
`source` is "star" (label from the star rating) or the model family ("nb", "svm").

Run after train.py:  python src/build_app_data.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lms_reviews.csv"
OUT = ROOT / "app" / "data"
WORDS_PER_GROUP = 40


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["review_date"])
    df["text_clean"] = df["text_clean"].fillna("")
    df["year"] = df["review_date"].dt.year
    sources = {"star": df["star_label"]}
    for fam in ["nb", "svm"]:
        pipe = joblib.load(ROOT / "models" / f"{fam}.joblib")["pipeline"]
        sources[fam] = pd.Series(pipe.predict(df["text_clean"]), index=df.index)

    counts, words = [], []
    for src, sent in sources.items():
        d = df.assign(source=src, sentiment=sent)
        counts.append(d.groupby(["source", "app_code", "year", "sentiment"])
                      .agg(reviews=("review_id", "size"), star_sum=("star_rating", "sum")).reset_index())
        tok = d.assign(word=d["text_clean"].str.split()).explode("word").dropna(subset=["word"])
        w = tok.groupby(["source", "app_code", "sentiment", "word"]).size().reset_index(name="count")
        w = (w.sort_values("count", ascending=False)
             .groupby(["source", "app_code", "sentiment"]).head(WORDS_PER_GROUP))
        words.append(w)

    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(counts).to_csv(OUT / "overview_counts.csv", index=False)
    pd.concat(words).sort_values(["source", "app_code", "sentiment", "count"],
                                 ascending=[True, True, True, False]).to_csv(OUT / "overview_words.csv", index=False)
    facts = {"reviews": int(len(df)), "apps": int(df["app_code"].nunique()),
             "first_year": int(df["year"].min()), "last_year": int(df["year"].max()),
             "test_reviews": int(df["in_gold"].sum()), "average_rating": round(float(df["star_rating"].mean()), 2)}
    (OUT / "dataset_facts.json").write_text(json.dumps(facts, indent=2))
    print("Wrote app/data/overview_counts.csv, overview_words.csv, dataset_facts.json", facts)


if __name__ == "__main__":
    main()
