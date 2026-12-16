"""Step 3: build the small, pooled files the web app reads.

The deployed app never loads review text and never shows statistics per app. It reads:
  app/data/pooled_counts.csv   reviews per (source, period, sentiment), pooled across all apps
  app/data/pooled_words.csv    most frequent preprocessed words per (source, sentiment), pooled
  app/data/dataset_facts.json  totals for the About page
`source` is "star" (label from the star rating) or the model family ("nb", "svm").

Privacy rules applied here:
  * no app column in any published file;
  * years are merged until every published count is at least MIN_CELL;
  * a word is published only if it appears in at least MIN_WORD_REVIEWS reviews.

Run after train.py:  python src/build_app_data.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "lms_reviews.csv"
OUT = ROOT / "app" / "data"
LABELS = ["negative", "neutral", "positive"]
SOURCES = ["star", "nb", "svm"]
MIN_CELL = 11
MIN_WORD_REVIEWS = 10
WORDS_PER_GROUP = 50


def year_periods(table: pd.DataFrame, min_cell: int = MIN_CELL) -> dict[int, str]:
    """Merge consecutive years so every (source, sentiment) count in a period is >= min_cell.

    `table` has one row per year and one column per (source, sentiment). Small years are
    merged forward from the start; a small last group is merged into the one before it.
    """
    groups, current = [], []
    for year in table.index:
        current.append(year)
        if table.loc[current].sum().min() >= min_cell:
            groups.append(current)
            current = []
    if current:
        if groups:
            groups[-1] += current
        else:
            groups.append(current)
    label = lambda g: str(g[0]) if len(g) == 1 else f"{g[0]}-{g[-1]}"
    return {year: label(g) for g in groups for year in g}


def main() -> None:
    df = pd.read_csv(DATA, parse_dates=["review_date"])
    df["text_clean"] = df["text_clean"].fillna("")
    df["year"] = df["review_date"].dt.year
    sentiment = {"star": df["star_label"]}
    for fam in ["nb", "svm"]:
        pipe = joblib.load(ROOT / "models" / f"{fam}.joblib")["pipeline"]
        sentiment[fam] = pd.Series(pipe.predict(df["text_clean"]), index=df.index)

    long = pd.concat([df[["review_id", "year", "text_clean"]].assign(source=s, sentiment=sentiment[s])
                      for s in SOURCES])
    by_year = (long.groupby(["year", "source", "sentiment"]).size()
               .unstack(["source", "sentiment"]).reindex(columns=pd.MultiIndex.from_product([SOURCES, LABELS]))
               .fillna(0).sort_index())
    periods = year_periods(by_year)
    long["period"] = long["year"].map(periods)
    counts = long.groupby(["source", "period", "sentiment"]).size().reset_index(name="reviews")
    assert counts["reviews"].min() >= MIN_CELL, "a published count is below MIN_CELL"

    tok = (long.assign(word=long["text_clean"].str.split()).explode("word")
           .dropna(subset=["word"]).drop_duplicates(["source", "review_id", "word"]))
    doc_freq = tok[tok["source"] == "star"].groupby("word")["review_id"].nunique()
    common = set(doc_freq[doc_freq >= MIN_WORD_REVIEWS].index)
    words = (long.assign(word=long["text_clean"].str.split()).explode("word").dropna(subset=["word"]))
    words = words[words["word"].isin(common)]
    words = words.groupby(["source", "sentiment", "word"]).size().reset_index(name="count")
    words = (words.sort_values(["source", "sentiment", "count", "word"], ascending=[True, True, False, True])
             .groupby(["source", "sentiment"]).head(WORDS_PER_GROUP))

    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / "pooled_counts.csv", index=False)
    words.to_csv(OUT / "pooled_words.csv", index=False)
    facts = {"reviews": int(len(df)), "apps": int(df["app_code"].nunique()),
             "first_year": int(df["year"].min()), "last_year": int(df["year"].max()),
             "test_reviews": int(df["in_gold"].sum()),
             "average_rating": round(float(df["star_rating"].mean()), 2)}
    (OUT / "dataset_facts.json").write_text(json.dumps(facts, indent=2) + "\n")
    print("Periods:", sorted(set(periods.values())))
    print("Wrote app/data/pooled_counts.csv, pooled_words.csv, dataset_facts.json", facts)


if __name__ == "__main__":
    main()
