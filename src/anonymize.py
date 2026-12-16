"""Step 1b: anonymize the processed dataset before training.

Replaces every app and institution name with a neutral code (App A, App B, ...) and masks
campus, app and city names inside the review text, then preprocesses the masked text again.

Inputs (both live OUTSIDE the repository, because they contain the real names)
  ../private/app_code_map.csv   columns: code, real_app_name, ...
  ../private/mask_terms.csv     columns: pattern (regex, case-insensitive, whole word),
                                placeholder, only_app (apply only to reviews of that app)
  data/processed/lms_reviews_named.csv   output of prepare_data.py

Output
  data/processed/lms_reviews.csv   same rows and review_ids, with app_code instead of names

Run:  python src/anonymize.py   (set SENTIMENTLAB_PRIVATE to use another private folder)
"""
import os
import re
from pathlib import Path

import pandas as pd

from preprocess import preprocess

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path(os.environ.get("SENTIMENTLAB_PRIVATE", ROOT.parent / "private"))
SRC = ROOT / "data" / "processed" / "lms_reviews_named.csv"
OUT = ROOT / "data" / "processed" / "lms_reviews.csv"
KEEP = ["review_id", "app_code", "review_date", "star_rating", "review_body", "text_clean",
        "star_label", "in_gold"]


def compile_terms(terms: pd.DataFrame):
    out = []
    for row in terms.fillna("").itertuples(index=False):
        rx = re.compile(rf"(?<![a-z])(?:{row.pattern})(?![a-z])", re.IGNORECASE)
        out.append((row.pattern, rx, row.placeholder, row.only_app))
    return out


def mask(text: str, app: str, terms, counts: dict) -> str:
    for pattern, rx, placeholder, only_app in terms:
        if only_app and only_app != app:
            continue
        text, n = rx.subn(f" {placeholder} ", text)
        counts[pattern] = counts.get(pattern, 0) + n
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def main() -> None:
    codes = pd.read_csv(PRIVATE / "app_code_map.csv")
    terms = compile_terms(pd.read_csv(PRIVATE / "mask_terms.csv"))
    df = pd.read_csv(SRC)

    code_of = dict(zip(codes["real_app_name"], codes["code"], strict=True))
    missing = set(df["app_name"]) - set(code_of)
    if missing:
        raise SystemExit(f"{len(missing)} apps have no code in app_code_map.csv")
    df["app_code"] = df["app_name"].map(code_of)

    counts: dict = {}
    df["review_body"] = [mask(str(t), a, terms, counts)
                         for t, a in zip(df["review_body"], df["app_name"], strict=True)]
    print("Re-preprocessing the masked text...")
    df["text_clean"] = df["review_body"].map(preprocess).fillna("")
    # Second pass on the preprocessed text: catches names that only appear after cleaning and
    # stemming, e.g. a name typed with repeated letters, or a phrase whose stems form a name.
    df["text_clean"] = [mask(t, a, terms, counts) for t, a in zip(df["text_clean"], df["app_name"], strict=True)]

    df[KEEP].to_csv(OUT, index=False)
    print(f"Wrote {len(df)} rows to {OUT.relative_to(ROOT)}")
    print(f"Masked mentions: {sum(counts.values())} in total "
          f"(per pattern counts written to {PRIVATE.name}/mask_counts.csv)")
    pd.Series(counts, name="replacements").rename_axis("pattern").to_csv(PRIVATE / "mask_counts.csv")


if __name__ == "__main__":
    main()
