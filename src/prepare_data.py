"""Step 1: build the processed dataset and the gold-test labeling sheet.

Outputs
  data/processed/lms_reviews_named.csv  every usable Indonesian review, preprocessed,
                                        with a star-based label and an `in_gold` flag
  labeling/gold_labeling_sheet.xlsx     ~400 reviews for the team to hand-label
                                        (star rating hidden to avoid bias)

Run:  python src/prepare_data.py   (then python src/anonymize.py)
"""
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

from preprocess import case_fold, clean, preprocess

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "Combined LMS App Review.xlsx"
OUT = ROOT / "data" / "processed" / "lms_reviews_named.csv"  # real app names: stays local
SHEET = ROOT / "labeling" / "gold_labeling_sheet.xlsx"
GOLD_PER_STAR = 80  # 5 stars x 80 = 400 reviews
SEED = 42


def star_to_label(star: int) -> str:
    return "negative" if star <= 2 else ("neutral" if star == 3 else "positive")


def main() -> None:
    df = pd.read_excel(RAW, sheet_name="Combined_Reviews")
    n_all = len(df)
    df = df[df["app_scope_flag"] == "Indonesian app"].copy()
    n_id = len(df)

    df["review_date"] = pd.to_datetime(df["review_created_at"], unit="D", origin="1899-12-30").dt.date
    df["dedupe_key"] = df["review_body"].map(lambda t: clean(case_fold(t)))
    df = df[df["dedupe_key"].str.len() > 0]
    df = df.drop_duplicates("dedupe_key", keep="first")
    n_dedup = len(df)

    print("Preprocessing (stemming takes ~1 min the first time)...")
    df["text_clean"] = df["review_body"].map(preprocess)
    df = df[df["text_clean"].str.len() > 0].copy()
    df["star_label"] = df["star_rating"].map(star_to_label)

    df = df.reset_index(drop=True)
    df.insert(0, "review_id", [f"R{i:05d}" for i in range(1, len(df) + 1)])

    gold = (
        df.groupby("star_rating", group_keys=False)
        .apply(lambda g: g.sample(min(GOLD_PER_STAR, len(g)), random_state=SEED))
        .sample(frac=1, random_state=SEED)  # shuffle so stars are not grouped
    )
    df["in_gold"] = df["review_id"].isin(gold["review_id"])

    cols = ["review_id", "institution_name", "app_name", "package_id", "review_date",
            "star_rating", "thumbs_up_count", "app_version", "review_body",
            "text_clean", "star_label", "in_gold"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUT, index=False)

    write_labeling_sheet(gold)

    print(f"Rows in workbook:            {n_all}")
    print(f"Indonesian-app reviews:      {n_id}")
    print(f"After dedupe / empty filter: {len(df)} (dedupe removed {n_id - n_dedup})")
    print("Star-label distribution:", df["star_label"].value_counts().to_dict())
    print(f"Gold set: {df['in_gold'].sum()} reviews -> {SHEET.relative_to(ROOT)}")
    print(f"Training pool: {(~df['in_gold']).sum()} reviews")


def write_labeling_sheet(gold: pd.DataFrame) -> None:
    sheet_df = pd.DataFrame({
        "review_id": gold["review_id"],
        "app_name": gold["app_name"],
        "review_text": gold["review_body"],
        "annotator_1": "",
        "annotator_2": "",
        "final_label": "",
        "notes": "",
    })
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    guide = pd.DataFrame({"Labeling guidelines": GUIDELINES})
    with pd.ExcelWriter(SHEET, engine="openpyxl") as xw:
        sheet_df.to_excel(xw, sheet_name="Label", index=False)
        guide.to_excel(xw, sheet_name="Guidelines", index=False)

    wb = load_workbook(SHEET)
    ws = wb["Label"]
    widths = {"A": 11, "B": 24, "C": 90, "D": 14, "E": 14, "F": 14, "G": 30}
    for col, w in widths.items():
        ws.column_dimensions[col].width = w
    head_fill = PatternFill("solid", fgColor="DDE7F3")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
    for row in ws.iter_rows(min_row=2):
        row[2].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "D2"
    dv = DataValidation(type="list", formula1='"positive,neutral,negative"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"D2:F{ws.max_row}")
    wb["Guidelines"].column_dimensions["A"].width = 120
    for row in wb["Guidelines"].iter_rows(min_row=2):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(SHEET)


GUIDELINES = [
    "Goal: label the SENTIMENT the reviewer expresses about the app. Judge the text only; the star rating is hidden on purpose.",
    "positive: praise, satisfaction, or the app helps them (e.g. 'Sangat membantu', 'Mantap', 'Mudah digunakan').",
    "negative: complaints, errors, frustration, the app fails them (e.g. 'Sering error', 'Tidak bisa login', 'Lemot banget').",
    "neutral: no clear opinion: questions, plain suggestions or feature requests without complaint, factual statements, or praise and complaint that balance out (e.g. 'Tolong tambahkan dark mode', 'Bagaimana cara ganti password?').",
    "Mixed reviews: pick the sentiment that dominates. If a review praises the app but the main point is a serious complaint, label negative.",
    "Polite requests that describe a problem ('Tolong diperbaiki, tidak bisa absen') are negative, because a problem is reported.",
    "Sarcasm: label the intended meaning ('Mantap, error terus' = negative).",
    "Process: two people label every row independently in annotator_1 and annotator_2. Discuss rows where they disagree and write the agreed answer in final_label. If they agree, copy it to final_label.",
    "Keep the review_id column unchanged. Do not sort or delete rows. Save as .xlsx in the same place.",
    "When finished, run: python src/train.py  (it detects final_label automatically and reports Cohen's kappa between annotators).",
]


if __name__ == "__main__":
    main()
