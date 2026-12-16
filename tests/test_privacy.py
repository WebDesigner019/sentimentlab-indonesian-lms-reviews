"""Guards against publishing per-app statistics, small cells or real names."""
import os
import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "app" / "data"
MIN_CELL = 11


def published_csvs():
    return sorted(p for p in DATA.glob("*.csv") if p.name != "sample_reviews.csv")


def test_there_are_published_files():
    assert {p.name for p in published_csvs()} >= {"pooled_counts.csv", "pooled_words.csv"}


@pytest.mark.parametrize("path", published_csvs(), ids=lambda p: p.name)
def test_no_app_column(path):
    cols = {c.lower() for c in pd.read_csv(path).columns}
    assert not cols & {"app_code", "app", "app_name", "institution", "institution_name", "package_id"}


@pytest.mark.parametrize("path", published_csvs(), ids=lambda p: p.name)
def test_no_count_below_min_cell(path):
    df = pd.read_csv(path)
    for col in ("reviews", "count"):
        if col in df.columns:
            assert df[col].min() >= MIN_CELL, f"{path.name}: {col} below {MIN_CELL}"


def test_no_private_files_in_repo():
    names = {p.name for p in ROOT.rglob("*") if ".git" not in p.parts}
    assert not names & {"app_code_map.csv", "mask_terms.csv", "mask_counts.csv"}


def tracked_text_files():
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")
    keep = (".py", ".md", ".csv", ".json", ".toml", ".txt", ".yml", ".cff", ".css", ".svg")
    return [ROOT / f for f in out.splitlines() if f.endswith(keep)]


@pytest.mark.skipif(not os.environ.get("SENTIMENTLAB_PRIVATE"),
                    reason="needs the private name lists (set SENTIMENTLAB_PRIVATE)")
def test_no_real_names_in_tracked_files():
    private = Path(os.environ["SENTIMENTLAB_PRIVATE"])
    terms = pd.read_csv(private / "mask_terms.csv")
    # Terms limited to one app's reviews are common words elsewhere (e.g. "six").
    patterns = terms.loc[terms["only_app"].isna(), "pattern"].tolist()
    rx = re.compile(r"(?<![a-z])(?:{})(?![a-z])".format("|".join(patterns)), re.IGNORECASE)
    hits = {}
    for f in tracked_text_files():
        text = f.read_text(encoding="utf-8", errors="ignore")
        text = re.sub(r"Plus[ +]J[a]karta[ +]Sans", "", text)  # font name, not a place
        found = rx.findall(text)
        if found:
            hits[str(f.relative_to(ROOT))] = sorted(set(found))[:5]
    assert not hits, hits
