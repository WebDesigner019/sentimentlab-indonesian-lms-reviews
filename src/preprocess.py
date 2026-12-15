"""Indonesian text preprocessing for SentimentLab.

Pipeline (each step is exposed so the app can show it):
  1. case folding
  2. cleaning (URLs, mentions, hashtags, emoji, numbers, punctuation, repeated letters)
  3. tokenization
  4. slang / informal word normalization
  5. stopword removal (negation words are KEPT because they flip sentiment)
  6. stemming (Sastrawi)
"""
from __future__ import annotations

import re
from functools import lru_cache

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

from slang import SLANG_DICT

# Words that carry sentiment polarity or negation. Sastrawi's stopword list
# contains several of these, so we take them back out of the stopword set.
KEEP_WORDS = {
    "tidak", "tak", "bukan", "belum", "jangan", "kurang", "tanpa", "gak", "nggak",
    "enggak", "baik", "lebih", "sangat", "paling", "cukup", "masih", "bisa",
    "mau", "harus", "tolong", "mohon", "susah", "mudah", "lama", "cepat",
}
EXTRA_STOPWORDS = {
    "nya", "sih", "deh", "dong", "kok", "kan", "lah", "pun", "ya", "yg", "aja",
    "nih", "tuh", "loh", "kak", "min", "admin", "aplikasi", "apk", "app",
}

_stemmer = StemmerFactory().create_stemmer()
STOPWORDS = (set(StopWordRemoverFactory().get_stop_words()) | EXTRA_STOPWORDS) - KEEP_WORDS

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_REPEAT = re.compile(r"(.)\1{2,}")  # "bagusss" -> "bagus"
_SPACES = re.compile(r"\s+")


def case_fold(text: str) -> str:
    return str(text).lower()


def clean(text: str) -> str:
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = _HASHTAG.sub(" ", text)
    text = text.replace("2", " ")  # "buru2" style reduplication marker
    text = _NON_ALPHA.sub(" ", text)  # drops emoji, digits, punctuation
    text = _REPEAT.sub(r"\1", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    return text.split()


def normalize(tokens: list[str]) -> list[str]:
    out: list[str] = []
    for t in tokens:
        out.extend(SLANG_DICT.get(t, t).split())
    return out


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


@lru_cache(maxsize=50_000)
def _stem_word(word: str) -> str:
    return _stemmer.stem(word)


def stem(tokens: list[str]) -> list[str]:
    return [_stem_word(t) for t in tokens]


def preprocess_steps(text: str, use_stemming: bool = True) -> dict:
    """Run every step and return the intermediate result of each one."""
    folded = case_fold(text)
    cleaned = clean(folded)
    tokens = tokenize(cleaned)
    normalized = normalize(tokens)
    no_stop = remove_stopwords(normalized)
    stemmed = stem(no_stop) if use_stemming else no_stop
    return {
        "original": str(text),
        "case_folding": folded,
        "cleaning": cleaned,
        "tokenization": tokens,
        "normalization": normalized,
        "stopword_removal": no_stop,
        "stemming": stemmed,
        "final": " ".join(stemmed),
    }


def preprocess(text: str, use_stemming: bool = True) -> str:
    return preprocess_steps(text, use_stemming)["final"]
