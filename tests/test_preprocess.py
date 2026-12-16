from preprocess import (
    case_fold,
    clean,
    normalize,
    preprocess,
    preprocess_steps,
    remove_stopwords,
    stem,
    tokenize,
)
from slang import SLANG_DICT


def test_case_fold():
    assert case_fold("Aplikasi BAGUS") == "aplikasi bagus"


def test_clean_removes_links_mentions_digits_and_emoji():
    text = "cek https://contoh.id @admin #ulasan 123 mantap 👍!!"
    assert clean(text) == "cek mantap"


def test_clean_squeezes_repeated_letters():
    assert clean("bagusss bangettt") == "bagus banget"


def test_clean_reduplication_marker():
    assert clean("buru2 login") == "buru login"


def test_tokenize():
    assert tokenize("sering error pas login") == ["sering", "error", "pas", "login"]


def test_slang_dictionary_entries():
    assert SLANG_DICT["gk"] == "tidak"
    assert SLANG_DICT["lemot"] == "lambat"
    assert SLANG_DICT["absen"] == "presensi"


def test_normalize_expands_multiword_replacements():
    assert normalize(["gabisa", "login"]) == ["tidak", "bisa", "login"]


def test_stopwords_keep_negation():
    assert remove_stopwords(["aplikasi", "tidak", "bisa", "dong", "login"]) == ["tidak", "bisa", "login"]


def test_stem():
    assert stem(["diperbaiki", "membantu"]) == ["baik", "bantu"]


def test_full_pipeline_example():
    text = "Aplikasinya sering error pas mau absen, tolong diperbaiki dong"
    steps = preprocess_steps(text)
    assert steps["tokenization"][0] == "aplikasinya"
    assert "presensi" in steps["normalization"]
    assert steps["final"] == "sering error pas mau presensi tolong baik"
    assert preprocess(text) == steps["final"]


def test_empty_input():
    assert preprocess("") == ""
    assert preprocess("😀 123 !!!") == ""
