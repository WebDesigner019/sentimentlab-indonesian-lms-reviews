"""SentimentLab: sentiment analysis of Indonesian university LMS / student portal reviews.

Run from the repository root:   streamlit run app/app.py
The theme lives in .streamlit/config.toml, the CSS in app/style.css.
The app reads only the trained models (models/) and statistics pooled across all apps (app/data/).
It never loads review text and shows nothing per app, so it is safe to deploy publicly.
"""
import html
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import SLANG_DICT, STOPWORDS, preprocess, preprocess_steps  # noqa: E402

LABELS = ["negative", "neutral", "positive"]
NAME = {"negative": "Negative", "neutral": "Neutral", "positive": "Positive"}
NAMES = [NAME[l] for l in LABELS]
COLORS = {"negative": "#E5484D", "neutral": "#8D96A8", "positive": "#2F7BDE"}
COLORS_BY_NAME = {NAME[k]: v for k, v in COLORS.items()}
TINTS = {"negative": "#FCE4E4", "neutral": "#ECEEF3", "positive": "#E0ECFB"}
MODEL_HELP = {
    "Naive Bayes": "Learns how often each word appears in each sentiment and gives a probability.",
    "Linear SVM": "Draws the widest possible boundary between sentiments; scores are relative.",
}
INK, LINE = "#1A1F36", "#E6E8F0"
MAX_CHARS = 1000
MAX_ROWS = 5000

st.set_page_config(page_title="SentimentLab", page_icon=str(APP / "assets" / "logo_icon.svg"),
                   layout="wide")
st.html(f"<style>{(APP / 'style.css').read_text(encoding='utf-8')}</style>")
st.logo(str(APP / "assets" / "logo.svg"), icon_image=str(APP / "assets" / "logo_icon.svg"),
        size="large")


# ---------------------------------------------------------------- data and models
@st.cache_resource(show_spinner="Loading models...")
def load_models():
    """({"Naive Bayes": (pipeline, config name), "Linear SVM": (...)}, error message or None).

    The models only load with the scikit-learn version that saved them; a different version
    is reported as an error instead of being used with a warning.
    """
    models = {}
    for fam, label in [("nb", "Naive Bayes"), ("svm", "Linear SVM")]:
        p = ROOT / "models" / f"{fam}.joblib"
        if not p.exists():
            continue
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                obj = joblib.load(p)
        except InconsistentVersionWarning as w:
            return {}, (f"{p.name} was saved with scikit-learn {w.original_sklearn_version}, but "
                        f"{w.current_sklearn_version} is installed. Install the versions in "
                        "requirements.txt (pip install -r requirements.txt).")
        models[label] = (obj["pipeline"], obj["name"])
    return models, None


DATA = APP / "data"


@st.cache_data(show_spinner=False)
def load_counts():
    return pd.read_csv(DATA / "pooled_counts.csv")


@st.cache_data(show_spinner=False)
def load_words():
    return pd.read_csv(DATA / "pooled_words.csv")


@st.cache_data(show_spinner=False)
def load_facts():
    return json.loads((DATA / "dataset_facts.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_model_info():
    return json.loads((ROOT / "models" / "model_info.json").read_text(encoding="utf-8"))


def scores(pipe, texts):
    """Class scores in [0,1]. NB: real probabilities. SVM: softmax of decision values."""
    clf = pipe.named_steps["clf"]
    if hasattr(clf, "predict_proba"):
        s = pipe.predict_proba(texts)
    else:
        d = pipe.decision_function(texts)
        e = np.exp(d - d.max(axis=1, keepdims=True))
        s = e / e.sum(axis=1, keepdims=True)
    return pd.DataFrame(s, columns=clf.classes_)[LABELS]


def predict_df(pipe, clean_texts):
    sc = scores(pipe, clean_texts)
    return sc.idxmax(axis=1).values, sc.max(axis=1).round(3).values


# ---------------------------------------------------------------- presentation helpers
def esc(x) -> str:
    return html.escape(str(x))


def page_head(title: str, sub: str) -> None:
    st.html(f"<div class='sl-page-head'><h1>{esc(title)}</h1><p>{esc(sub)}</p></div>")


def pill(label: str, big: bool = False) -> str:
    return (f"<span class='sl-pill{' big' if big else ''}' style='background:{COLORS[label]}'>"
            f"{NAME[label]}</span>")


def split_bar(labels: pd.Series, counted: bool = False) -> str:
    """Sentiment split bar from a Series of labels, or (counted=True) of counts indexed by label."""
    counts = (labels if counted else labels.value_counts()).reindex(LABELS, fill_value=0)
    total = max(int(counts.sum()), 1)
    bar, lab = [], []
    for k, n in counts.items():
        share = n / total * 100
        flex = f"flex:{max(share, 0.0001)} 1 0"
        bar.append(f"<span style='{flex};background:{COLORS[k]}' title='{NAME[k]} {share:.1f}%'></span>")
        lab.append(f"<div style='{flex}'><b>{share:.1f}%</b>{NAME[k]} ({n:,})</div>")
    return (f"<div class='sl-split'><div class='sl-split-bar' role='img' aria-label='Sentiment split'>"
            f"{''.join(bar)}</div><div class='sl-split-labels'>{''.join(lab)}</div></div>")


def conf_bars(sc: pd.Series) -> str:
    rows = "".join(
        f"<span>{NAME[l]}</span><div class='track'><div class='fill' "
        f"style='width:{sc[l] * 100:.1f}%;background:{COLORS[l]}'></div></div>"
        f"<span class='val'>{sc[l] * 100:.0f}%</span>" for l in LABELS)
    return f"<div class='sl-conf'>{rows}</div>"


def style_fig(fig, height=340, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=4, r=8, t=36 if legend else 8, b=4), bargap=0.3,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, Segoe UI, sans-serif", color=INK, size=13),
        hoverlabel=dict(bgcolor="white", bordercolor=LINE, font=dict(color=INK)),
        showlegend=legend, title=None,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""))
    fig.update_traces(marker_line_width=1.5, marker_line_color="white", selector=dict(type="bar"))
    grid = dict(gridcolor="rgba(26,31,54,0.08)", zeroline=False, linecolor=LINE,
                tickfont=dict(size=12), title_font=dict(size=13))
    fig.update_xaxes(**grid)
    fig.update_yaxes(**grid)
    return fig


CHART_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["select2d", "lasso2d"]}


def chart(fig, container=st):
    container.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def sentiment_cells(v):
    key = str(v).lower()
    return f"background-color:{TINTS[key]};color:{INK};font-weight:600" if key in TINTS else ""


models, model_error = load_models()
if model_error:
    st.error(model_error)
    st.stop()
if not models:
    st.error("No trained models found in models/. They are created by `python src/train.py`, "
             "which needs the private dataset.")
    st.stop()


def current():
    """(label, pipeline, config name) of the model picked in the sidebar."""
    label = st.session_state["model"]
    pipe, cfg = models[label]
    return label, pipe, cfg


# ---------------------------------------------------------------- overview
def overview():
    page_head("SentimentLab",
              "Classifies Indonesian student reviews of university apps as Negative, Neutral or Positive.")
    actions = [(PAGES["try"], "Try a review", "Type any review and see its sentiment.", "Analyze a review"),
               (PAGES["file"], "Classify a file", "Upload a CSV or Excel file of reviews.", "Upload a file"),
               (PAGES["about"], "About", "How the data and models were built.", "Read more")]
    for col, (page, title, line, link) in zip(st.columns(3), actions, strict=False):
        with col.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(line)
            st.page_link(page, label=link, icon=page.icon)
    st.html("<div style='height:1.2rem'></div>")

    counts, words, facts = load_counts(), load_words(), load_facts()
    st.subheader(f"What {facts['reviews']:,} reviews say")
    source = st.radio("Sentiment source", ["Model prediction", "Star rating"], horizontal=True,
                      help="Model prediction uses the model chosen in the sidebar. "
                           "Star rating: 1-2 stars Negative, 3 Neutral, 4-5 Positive.")
    src = {"Naive Bayes": "nb", "Linear SVM": "svm"}[st.session_state["model"]] \
        if source == "Model prediction" else "star"
    data = counts[counts["source"] == src]
    wdata = words[words["source"] == src]
    st.html(split_bar(data.groupby("sentiment")["reviews"].sum(), counted=True) +
            f"<p class='sl-facts'>{facts['reviews']:,} reviews from {facts['apps']} apps, "
            f"{facts['first_year']} to {facts['last_year']}, "
            f"average rating {facts['average_rating']:.2f} stars.</p>")
    st.caption("The apps are anonymized and this page shows only statistics pooled across all of them.")

    st.subheader("Reviews per year")
    by_year = (data.assign(Sentiment=data["sentiment"].map(NAME))
               .groupby(["period", "Sentiment"])["reviews"].sum().reset_index())
    fig = px.bar(by_year, x="period", y="reviews", color="Sentiment",
                 color_discrete_map=COLORS_BY_NAME,
                 category_orders={"Sentiment": NAMES, "period": sorted(by_year["period"].unique())},
                 labels={"period": "Year", "reviews": "Reviews"})
    fig.update_xaxes(type="category")
    chart(style_fig(fig, 340))
    st.caption("Years with few reviews are merged so that every bar segment has at least 11 reviews.")

    st.subheader("Most frequent words")
    st.caption("After preprocessing, so words are in their root form and common words are removed. "
               "Only words that appear in at least 10 reviews are shown. Campus and app names were "
               "replaced by the placeholder namakampus before training.")
    for col, lab in zip(st.columns(3, gap="large"), LABELS, strict=False):
        top = (wdata[wdata["sentiment"] == lab].set_index("word")["count"]
               .sort_values(ascending=False).head(12).sort_values())
        fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=COLORS[lab]))
        fig.update_xaxes(title="Times used")
        col.markdown(f"**{NAME[lab]}**")
        chart(style_fig(fig, 380, legend=False), col)


# ---------------------------------------------------------------- try a review
def chips(items) -> str:
    out = []
    for word, kind, original in items:
        extra = f"<small>{esc(original)}</small>" if original else ""
        out.append(f"<span class='sl-chip {kind}'>{esc(word)}{extra}</span>")
    return f"<div class='sl-chips'>{''.join(out) or '<span class=sl-chip>(empty)</span>'}</div>"


def steps_html(s: dict) -> str:
    norm = []
    for t in s["tokenization"]:
        rep = SLANG_DICT.get(t, t)
        norm += [(w, "changed", t) if rep != t else (w, "", "") for w in rep.split()]
    stop = [(t, "removed" if (t in STOPWORDS or len(t) <= 1) else "", "") for t in s["normalization"]]
    stem = [(b, "changed", a) if a != b else (b, "", "")
            for a, b in zip(s["stopword_removal"], s["stemming"], strict=False)]
    steps = [
        ("Case folding", "All letters become lowercase.",
         f"<div class='sl-text'>{esc(s['case_folding'])}</div>"),
        ("Cleaning", "Removes links, mentions, emoji, numbers and symbols, and shortens repeated letters.",
         f"<div class='sl-text'>{esc(s['cleaning'])}</div>"),
        ("Tokenization", "Splits the text into words.", chips([(t, "", "") for t in s["tokenization"]])),
        ("Normalization", "Replaces slang and typos with standard Indonesian. "
                          "Changed words are tinted, with the original next to them.", chips(norm)),
        ("Stopword removal", "Removes very common words. Negations such as tidak, belum and kurang are kept.",
         chips(stop)),
        ("Stemming", "Reduces each word to its root with the Sastrawi stemmer.", chips(stem)),
    ]
    items = "".join(f"<li class='sl-step'><span class='sl-num'>{i}</span><div><h4>{esc(n)}</h4>"
                    f"<p>{esc(d)}</p>{body}</div></li>" for i, (n, d, body) in enumerate(steps, 1))
    return f"<ol class='sl-steps'>{items}</ol>"


def try_review():
    page_head("Try a review", "Type a review in Indonesian and see which sentiment the model gives it.")
    with st.form("review"):
        text = st.text_area("Review", "Aplikasinya sering error pas mau absen, tolong diperbaiki dong",
                            height=100, max_chars=MAX_CHARS)
        if st.form_submit_button("Analyze", type="primary"):
            st.session_state["analyzed"] = text
    analyzed = st.session_state.get("analyzed")
    if not analyzed or not analyzed.strip():
        st.caption("Press Analyze to see the result.")
        return

    s = preprocess_steps(analyzed)
    label, pipe, cfg = current()
    vocab = pipe.named_steps["tfidf"].vocabulary_
    if not any(w in vocab for w in s["final"].split()):
        st.warning("None of the words in this review are known to the model, so the result is only a "
                   "guess. The model was trained on Indonesian reviews of university apps.")
    sc = scores(pipe, [s["final"]]).iloc[0]
    with st.container(border=True):
        kind = "probability" if label == "Naive Bayes" else "relative score"
        st.html(f"<p class='sl-model-name'>{esc(label)}<small>Bars show the {kind} for each sentiment."
                f"</small></p><div>{pill(sc.idxmax(), big=True)}</div>{conf_bars(sc)}")
        other = [k for k in models if k != label]
        if other:
            o_sc = scores(models[other[0]][0], [s["final"]]).iloc[0]
            o_lab = o_sc.idxmax()
            verb = "also says" if o_lab == sc.idxmax() else "says"
            st.caption(f"{other[0]} {verb} {NAME[o_lab]} ({o_sc[o_lab] * 100:.0f}%).")
    with st.expander("How the text was processed"):
        st.html(steps_html(s))


# ---------------------------------------------------------------- classify a file
def classify_file():
    page_head("Classify a file", "Upload a file of reviews and download it with a sentiment for every row.")
    st.markdown("**1. Upload a file**")
    up = st.file_uploader("CSV or Excel file with one review per row", type=["csv", "xlsx"])
    a, b, _ = st.columns([1, 1, 2])
    if a.button("Use sample reviews", width="stretch"):
        st.session_state["upload_df"] = pd.read_csv(DATA / "sample_reviews.csv")
        st.session_state["upload_name"] = "sample"
        st.session_state.pop("result", None)
    template = "review\nAplikasinya sangat membantu kuliah online\nSering error saat presensi\n"
    b.download_button("Download template", template.encode("utf-8"), "sentimentlab_template.csv",
                      "text/csv", width="stretch")
    if up is not None and st.session_state.get("upload_name") != up.name:
        st.session_state["upload_df"] = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
        st.session_state["upload_name"] = up.name
        st.session_state.pop("result", None)
    df = st.session_state.get("upload_df")
    if df is None:
        st.caption("No file yet. Upload one, or try 20 sample reviews written for this demo.")
        return
    if len(df) > MAX_ROWS:
        st.warning(f"This demo classifies at most {MAX_ROWS:,} rows; only the first {MAX_ROWS:,} are used.")
        df = df.head(MAX_ROWS)

    st.markdown("**2. Choose the text column**")
    text_cols = [c for c in df.columns if c not in ("text_clean", "sentiment", "confidence")
                 and (df[c].dtype == object or pd.api.types.is_string_dtype(df[c]))]
    if not text_cols:
        st.error("This file has no text column. Add a column with the review text and upload it again.")
        return
    default = next((text_cols.index(c) for c in ["review_body", "review", "text"] if c in text_cols), 0)
    col = st.selectbox(f"Column with the review text ({len(df):,} rows loaded)", text_cols, index=default)

    st.markdown("**3. Classify**")
    if st.button("Classify reviews", type="primary"):
        res = df.copy()
        bar = st.progress(0.0, "Preprocessing...")
        texts = res[col].fillna("").astype(str).tolist()
        clean = []
        for i, t in enumerate(texts):
            clean.append(preprocess(t))
            if i % 50 == 0:
                bar.progress(i / len(texts), f"Preprocessing {i:,} of {len(texts):,} reviews")
        bar.empty()
        res["text_clean"] = clean
        label, pipe, _ = current()
        sent, conf = predict_df(pipe, res["text_clean"])
        res["sentiment"], res["confidence"] = [NAME[x] for x in sent], conf
        st.session_state["result"] = (res, col, label)
        st.toast(f"Classified {len(res):,} reviews")

    stored = st.session_state.get("result")
    if stored is not None:
        res, rcol, label = stored
        st.subheader("Result")
        st.caption(f"Classified with {label}.")
        st.html(split_bar(res["sentiment"].str.lower()))
        view = res[[rcol, "sentiment", "confidence"]].rename(
            columns={rcol: "Review", "sentiment": "Sentiment", "confidence": "Confidence"})
        st.dataframe(view.style.map(sentiment_cells, subset=["Sentiment"]).format({"Confidence": "{:.2f}"}),
                     width="stretch", height=380, hide_index=True)
        st.download_button("Download results", res.drop(columns=["text_clean"]).to_csv(index=False)
                           .encode("utf-8"), "sentimentlab_results.csv", "text/csv", type="primary")


# ---------------------------------------------------------------- about
def about():
    page_head("About", "What this project is and how it was built.")
    facts = load_facts()
    n_gold = facts["test_reviews"]
    st.write("SentimentLab analyses what students write about their university's learning and "
             "student portal apps on Google Play. It compares two classic machine learning models, "
             "Multinomial Naive Bayes and Linear SVM, on Indonesian review text.")

    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.subheader("Method")
        steps = [
            ("Data", "Public Google Play reviews of Indonesian university LMS and student portal apps. "
                     "Apps are anonymized and campus names in the text are masked."),
            ("Labels", "Training labels come from the star rating: 1-2 Negative, 3 Neutral, 4-5 Positive."),
            ("Split", f"{n_gold} reviews (80 per star rating) are kept apart as the test set."),
            ("Preprocessing", "Case folding, cleaning, tokenization, slang normalization, stopword removal "
                              "and Sastrawi stemming."),
            ("Features", "TF-IDF on single words and word pairs."),
            ("Models", "Naive Bayes and Linear SVM, each with and without class balancing, "
                       "tuned with 5-fold cross-validation on macro-F1."),
            ("Evaluation", "Accuracy, per-class F1 and macro-F1 on the test reviews. The results will be "
                           "published with the accompanying paper."),
            ("App", "This web app, built with Streamlit and Plotly."),
        ]
        st.html("<ol class='sl-method'>" + "".join(
            f"<li><div><b>{esc(t)}</b><span>{esc(d)}</span></div></li>" for t, d in steps) + "</ol>")
    with right:
        st.subheader("Dataset")
        facts = pd.DataFrame({"": ["Reviews", "Apps", "Period", "Training reviews", "Test reviews",
                                   "Average rating"],
                              "Value": [f"{facts['reviews']:,}", str(facts["apps"]),
                                        f"{facts['first_year']} to {facts['last_year']}",
                                        f"{facts['reviews'] - n_gold:,}", str(n_gold),
                                        f"{facts['average_rating']:.2f} stars"]})
        st.dataframe(facts, hide_index=True, width="stretch")
        st.subheader("Test labels")
        st.write("Star ratings do not always match what a review says, so the test reviews were labeled "
                 "from their text. The labels were suggested automatically by an AI assistant reading "
                 "only the text, and reviewed by one team member, who kept every suggestion.")

    st.subheader("Models")
    info = load_model_info()
    for fam, label in [("nb", "Naive Bayes"), ("svm", "Linear SVM")]:
        m = info["models"][fam]
        params = ", ".join(f"{k} = {v}" for k, v in m["best_params"].items())
        st.markdown(f"**{label}:** `{m['estimator']}` with {params}, on TF-IDF features of single words "
                    f"and word pairs (vocabulary of {m['vocabulary_size']:,} terms).")
    st.caption(f"Trained on {info['train_size']:,} reviews with scikit-learn {info['scikit_learn_version']}. "
               "The configuration of each family with the best cross-validated macro-F1 was kept.")


# ---------------------------------------------------------------- navigation and sidebar
PAGES = {
    "overview": st.Page(overview, title="Overview", icon=":material/home:", default=True),
    "try": st.Page(try_review, title="Try a review", icon=":material/edit_note:", url_path="try"),
    "file": st.Page(classify_file, title="Classify a file", icon=":material/upload_file:", url_path="classify"),
    "about": st.Page(about, title="About", icon=":material/info:", url_path="about"),
}
pg = st.navigation(list(PAGES.values()))
with st.sidebar:
    if st.session_state.get("model") not in models:
        st.session_state["model"] = next(iter(models))
    st.radio("Model", list(models), key="model",
             help=" ".join(f"{k}: {MODEL_HELP[k]}" for k in models))
    st.caption("A research demo. Do not use it for decisions about individual people.")
pg.run()
