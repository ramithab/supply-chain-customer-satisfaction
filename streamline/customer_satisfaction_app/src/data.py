"""Loading of the saved project artifacts (built by build_artifacts.py). Everything is cached."""
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer

from src import project_config as cfg

ART = Path(__file__).resolve().parent.parent / "artifacts"


def artifacts_ready():
    needed = ["reviews.csv.gz", "model.joblib", "metrics.json", "test_predictions.csv.gz",
              "coefficients.csv", "topic_model.joblib", "topic_words.json"]
    return all((ART / n).exists() for n in needed)


@st.cache_data(show_spinner=False)
def load_reviews():
    df = pd.read_csv(ART / "reviews.csv.gz", index_col="row_id")
    df["title"] = df["title"].fillna("")
    df["review"] = df["review"].fillna("")
    return df


@st.cache_data(show_spinner=False)
def load_test():
    return pd.read_csv(ART / "test_predictions.csv.gz", index_col="row_id").fillna({"title": ""})


@st.cache_data(show_spinner=False)
def load_metrics():
    return json.load(open(ART / "metrics.json"))


@st.cache_data(show_spinner=False)
def load_coef():
    return pd.read_csv(ART / "coefficients.csv")


@st.cache_data(show_spinner=False)
def load_topic_words():
    return json.load(open(ART / "topic_words.json"))


@st.cache_data(show_spinner=False)
def load_company():
    return pd.read_csv(ART / "company_classification.csv")


@st.cache_data(show_spinner=False)
def load_categories():
    return pd.read_csv(ART / "category_selection.csv")


@st.cache_resource(show_spinner="Loading the trained model...")
def load_model():
    return joblib.load(ART / "model.joblib")


@st.cache_resource(show_spinner=False)
def load_topic_model():
    return joblib.load(ART / "topic_model.joblib")


def _flag(series, words):
    pattern = r"\b(?:" + "|".join(re.escape(k) for k in words) + r")\b"
    return series.str.contains(pattern, regex=True, na=False)


@st.cache_data(show_spinner="Scanning reviews for complaint and praise phrases...")
def keyword_flags():
    """Same keyword method as notebook sections 2.15 and 2.16, computed once for every review."""
    df = load_reviews()
    txt = (df["title"].fillna("") + " " + df["review"].fillna("")).str.lower()
    out = pd.DataFrame(index=df.index)
    low = df["stars"].isin([1, 2])
    high = df["stars"].isin([4, 5])
    for name, words in cfg.COMPLAINT_KEYWORDS.items():
        out["c_" + name] = _flag(txt, words) & low
    for name, words in cfg.POSITIVE_KEYWORDS.items():
        out["p_" + name] = _flag(txt, words) & high
    return out


@st.cache_resource(show_spinner="Counting words (one time only)...")
def word_presence():
    """Binary word-by-review matrix for 1-2 and 4-5 star reviews (notebook section 2.17)."""
    df = load_reviews()
    sub = df[df["stars"].isin([1, 2, 4, 5])]
    vec = CountVectorizer(stop_words="english", min_df=10, binary=True)
    mat = vec.fit_transform(sub["review"].fillna("")).tocsc()
    return vec.get_feature_names_out(), mat, sub.index.to_numpy(), sub["stars"].to_numpy()


def distinctive_words(row_ids):
    """Share of low-rated (1-2) and high-rated (4-5) reviews that contain each word, for the chosen reviews."""
    words, mat, ids, stars = word_presence()
    keep = np.isin(ids, row_ids)
    low = keep & (stars <= 2)
    high = keep & (stars >= 4)
    if low.sum() == 0 or high.sum() == 0:
        return pd.DataFrame(columns=["Low-rated (%)", "High-rated (%)", "Difference (%)"])
    low_pct = np.asarray(mat[low].sum(axis=0)).ravel() / low.sum() * 100
    high_pct = np.asarray(mat[high].sum(axis=0)).ravel() / high.sum() * 100
    out = pd.DataFrame({"Low-rated (%)": low_pct, "High-rated (%)": high_pct}, index=words)
    out["Difference (%)"] = out["High-rated (%)"] - out["Low-rated (%)"]
    return out
