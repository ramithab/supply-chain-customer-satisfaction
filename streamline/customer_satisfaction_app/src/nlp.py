"""Text cleaning and feature engineering. Identical to the project notebook (sections 3.2 to 3.7)."""
import html
import re

import pandas as pd


def clean_text(text):
    """Notebook section 3.2: decode HTML entities, lowercase, drop HTML tags and URLs, tidy spaces."""
    if pd.isna(text):
        return ""
    text = str(text)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def cleaning_steps(raw):
    """Show each cleaning step on one text (used in the Data Journey page)."""
    steps = []
    t = "" if pd.isna(raw) else str(raw)
    steps.append(("Raw text", t))
    t = html.unescape(t); steps.append(("Decode HTML entities", t))
    t = t.lower(); steps.append(("Lowercase", t))
    t = re.sub(r"<[^>]+>", " ", t); steps.append(("Remove HTML tags", t))
    t = re.sub(r"http\S+|www\.\S+", " ", t); steps.append(("Remove URLs", t))
    t = re.sub(r"\s+", " ", t).strip(); steps.append(("Tidy whitespace", t))
    return steps


def build_features(title, review):
    """Notebook sections 3.3 to 3.7: one row with exactly the inputs the model expects."""
    title_clean = clean_text(title)
    review_clean = clean_text(review)
    text = (title_clean + " " + review_clean).strip()
    review_raw = "" if pd.isna(review) else str(review)
    return pd.DataFrame([{
        "text": text,
        "word_count": len(text.split()),
        "title_length": len(title_clean),
        "exclamation_count": review_raw.count("!"),
    }])


def build_features_frame(titles, reviews):
    """Same as build_features, for many rows."""
    rows = [build_features(t, r).iloc[0] for t, r in zip(titles, reviews)]
    return pd.DataFrame(rows).reset_index(drop=True)
