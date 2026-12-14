import json
from datetime import date

import pandas as pd
import streamlit as st

from src import data, ui

m = data.load_metrics()
df = data.load_reviews()
res = data.load_test()
coef = data.load_coef()
f, b, sp = m["final"], m["baseline"], m["split"]
low = df[df["stars"] <= 2]
share = m["topic_share"]

ui.page_title("Export", "Downloads", "Take the data, results and a short report with you.")


@st.cache_data(show_spinner=False)
def make_csv(key):
    """Build each CSV once, so the page stays fast."""
    d = data.load_reviews(); r = data.load_test(); c = data.load_coef()
    if key == "reviews":
        return d.to_csv(index=True).encode("utf-8")
    if key == "test":
        return r.to_csv(index=True).encode("utf-8")
    if key == "words":
        return c[c["kind"] == "word"].sort_values("coefficient").to_csv(index=False).encode("utf-8")
    if key == "topics":
        lw = d[d["stars"] <= 2]
        return lw[["category", "company", "stars", "title", "review", "topic"]].to_csv(index=True).encode("utf-8")
    return data.load_company().to_csv(index=False).encode("utf-8")


report = f"""# Customer Satisfaction in Product Supply Chains: summary

Generated {date.today().isoformat()} from the saved project results.

## Data
- Source: Kaggle, "Trustpilot Reviews 123k" (Trustpilot UK, 19 Dec 2024 to 7 Jan 2025)
- Selected: 9 goods categories, product-based companies only
- Analysed: {len(df):,} reviews from {df['company'].nunique()} companies
- Split by company: {sp['train_reviews']:,} training reviews ({sp['train_companies']} companies), {sp['test_reviews']:,} test reviews ({sp['test_companies']} companies), {sp['companies_in_both']} companies in both

## Model: TF-IDF + Ridge regression
- Inputs: review text, {', '.join(m['features']['numeric'])}
- Best settings: word groups {m['best_params']['ngram']}, alpha {m['best_params']['alpha']}

| Metric (test set) | Baseline | Model |
|---|---|---|
| Average error (stars) | {b['mae']:.3f} | {f['mae']:.3f} |
| RMSE | {b['rmse']:.3f} | {f['rmse']:.3f} |
| R2 | {b['r2']:.3f} | {f['r2']:.3f} |
| Within 1 star (%) | {b['within_1']:.1f} | {f['within_1']:.1f} |

The model can help prioritise reviews for further inspection by estimating their likely star ratings.
However, predicted ratings should not replace the actual customer ratings.
Word weights are associations learned by the model, not causes.

## Complaint topics (NMF, {m['low_rated_reviews']:,} reviews with 1 or 2 stars)
""" + "\n".join(f"- {k}: {v:.1f}%" for k, v in share.items()) + f"""

Approximately {100 - share['General product disappointment']:.0f}% of low-rated reviews were assigned to topics related to delivery, order fulfilment, returns, refunds, missing parcels and customer service.
The remaining {share['General product disappointment']:.0f}% were assigned to a broader product-disappointment topic.
Topic names are interpretations of recurring word patterns. Topic modelling does not prove the causes of dissatisfaction.

## Limitations
- No review dates, so changes over time and delivery times cannot be studied.
- Some star ratings do not match the review text. This limits any text model.
- Only Trustpilot UK reviews in English. The number of topics (6) was chosen by reading.
"""

ui.section("Report")
c1, c2 = st.columns([1.3, 1])
with c1:
    with st.container(border=True):
        st.markdown(report)
with c2:
    st.download_button("Summary report (Markdown)", report.encode("utf-8"), "project_summary.md", "text/markdown",
                       icon=":material/description:", type="primary", width="stretch")
    st.download_button("Metrics (JSON)", json.dumps(m, indent=1).encode("utf-8"), "metrics.json", "application/json",
                       icon=":material/data_object:", width="stretch")

ui.section("Data and results")
items = [
    ("Cleaned review dataset", f"{len(df):,} rows · features, split and topic", make_csv("reviews"), "reviews_clean.csv"),
    ("Test-set predictions", f"{len(res):,} rows · true stars, predicted, error", make_csv("test"), "test_predictions.csv"),
    ("Word weights", f"{(coef['kind'] == 'word').sum():,} words and phrases", make_csv("words"), "word_weights.csv"),
    ("Complaint topic assignments", f"{len(low):,} low-rated reviews with their topic",
     make_csv("topics"), "complaint_topics.csv"),
    ("Company classification", "Keyword-based business type per company", make_csv("company"), "company_classification.csv"),
]
cols = st.columns(3)
for i, (title, sub, payload, fname) in enumerate(items):
    with cols[i % 3]:
        with st.container(border=True):
            st.markdown(f"**{title}**")
            st.caption(sub)
            st.download_button("Download CSV", payload, fname, "text/csv", key=f"dl{i}", icon=":material/download:", width="stretch")

st.caption("Every chart in the app also has a camera icon in its toolbar to save it as a PNG.")
