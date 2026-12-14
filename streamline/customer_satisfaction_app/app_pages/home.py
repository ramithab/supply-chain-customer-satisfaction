import pandas as pd
import streamlit as st

from src import charts, data, ui

m = data.load_metrics()
df = data.load_reviews()
f, b = m["final"], m["baseline"]

ui.hero(
    "Data Science project · Supply chain · Customer satisfaction",
    "What do customers really think of the products they receive?",
    "A machine learning study of "
    f"{len(df):,} Trustpilot reviews from {df['company'].nunique()} UK product retailers. "
    "It predicts the star rating from the review text and finds what unhappy customers write about.",
    [("Regression · TF-IDF + Ridge", ""), ("Topic modelling · NMF", "violet"), ("Tested on unseen companies", "amber")],
)

ui.kpi_row([
    dict(label="Reviews analysed", value=f"{len(df):,}", sub="product-based companies", icon="💬"),
    dict(label="Companies", value=f"{df['company'].nunique()}", sub=f"{df['category'].nunique()} goods categories", icon="🏬", accent=ui.BLUE),
    dict(label="Average error", value=f"{f['mae']:.2f} ★", sub=f"baseline {b['mae']:.2f} ★", icon="🎯", accent=ui.AMBER),
    dict(label="Within 1 star", value=f"{f['within_1']:.1f}%", sub=f"baseline {b['within_1']:.1f}%", icon="✅", accent=ui.VIOLET),
    dict(label="Complaint topics", value="6", sub=f"{m['low_rated_reviews']:,} low-rated reviews", icon="🧭", accent=ui.ROSE),
])

st.write("")
c1, c2 = st.columns([1.15, 1])
with c1:
    ui.section("The business problem")
    st.markdown(
        "A supply chain covers procurement, production and distribution of goods. What happens **after delivery**, "
        "namely whether the customer is satisfied, shows how well the whole chain works. Customers write about late or "
        "lost parcels, damaged or faulty items, refunds, returns and customer service.\n\n"
        "Reading thousands of reviews by hand is slow, so companies often check only a sample. "
        "This project reads **all** reviews and summarises what customers say."
    )
    ui.section("Two objectives")
    o1, o2 = st.columns(2)
    o1.html(ui.card("1 · Predict the stars", "<p>Estimate the star rating (1 to 5) from the text of a review. This is a <b>regression</b> problem.</p>"))
    o2.html(ui.card("2 · Find complaint topics", "<p>Find the main topics in 1 and 2 star reviews, without labelling them by hand.</p>"))
with c2:
    counts = df["stars"].value_counts().sort_index()
    ui.show(charts.star_bar(counts, "Rating mix of the analysed reviews"), key="home_stars")

ui.section("How the project works", "Every step is shown in this app, with the real numbers.")
steps = [
    ("Select", "9 goods categories and product-based companies only", "pages/journey"),
    ("Clean", "Lowercase, remove HTML and URLs, combine title and review", ""),
    ("Engineer", "Word count, title length, exclamation marks", ""),
    ("Model", "TF-IDF + Ridge, tested on companies it never saw", ""),
    ("Explain", "Word weights and error analysis", ""),
    ("Topics", "NMF finds 6 complaint topics", ""),
]
cols = st.columns(6)
for i, (col, (t, d, _)) in enumerate(zip(cols, steps), start=1):
    col.html(ui.card(t, f"<p>{d}</p>", step=i))

ui.section("Key findings", "All numbers are calculated from the saved results of the project.")
share = m["topic_share"]
service_pct = 100 - share["General product disappointment"]
low = df[df["stars"] <= 2]
star_topic = pd.crosstab(low["stars"], low["topic"], normalize="index") * 100
words_low = df[df["stars"] == 1]["word_count"].mean()
words_high = df[df["stars"] == 5]["word_count"].mean()
g1, g2 = st.columns(2)
with g1:
    ui.callout(f"The model's average error is <b>{f['mae']:.2f} stars</b>, which is <b>{m['improvement_pct']:.1f}% lower</b> "
               f"than always guessing the average ({b['mae']:.2f}). <b>{f['within_1']:.1f}%</b> of predictions are within one star.",
               "good", "Predicting the rating", tall=True)
    ui.callout(f"1-star reviews are the longest ({words_low:.0f} words on average) and 5-star reviews the shortest "
               f"({words_high:.0f} words). Unhappy customers explain more.", "info", "Review length", tall=True)
with g2:
    ui.callout(f"Approximately <b>{service_pct:.0f}%</b> of low-rated reviews were assigned to topics about delivery, order fulfilment, "
               f"returns, refunds, missing parcels and customer service. The remaining {share['General product disappointment']:.0f}% went to a broader "
               "product-disappointment topic. Some topics overlap in meaning.", "warn", "Complaint topics", tall=True)
    ui.callout(f"Poor customer service appears more often in 1-star reviews (<b>{star_topic.loc[1, 'Poor customer service']:.1f}%</b>) "
               f"than in 2-star reviews (<b>{star_topic.loc[2, 'Poor customer service']:.1f}%</b>).", "info", "1 star vs 2 stars", tall=True)

ui.section("Explore the app")
nav = [
    ("pages", "app_pages/journey.py", "Data Journey", "From 123,181 raw reviews to the final modelling data.", ":material/account_tree:"),
    ("pages", "app_pages/explore.py", "Explore the Data", "Filters, distributions, complaint keywords, company ratings.", ":material/bar_chart:"),
    ("pages", "app_pages/models.py", "Model & Results", "Baseline vs model, cross-validation, errors, word weights.", ":material/model_training:"),
    ("pages", "app_pages/predict.py", "Predict a Rating", "Type a review and see the estimated stars and why.", ":material/auto_awesome:"),
    ("pages", "app_pages/topics.py", "Complaint Topics", "What customers write about in 1 and 2 star reviews.", ":material/forum:"),
    ("pages", "app_pages/downloads.py", "Downloads", "Data, predictions, weights, topics and a summary report.", ":material/download:"),
]
cols = st.columns(3)
for i, (_, path, title, desc, icon) in enumerate(nav):
    with cols[i % 3]:
        with st.container(border=True):
            st.page_link(path, label=title, icon=icon)
            st.caption(desc)

st.caption("Dataset: Kaggle, “Trustpilot Reviews 123k”, collected from Trustpilot UK between 19 Dec 2024 and 7 Jan 2025.")
