import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import charts, data, nlp, ui

m = data.load_metrics()
df = data.load_reviews()
info, sp = m["info"], m["split"]

ui.page_title("Step by step", "Data Journey",
              "How 123,181 raw reviews became the data the model learns from: selection, cleaning, features and the split.")

tab1, tab2, tab3, tab4 = st.tabs(["1 · Selection", "2 · Cleaning", "3 · Features", "4 · Train / test split"])

# ------------------------------------------------------------------ 1 selection
with tab1:
    ui.section("From the full dataset to product-based companies",
               "The project is about physical goods, so categories and companies were selected in two steps.")
    fun = go.Figure(go.Funnel(
        y=["All reviews (22 categories)", "9 goods categories", "Product-based companies only"],
        x=[info["raw_reviews"], info["selected_reviews"], len(df)],
        textinfo="value+percent initial", marker=dict(color=[ui.BLUE, ui.VIOLET, ui.TEAL])))
    ui.show(charts.style(fun, 330, legend=False), key="funnel")

    c1, c2 = st.columns(2)
    with c1:
        cat = data.load_categories()
        cat["Decision"] = np.where(cat["selected"], "Selected", "Excluded")
        fig = go.Figure(go.Bar(
            x=cat["reviews"], y=cat["category"], orientation="h",
            marker_color=np.where(cat["selected"], ui.TEAL, "#475569"),
            hovertemplate="%{y}: %{x:,} reviews<extra></extra>"))
        fig.update_yaxes(autorange="reversed")
        ui.show(charts.style(fig, 640, "22 categories: 9 selected (teal), 13 excluded", legend=False), key="cats")
    with c2:
        ini, ref = info["classification_initial"], info["classification_refined"]
        order = ["Product-based", "Mixed", "Service-based", "Unclear"]
        fig = go.Figure()
        fig.add_bar(name="First keyword list", x=order, y=[ini.get(o, 0) for o in order], marker_color="#475569")
        fig.add_bar(name="After manual refinement", x=order, y=[ref.get(o, 0) for o in order], marker_color=ui.TEAL)
        fig.update_layout(barmode="group")
        ui.show(charts.style(fig, 330, "Company classification by keywords"), key="classif")
        ui.callout(f"Only <b>Product-based</b> companies are kept: {ref.get('Product-based', 0)} companies. "
                   "Service-based, mixed and unclear companies are excluded, because their reviews may describe a service rather than a product. "
                   "The method is an initial screening, so some misclassification remains.", "warn", "Decision")

    ui.section("Company inspector", "Look up how a company was classified from its description.")
    comp = data.load_company()
    f1, f2 = st.columns([1, 1])
    cats = f1.multiselect("Category", sorted(comp["category"].unique()), default=[], placeholder="All categories")
    types = f2.multiselect("Classification", ["Product-based", "Mixed", "Service-based", "Unclear"], default=[],
                           placeholder="All types")
    q = st.text_input("Search company or description", placeholder="e.g. dog, garden, phone")
    view = comp.copy()
    if cats: view = view[view["category"].isin(cats)]
    if types: view = view[view["business_type"].isin(types)]
    if q:
        mask = view["company"].str.contains(q, case=False, na=False) | view["description"].str.contains(q, case=False, na=False)
        view = view[mask]
    st.caption(f"{len(view):,} companies")
    ui.df_show(view.rename(columns={"product_score": "product keywords", "service_score": "service keywords"}),
               hide_index=True, height=300)

# ------------------------------------------------------------------ 2 cleaning
with tab2:
    ui.section("Text cleaning", "The title and review are cleaned and joined into one text field. The raw columns are kept.")
    steps = [("1", "Decode HTML entities"), ("2", "Lowercase"), ("3", "Remove HTML tags"), ("4", "Remove URLs"),
             ("5", "Tidy whitespace"), ("6", "Title + review → `text`")]
    cols = st.columns(6)
    for col, (n, t) in zip(cols, steps):
        col.html(ui.card(t.replace("`", ""), "", step=n))
    st.write("")
    mode = st.radio("Try it on", ["A real review", "My own text"], horizontal=True)
    if mode == "A real review":
        if "journey_row" not in st.session_state:
            st.session_state.journey_row = int(df.sample(1, random_state=7).index[0])
        if st.button("Show another review", icon=":material/shuffle:"):
            st.session_state.journey_row = int(df.sample(1).index[0])
        row = df.loc[st.session_state.journey_row]
        raw_title, raw_review = row["title"], row["review"]
        st.caption(f"{row['company']} · {row['category']} · {row['stars']} ★")
    else:
        raw_title = st.text_input("Title", "Great product&amp; FAST delivery!!")
        raw_review = st.text_area("Review", "Visit https://example.com <b>Loved</b> it,   would buy again!", height=100)

    left, right = st.columns(2)
    with left:
        st.markdown("**Before** (raw review)")
        st.code(f"{raw_title}\n{raw_review}"[:900], language=None, wrap_lines=True)
    with right:
        feats = nlp.build_features(raw_title, raw_review).iloc[0]
        st.markdown("**After** (the `text` the model sees)")
        st.code(feats["text"][:900], language=None, wrap_lines=True)
    with st.expander("See every cleaning step on the review text"):
        for name, val in nlp.cleaning_steps(raw_review):
            st.markdown(f"**{name}**")
            st.code(val[:500], language=None, wrap_lines=True)
    with st.expander("The code (same as in the notebook)"):
        st.code('''def clean_text(text):
    if pd.isna(text): return ""
    text = str(text)
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    return text''', language="python")
    ui.callout("No review had empty text after cleaning, so <b>no reviews were removed</b> at this step "
               f"({len(df):,} before and after).", "good")

# ------------------------------------------------------------------ 3 features
with tab3:
    ui.section("Feature engineering", "Five numeric features were created. Three of them are used by the model.")
    feats_info = [
        ("word_count", "Words in the cleaned text", True), ("title_length", "Characters in the cleaned title", True),
        ("exclamation_count", "Number of ! in the raw review", True), ("text_length", "Characters in the cleaned text", False),
        ("caps_ratio", "Share of capital letters in the raw review", False),
    ]
    cols = st.columns(5)
    for col, (n, d, used) in zip(cols, feats_info):
        tag = '<span class="badge">model input</span>' if used else '<span class="badge amber">not used</span>'
        col.html(ui.card(n, f"<p>{d}</p>{tag}"))
    st.write("")
    nums = ["word_count", "text_length", "title_length", "exclamation_count", "caps_ratio"]
    c1, c2 = st.columns(2)
    with c1:
        pick = st.selectbox("Average of a feature for each star rating", nums)
        g = df.groupby("stars")[pick].mean()
        fig = go.Figure(go.Bar(x=[f"{s} ★" for s in g.index], y=g.values, marker_color=[ui.STAR_COLORS[s] for s in g.index],
                               text=[f"{v:.2f}" for v in g.values], textposition="outside"))
        fig.update_yaxes(range=[0, g.max() * 1.2])
        ui.show(charts.style(fig, 340, legend=False), key="feat_star")
    with c2:
        corr = df[nums].corr()
        ui.show(charts.heatmap(corr, "Correlation between the features", fmt=".2f", scale="RdBu_r", zmid=0, height=340), key="feat_corr")
    sp_corr = df[nums + ["stars"]].corr(method="spearman")["stars"].drop("stars")
    st.markdown("**Spearman correlation with the star rating**")
    fig = go.Figure(go.Bar(x=sp_corr.index, y=sp_corr.values, marker_color=[ui.TEAL if v >= 0 else ui.ROSE for v in sp_corr.values],
                           text=[f"{v:.2f}" for v in sp_corr.values], textposition="outside"))
    fig.update_yaxes(range=[-0.4, 0.4])
    ui.show(charts.style(fig, 300, legend=False), key="feat_sp")
    ui.callout(f"<b>word_count</b> and <b>text_length</b> correlate {corr.loc['word_count','text_length']:.2f}: they carry the same information, so only "
               "<b>word_count</b> is kept. <b>caps_ratio</b> is almost unrelated to the rating (Spearman "
               f"{sp_corr['caps_ratio']:.2f}) and is not used. <b>exclamation_count</b> has a U-shape (high at 1 and 5 stars), which "
               "Spearman cannot see, so it is kept. Its weight in the final model is tiny.", "info", "Decision")

# ------------------------------------------------------------------ 4 split
with tab4:
    ui.section("Split by company, not by review",
               "Reviews of the same company are similar. Splitting by company shows how the model works on companies it has never seen.")
    ui.kpi_row([
        dict(label="Training companies", value=f"{sp['train_companies']}", sub=f"{sp['train_reviews']:,} reviews"),
        dict(label="Test companies", value=f"{sp['test_companies']}", sub=f"{sp['test_reviews']:,} reviews", accent=ui.AMBER),
        dict(label="Companies in both sets", value=f"{sp['companies_in_both']}", sub="no overlap", accent=ui.VIOLET),
        dict(label="Split", value="80 / 20", sub="random_state = 42", accent=ui.BLUE),
    ])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        ui.show(charts.donut(["Training", "Test"], [sp["train_companies"], sp["test_companies"]], [ui.TEAL, ui.AMBER],
                             "Companies", 330, center=f"{sp['train_companies'] + sp['test_companies']}<br>companies"), key="split_donut")
    with c2:
        dist = pd.crosstab(df["split"], df["stars"], normalize="index") * 100
        fig = go.Figure()
        for s_name, color in [("train", ui.TEAL), ("test", ui.AMBER)]:
            fig.add_bar(name=s_name.capitalize(), x=[f"{s} ★" for s in dist.columns], y=dist.loc[s_name].values, marker_color=color,
                        text=[f"{v:.1f}" for v in dist.loc[s_name].values], textposition="outside")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="% of reviews", range=[0, 30])
        ui.show(charts.style(fig, 330, "Star shares are similar in both sets"), key="split_stars")
    ui.callout("Cross-validation inside the training data is also grouped by company (3 folds). "
               "The test set is used <b>once</b> at the end, and nothing is changed afterwards because of its result.", "good")
