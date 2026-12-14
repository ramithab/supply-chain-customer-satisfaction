import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import charts, data, ui

df_all = data.load_reviews()

ui.page_title("Exploratory data analysis", "Explore the Data",
              "Filter the reviews and every chart updates. Insights below each chart are calculated from the filtered data.")

# ------------------------------------------------------------------ filters
with st.container(border=True):
    fc1, fc2, fc3 = st.columns([2, 1.3, 1.3])
    cats = fc1.multiselect("Categories", sorted(df_all["category"].unique()), placeholder="All 9 categories")
    stars = fc2.select_slider("Star rating range", options=[1, 2, 3, 4, 5], value=(1, 5))
    max_words = fc3.slider("Max words per review", 10, int(df_all["word_count"].max()), int(df_all["word_count"].max()),
                           help="Lower this to hide very long reviews. By default all reviews are included.")

df = df_all.copy()
if cats:
    df = df[df["category"].isin(cats)]
df = df[df["stars"].between(stars[0], stars[1]) & (df["word_count"] <= max_words)]

if df.empty:
    st.warning("No reviews match these filters.")
    st.stop()

ui.kpi_row([
    dict(label="Reviews", value=f"{len(df):,}", sub=f"{len(df) / len(df_all) * 100:.0f}% of all"),
    dict(label="Companies", value=f"{df['company'].nunique()}", accent=ui.BLUE),
    dict(label="Average rating", value=f"{df['stars'].mean():.2f} ★", accent=ui.AMBER),
    dict(label="Median words", value=f"{df['word_count'].median():.0f}", accent=ui.VIOLET),
    dict(label="Negative (1-2 ★)", value=f"{(df['stars'] <= 2).mean() * 100:.1f}%", accent=ui.ROSE),
])
st.write("")

t1, t2, t3, t4, t5, t6 = st.tabs(["Ratings", "Review text", "Complaints & praise", "Distinctive words", "Companies", "Correlations"])

# ------------------------------------------------------------------ ratings
with t1:
    c1, c2 = st.columns(2)
    with c1:
        ui.show(charts.star_bar(df["stars"].value_counts().reindex(range(1, 6), fill_value=0), "Distribution of star ratings"), key="e_stars")
    with c2:
        cat_avg = df.groupby("category")["stars"].agg(["mean", "count"]).sort_values("mean")
        fig = go.Figure(go.Bar(x=cat_avg["mean"], y=cat_avg.index, orientation="h", marker_color=ui.TEAL,
                               text=[f"{v:.2f}" for v in cat_avg["mean"]], textposition="outside", cliponaxis=False,
                               customdata=cat_avg["count"], hovertemplate="%{y}<br>Average %{x:.2f} ★<br>%{customdata:,} reviews<extra></extra>"))
        fig.update_xaxes(range=[0, 5])
        ui.show(charts.style(fig, 380, "Average rating by category", legend=False), key="e_cat")
    heat = pd.crosstab(df["category"], df["stars"], normalize="index") * 100
    heat.columns = [f"{c} ★" for c in heat.columns]
    ui.show(charts.heatmap(heat, "Share of each star rating within every category (%)", fmt=".1f"), key="e_heat")
    if len(cat_avg) > 1:
        hi, lo = cat_avg.index[-1], cat_avg.index[0]
        ui.callout(f"<b>{hi}</b> has the highest average rating ({cat_avg.loc[hi, 'mean']:.2f}) and <b>{lo}</b> the lowest "
                   f"({cat_avg.loc[lo, 'mean']:.2f}). The gap is {cat_avg.loc[hi, 'mean'] - cat_avg.loc[lo, 'mean']:.2f} stars, "
                   "so satisfaction is broadly similar across categories.", "info", "Insight")

# ------------------------------------------------------------------ text
with t2:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        metric = st.selectbox("Feature", ["word_count", "text_length", "title_length", "exclamation_count", "caps_ratio"], key="hist_m")
        view = st.radio("View", ["Histogram", "Box plot by stars", "Violin by stars"], horizontal=True)
        if view == "Histogram":
            fig = px.histogram(df, x=metric, nbins=50, color_discrete_sequence=[ui.TEAL])
            fig.update_yaxes(title="Number of reviews")
        else:
            plot = px.box if view.startswith("Box") else px.violin
            fig = plot(df, x=df["stars"].astype(str) + " ★", y=metric, color=df["stars"].astype(str) + " ★",
                       color_discrete_map={f"{s} ★": c for s, c in ui.STAR_COLORS.items()},
                       category_orders={"x": [f"{s} ★" for s in range(1, 6)]})
            fig.update_xaxes(title="")
        ui.show(charts.style(fig, 400, f"{metric} · {view.lower()}", legend=False), key="e_hist")
    with c2:
        means = df.groupby("stars")[["word_count", "title_length"]].mean()
        fig = go.Figure()
        fig.add_scatter(x=means.index, y=means["word_count"], mode="lines+markers", name="Average words", line=dict(color=ui.TEAL, width=3))
        fig.update_xaxes(title="Stars", dtick=1)
        fig.update_yaxes(title="Average words")
        ui.show(charts.style(fig, 400, "Longer reviews, lower ratings", legend=False), key="e_len")
    if (df["stars"] == 1).any() and (df["stars"] == 5).any():
        ui.callout(f"1-star reviews have <b>{df[df['stars'] == 1]['word_count'].mean():.0f}</b> words on average, 5-star reviews "
                   f"<b>{df[df['stars'] == 5]['word_count'].mean():.0f}</b>. Customers who are unhappy describe the problem in more detail.", "info", "Insight")
    ui.section("Read real reviews")
    r1, r2 = st.columns([1, 3])
    mode = r1.radio("Show", ["Random", "Shortest", "Longest"], label_visibility="collapsed")
    n = r2.slider("How many", 1, 10, 3)
    pick = {"Random": lambda: df.sample(min(n, len(df))), "Shortest": lambda: df.nsmallest(n, "text_length"),
            "Longest": lambda: df.nlargest(n, "text_length")}[mode]()
    pick = pick.assign(review=pick["review"].str[:400])
    ui.df_show(pick[["category", "company", "stars", "title", "review"]], hide_index=True)

# ------------------------------------------------------------------ complaints and praise
with t3:
    flags = data.keyword_flags().loc[df.index]
    low_n, high_n = int(df["stars"].isin([1, 2]).sum()), int(df["stars"].isin([4, 5]).sum())
    c1, c2 = st.columns(2)
    with c1:
        if low_n:
            comp = {k[2:]: flags[k].sum() / low_n * 100 for k in flags if k.startswith("c_")}
            comp["No topic matched"] = (~flags[[k for k in flags if k.startswith("c_")]].any(axis=1) & df["stars"].isin([1, 2])).sum() / low_n * 100
            ui.show(charts.hbar(pd.Series(comp), f"Complaint keywords in {low_n:,} low-rated reviews (%)", ui.ROSE, "{:.1f}%"), key="e_comp")
        else:
            st.info("Include 1 or 2 star reviews in the filter to see complaint keywords.")
    with c2:
        if high_n:
            pos = {k[2:]: flags[k].sum() / high_n * 100 for k in flags if k.startswith("p_")}
            pos["No topic matched"] = (~flags[[k for k in flags if k.startswith("p_")]].any(axis=1) & df["stars"].isin([4, 5])).sum() / high_n * 100
            ui.show(charts.hbar(pd.Series(pos), f"Praise keywords in {high_n:,} high-rated reviews (%)", ui.TEAL, "{:.1f}%"), key="e_pos")
        else:
            st.info("Include 4 or 5 star reviews in the filter to see praise keywords.")
    ui.callout("These shares come from <b>keyword matching</b>. A review can mention several topics, and the absence of a keyword does not mean there is no complaint. "
               "The topic model on the <i>Complaint Topics</i> page reads the reviews more completely.", "warn", "Limitation")

# ------------------------------------------------------------------ words
with t4:
    dw = data.distinctive_words(df.index.to_numpy())
    if dw.empty:
        st.info("This view needs both low-rated (1-2) and high-rated (4-5) reviews in the filter.")
    else:
        n = st.slider("Words per side", 5, 25, 10)
        plot = pd.concat([dw.nsmallest(n, "Difference (%)"), dw.nlargest(n, "Difference (%)")]).sort_values("Difference (%)")
        fig = go.Figure(go.Bar(x=plot["Difference (%)"], y=plot.index, orientation="h",
                               marker_color=[ui.ROSE if v < 0 else ui.TEAL for v in plot["Difference (%)"]],
                               customdata=plot[["Low-rated (%)", "High-rated (%)"]].values,
                               hovertemplate="<b>%{y}</b><br>Low-rated: %{customdata[0]:.1f}%<br>High-rated: %{customdata[1]:.1f}%<extra></extra>"))
        ui.show(charts.style(fig, max(420, 26 * len(plot) + 80), "Share in high-rated minus share in low-rated reviews (percentage points)", legend=False), key="e_words")
        word = st.text_input("Look up a word", placeholder="e.g. refund")
        if word:
            w = word.strip().lower()
            if w in dw.index:
                ui.df_show(dw.loc[[w]].round(2))
            else:
                st.caption("Word not in the list. Only words found in at least 10 reviews are included.")
        ui.callout("This compares word frequency between rating groups. It shows differences in language, not the causes of satisfaction.", "info")

# ------------------------------------------------------------------ companies
with t5:
    cs = df.groupby("company").agg(avg=("stars", "mean"), n=("stars", "size"), sd=("stars", "std"), category=("category", "first")).reset_index()
    min_n = st.slider("Minimum reviews per company", 1, int(max(cs["n"].max(), 2)), min(30, int(cs["n"].max())))
    show_cs = cs[cs["n"] >= min_n]
    if show_cs.empty:
        st.info("No company has that many reviews with the current filters.")
    else:
        fig = px.scatter(show_cs, x="n", y="avg", color="category", color_discrete_sequence=ui.CAT_COLORS, hover_name="company",
                         hover_data={"n": True, "avg": ":.2f", "sd": ":.2f", "category": False}, opacity=0.85)
        fig.add_hline(y=df["stars"].mean(), line_dash="dash", line_color="#94A3B8", annotation_text=f"Overall {df['stars'].mean():.2f}")
        fig.update_xaxes(title="Number of reviews"); fig.update_yaxes(title="Average rating", range=[1, 5.1])
        ui.show(charts.style(fig, 470, f"{len(show_cs)} companies", legend=True).update_layout(legend=dict(orientation="h", y=-0.28, title_text="")), key="e_comp_scatter")
        l, r = st.columns(2)
        l.markdown("**Highest rated**"); l.dataframe(show_cs.nlargest(10, "avg")[["company", "avg", "n"]].round(2), hide_index=True)
        r.markdown("**Lowest rated**"); r.dataframe(show_cs.nsmallest(10, "avg")[["company", "avg", "n"]].round(2), hide_index=True)
        between = cs["avg"].std()
        within = np.sqrt((cs["sd"].fillna(0) ** 2 * (cs["n"] - 1)).sum() / max((cs["n"] - 1).sum(), 1))
        ui.callout(f"Company averages vary with a standard deviation of <b>{between:.2f}</b>, while individual ratings within a company vary by "
                   f"<b>{within:.2f}</b>. Even inside one company, customers disagree a lot. Companies with few reviews should be read with care.", "info", "Insight")

# ------------------------------------------------------------------ correlations
with t6:
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True)
    nums = ["stars", "word_count", "text_length", "title_length", "exclamation_count", "caps_ratio"]
    corr = df[nums].corr(method=method)
    ui.show(charts.heatmap(corr, f"{method.capitalize()} correlation", fmt=".2f", scale="RdBu_r", zmid=0, height=470), key="e_corr")
    ui.callout("word_count and text_length are almost identical, so only word_count goes into the model. "
               "No numeric feature has a strong link to the stars, so the review words carry most of the signal.", "info", "Insight")
