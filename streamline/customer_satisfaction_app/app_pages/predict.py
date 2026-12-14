import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import charts, data, explain, nlp, ui

m = data.load_metrics()
model = data.load_model()
res = data.load_test()
mae = m["final"]["mae"]

ui.page_title("Interactive prediction", "Predict a Rating",
              "Paste or write a customer review. The trained model estimates the star rating and shows which words drove the result.")

DEFAULT_TITLE = "Parcel never arrived"
DEFAULT_REVIEW = ("I ordered two weeks ago and the parcel has still not arrived. I emailed customer service twice and "
                  "nobody replied. Very disappointed, I want a refund.")
st.session_state.setdefault("p_title", DEFAULT_TITLE)
st.session_state.setdefault("p_review", DEFAULT_REVIEW)
st.session_state.setdefault("p_truth", None)


def load_example(star):
    pool = res[res["stars"] == star]
    row = pool.sample(1).iloc[0]
    st.session_state.p_title, st.session_state.p_review = row["title"], row["review"]
    st.session_state.p_truth = (int(row["stars"]), row["company"])


def stars_text(x):
    full = int(round(x))
    return "★" * full + "☆" * (5 - full)


tab_single, tab_batch = st.tabs(["Single review", "Many reviews (CSV)"])

with tab_single:
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown("**Try a real review from the test set**")
        cols = st.columns(5)
        for s, col in zip(range(1, 6), cols):
            col.button(f"{s} ★", key=f"ex{s}", on_click=load_example, args=(s,), width="stretch")
        st.text_input("Title (optional)", key="p_title", on_change=lambda: st.session_state.update(p_truth=None))
        st.text_area("Review", key="p_review", height=170, on_change=lambda: st.session_state.update(p_truth=None))
        st.caption("The text goes through the same cleaning and features as in the project, then through the saved model.")

    review, title = st.session_state.p_review, st.session_state.p_title
    with right:
        if not review.strip():
            st.info("Write a review on the left to get a prediction.")
            st.stop()
        feats = nlp.build_features(title, review)
        raw = float(model.predict(feats)[0])
        pred = float(np.clip(raw, 1, 5))
        color = ui.STAR_COLORS[int(np.clip(round(pred), 1, 5))]
        st.html(f'<div class="pred-box"><div class="cap">Estimated rating</div>'
                f'<div class="num" style="color:{color}">{pred:.2f}</div>'
                f'<div class="stars-big" style="color:{color}">{stars_text(pred)}</div>'
                f'<div class="cap">Typical error on unseen companies: ±{mae:.2f} stars (test average)</div></div>')
        if st.session_state.p_truth:
            t, comp = st.session_state.p_truth
            st.caption(f"Real review from **{comp}**. The customer gave **{t} ★**. This review was not used to train the model.")
        gauge = go.Figure(go.Indicator(mode="gauge", value=pred, gauge=dict(
            axis=dict(range=[1, 5], tickvals=[1, 2, 3, 4, 5]), bar=dict(color="rgba(255,255,255,0.9)", thickness=0.18),
            bgcolor="rgba(0,0,0,0)", borderwidth=0,
            steps=[dict(range=[1 + i, 2 + i], color=ui.STAR_COLORS[i + 1]) for i in range(4)])))
        ui.show(charts.style(gauge, 190, legend=False).update_layout(margin=dict(l=30, r=30, t=25, b=25)), key="gauge")

    intercept, table = explain.contributions(model, feats)
    assert abs(intercept + table["contribution"].sum() - raw) < 1e-6

    ui.section("Why this rating?", "Ridge is linear: the estimate is a starting value plus the contribution of each word and feature.")
    c1, c2 = st.columns([1.1, 1], gap="large")
    with c1:
        st.markdown("**Words coloured by their effect** (green raises the rating, red lowers it)")
        st.html(f'<div class="hl">{explain.highlight_html(feats.iloc[0]["text"], table)}</div>')
        f0 = feats.iloc[0]
        st.caption(f"Model inputs: {int(f0['word_count'])} words · title length {int(f0['title_length'])} · "
                   f"{int(f0['exclamation_count'])} exclamation mark(s)")
    with c2:
        top = table.head(7)
        rest = table["contribution"].sum() - top["contribution"].sum()
        labels = ["Starting value"] + [("“" + f + "”") if k == "word" else f for f, k in zip(top["feature"], top["kind"])] + ["Other terms", "Raw estimate"]
        vals = [intercept] + top["contribution"].tolist() + [rest, None]
        wf = go.Figure(go.Waterfall(
            x=labels, y=vals, measure=["absolute"] + ["relative"] * (len(top) + 1) + ["total"],
            increasing=dict(marker=dict(color=ui.TEAL)), decreasing=dict(marker=dict(color=ui.ROSE)),
            totals=dict(marker=dict(color=ui.AMBER)), connector=dict(line=dict(color="rgba(148,163,184,0.4)")),
            text=[f"{intercept:.2f}"] + [f"{v:+.2f}" for v in top["contribution"]] + [f"{rest:+.2f}", f"{raw:.2f}"], textposition="outside"))
        wf.update_yaxes(title="Rating")
        wf.update_xaxes(tickangle=-35)
        ui.show(charts.style(wf, 460, "How the estimate is built", legend=False).update_layout(margin=dict(b=90)), key="waterfall")
    if abs(raw - pred) > 1e-9:
        st.caption(f"The raw model value is {raw:.2f}. It is limited to the range 1 to 5, as in the evaluation.")

    # complaint topic for negative reviews
    if pred <= 2.5:
        topic = data.load_topic_model()
        mat = topic["vectorizer"].transform([feats.iloc[0]["text"]])
        if mat.nnz > 0:
            w = topic["nmf"].transform(mat)[0]
            share = pd.Series(w / w.sum() * 100 if w.sum() > 0 else w, index=[topic["names"][i + 1] for i in range(len(w))])
            ui.section("Which complaint topic does it resemble?",
                       "The topic model was learned from 1 and 2 star reviews. Topic names are our interpretation of recurring word patterns.")
            ui.show(charts.hbar(share, None, ui.VIOLET, "{:.0f}%", height=300, xrange=[0, 110]), key="p_topic")
    else:
        st.caption("Complaint topics are shown only for reviews estimated at 2.5 stars or lower, because the topic model learned from 1 and 2 star reviews.")

    ui.callout("The model can help <b>prioritise reviews for further inspection</b> by estimating their likely star ratings. "
               "However, predicted ratings should not replace the actual customer ratings. Word effects are associations, not causes.", "warn")

with tab_batch:
    st.markdown("Upload a CSV with a **`review`** column (and optionally **`title`**). The model scores up to 5,000 rows.")
    sample = pd.DataFrame({"title": ["Great service", "Never arrived"], "review": ["Fast delivery and the item is perfect, thank you!",
                                                                                "Still waiting after three weeks, no reply from anyone."]})
    st.download_button("Download a template CSV", sample.to_csv(index=False).encode("utf-8"), "template_reviews.csv", "text/csv",
                       icon=":material/description:")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        try:
            raw_df = pd.read_csv(up)
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
            st.stop()
        if "review" not in raw_df.columns:
            st.error("The file needs a column named `review`.")
        else:
            raw_df = raw_df.head(5000).copy()
            if "title" not in raw_df.columns:
                raw_df["title"] = ""
            with st.spinner("Scoring reviews..."):
                feats_all = nlp.build_features_frame(raw_df["title"], raw_df["review"])
                raw_df["predicted_rating"] = np.clip(model.predict(feats_all), 1, 5).round(2)
                raw_df["rounded_rating"] = raw_df["predicted_rating"].round().astype(int)
            k1, k2, k3 = st.columns(3)
            k1.metric("Reviews scored", f"{len(raw_df):,}")
            k2.metric("Average predicted rating", f"{raw_df['predicted_rating'].mean():.2f}")
            k3.metric("Estimated ≤ 2 stars", f"{(raw_df['predicted_rating'] <= 2.5).mean() * 100:.0f}%")
            cnt = raw_df["rounded_rating"].value_counts().reindex(range(1, 6), fill_value=0)
            ui.show(charts.star_bar(cnt, "Estimated ratings (rounded)"), key="batch_bar")
            ui.df_show(raw_df.sort_values("predicted_rating").head(200), hide_index=True)
            st.download_button("Download predictions (CSV)", raw_df.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv",
                               icon=":material/download:", type="primary")
