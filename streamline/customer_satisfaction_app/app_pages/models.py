import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import charts, data, ui

m = data.load_metrics()
res = data.load_test()
coef = data.load_coef()
f, b = m["final"], m["baseline"]

ui.page_title("Machine learning", "Model & Results",
              "One model, tested honestly: TF-IDF + Ridge regression, compared with a baseline, on companies it never saw.")

t1, t2, t3, t4, t5 = st.tabs(["Overview", "Cross-validation", "Predictions vs truth", "Error analysis", "What the model learned"])

# ------------------------------------------------------------------ overview
with t1:
    ui.kpi_row([
        dict(label="Average error", value=f"{f['mae']:.3f} ★", sub=f"baseline {b['mae']:.3f} · {m['improvement_pct']:.1f}% lower", icon="🎯"),
        dict(label="RMSE", value=f"{f['rmse']:.3f}", sub=f"baseline {b['rmse']:.3f}", icon="📐", accent=ui.BLUE),
        dict(label="R²", value=f"{f['r2']:.3f}", sub=f"baseline {abs(b['r2']):.2f}", icon="📈", accent=ui.VIOLET),
        dict(label="Within 1 star", value=f"{f['within_1']:.1f}%", sub=f"baseline {b['within_1']:.1f}%", icon="✅", accent=ui.AMBER),
    ])
    st.write("")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        metric_names = {"mae": "Average error (stars)", "rmse": "RMSE"}
        fig = go.Figure()
        keys = ["mae", "rmse"]
        fig.add_bar(name="Baseline (always predicts the average)", x=[metric_names[k] for k in keys], y=[b[k] for k in keys], marker_color="#475569",
                    text=[f"{b[k]:.3f}" for k in keys], textposition="outside")
        fig.add_bar(name="TF-IDF + Ridge", x=[metric_names[k] for k in keys], y=[f[k] for k in keys], marker_color=ui.TEAL,
                    text=[f"{f[k]:.3f}" for k in keys], textposition="outside")
        fig.update_layout(barmode="group"); fig.update_yaxes(range=[0, 1.8], title="Error (lower is better)")
        ui.show(charts.style(fig, 380, "Errors on the test set (lower is better)"), key="m_err")
    with c2:
        fig = go.Figure()
        fig.add_bar(x=["Baseline", "TF-IDF + Ridge"], y=[b["within_1"], f["within_1"]], marker_color=["#475569", ui.TEAL],
                    text=[f"{b['within_1']:.1f}%", f"{f['within_1']:.1f}%"], textposition="outside")
        fig.update_yaxes(range=[0, 100], title="% of predictions")
        ui.show(charts.style(fig, 380, "Predictions within 1 star", legend=False), key="m_w1")

    ui.callout("The model can help <b>prioritise reviews for further inspection</b> by estimating their likely star ratings. "
               "However, predicted ratings should not replace the actual customer ratings.", "warn", "How to use it")

    ui.section("Why this model is a suitable choice", "Reasons, not a claim that it is the best possible model.")
    r1, r2, r3, r4 = st.columns(4)
    r1.html(ui.card("Fits text", "<p>Text becomes thousands of word columns, mostly zero. Linear models handle this well and train in seconds.</p>"))
    r2.html(ui.card("TF-IDF", "<p>Gives more weight to words that are frequent in a review but rare overall.</p>"))
    r3.html(ui.card("Ridge", "<p>Linear regression with a penalty on large weights. It stops the model memorising the training reviews.</p>"))
    r4.html(ui.card("Explainable", "<p>Every word has a weight, so the results can be explained to a retailer.</p>"))
    st.write("")
    with st.expander("Model settings and inputs"):
        st.markdown(
            f"- **Inputs:** review text (TF-IDF, words that appear in at least 5 reviews, stop words kept) and "
            f"{', '.join('`' + c + '`' for c in m['features']['numeric'])} (scaled)\n"
            f"- **Not used:** {', '.join('`' + c + '`' for c in m['features']['dropped_from_model'])}, `company`, `category`, `description`\n"
            f"- **Best settings from cross-validation:** word groups {m['best_params']['ngram']}, alpha = {m['best_params']['alpha']}\n"
            f"- **Baseline:** always predicts {m['baseline_value']:.2f} (the training average)\n"
            "- **Predictions** are limited to the range 1 to 5.")

# ------------------------------------------------------------------ CV
with t2:
    cv = pd.DataFrame(m["cv"])
    pivot = cv.pivot(index="ngram", columns="alpha", values="mae")
    pivot.index = ["Single words" if i == "(1, 1)" else "Words + word pairs" for i in pivot.index]
    pivot.columns = [f"alpha = {c}" for c in pivot.columns]
    c1, c2 = st.columns([1.2, 1])
    with c1:
        ui.show(charts.heatmap(pivot, "Cross-validation: average error in stars (lower is better)", fmt=".3f",
                               scale=[[0, "#34D399"], [0.5, "#FACC15"], [1, "#F43F5E"]], height=300), key="m_cv")
    with c2:
        best = cv.loc[cv["mae"].idxmin()]
        st.markdown("**How it works**")
        st.markdown("- The training set is split into 3 parts **by company**.\n- The model learns on 2 parts and is checked on the third. This repeats 3 times.\n"
                    "- The test set is **not** used here.\n- `alpha` is the strength of the Ridge penalty.")
        ui.callout(f"Best: <b>{'words + word pairs' if best['ngram'] == '(1, 2)' else 'single words'}</b>, alpha {best['alpha']} "
                   f"(error {best['mae']:.3f}). The best alpha is at the edge of the small grid, so a smaller alpha could also be tested, but the gain is likely small.", "good")
    cv_show = cv.rename(columns={"ngram": "Word groups", "alpha": "Alpha", "mae": "Average error (stars)"}).round(3)
    ui.df_show(cv_show, hide_index=True)

# ------------------------------------------------------------------ predictions vs truth
with t3:
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        for s in range(1, 6):
            fig.add_trace(go.Box(y=res.loc[res["stars"] == s, "predicted"], name=f"{s} ★", marker_color=ui.STAR_COLORS[s], boxmean=True))
        fig.update_yaxes(title="Predicted rating", range=[0.8, 5.2]); fig.update_xaxes(title="True star rating")
        ui.show(charts.style(fig, 420, "Predicted rating for each true rating", legend=False), key="m_box")
    with c2:
        rounded = np.rint(res["predicted"]).clip(1, 5).astype(int)
        ct = pd.crosstab(res["stars"], rounded, normalize="index") * 100
        ct = ct.reindex(index=range(1, 6), columns=range(1, 6), fill_value=0)
        ct.index = [f"True {i} ★" for i in ct.index]; ct.columns = [f"{c} ★" for c in ct.columns]
        ui.show(charts.heatmap(ct, "Where each true rating is predicted (row %, rounded)", fmt=".0f", height=420,
                               xlabel="Predicted (rounded)"), key="m_conf")
    mean_pred = res.groupby("stars")["predicted"].mean()
    ui.callout(f"The model pulls predictions towards the middle: the average prediction for 1-star reviews is <b>{mean_pred[1]:.2f}</b> and for 5-star reviews "
               f"<b>{mean_pred[5]:.2f}</b>. Extreme ratings are the hardest to predict exactly.", "info", "Insight")

# ------------------------------------------------------------------ error analysis
with t4:
    c1, c2 = st.columns(2)
    by_star = res.groupby("stars")["error"].agg(["mean", "size"])
    with c1:
        fig = go.Figure(go.Bar(x=[f"{s} ★" for s in by_star.index], y=by_star["mean"], marker_color=[ui.STAR_COLORS[s] for s in by_star.index],
                               text=[f"{v:.2f}" for v in by_star["mean"]], textposition="outside"))
        fig.update_yaxes(range=[0, 1.1], title="Average error (stars)")
        ui.show(charts.style(fig, 360, "Error by true star rating", legend=False), key="m_err_star")
    with c2:
        fig = go.Figure(go.Histogram(x=res["predicted"] - res["stars"], nbinsx=40, marker_color=ui.VIOLET))
        fig.update_xaxes(title="Prediction minus true rating (stars)"); fig.update_yaxes(title="Reviews")
        ui.show(charts.style(fig, 360, "Distribution of prediction errors", legend=False), key="m_err_hist")
    c3, c4 = st.columns(2)
    by_cat = res.groupby("category")["error"].mean().sort_values()
    with c3:
        ui.show(charts.hbar(by_cat, "Average error by category", ui.TEAL, "{:.2f}", xrange=[0, 0.85]), key="m_err_cat")
    with c4:
        q = pd.qcut(res["text_length"], 4, labels=["Shortest 25%", "25-50%", "50-75%", "Longest 25%"])
        by_len = res.groupby(q, observed=True)["error"].mean()
        fig = go.Figure(go.Bar(x=by_len.index.astype(str), y=by_len.values, marker_color=ui.BLUE, text=[f"{v:.2f}" for v in by_len.values], textposition="outside"))
        fig.update_yaxes(range=[0, 0.85], title="Average error (stars)")
        ui.show(charts.style(fig, 360, "Error by review length", legend=False), key="m_err_len")
    ui.callout(f"1-star reviews have the largest error (<b>{by_star.loc[1, 'mean']:.2f}</b> stars) and they matter most to a retailer. "
               f"Differences between categories ({by_cat.min():.2f} to {by_cat.max():.2f}) and review lengths are small, so no category needs its own model.", "info", "Insight")

    ui.section("The worst predictions", "Most of them are 1-star reviews whose text is positive.")
    n = st.slider("Number of reviews", 3, 20, 5)
    worst = res.nlargest(n, "error").copy()
    worst["review"] = worst["review"].str[:260]
    ui.df_show(worst[["stars", "predicted", "title", "review", "company"]].round(2), hide_index=True)
    ui.callout("A possible explanation is that the star does not match the text, for example because the wrong star was chosen. "
               "This cannot be proven from the data. The model reads words, so it cannot know why the customer chose 1 star. "
               "This sets a ceiling on how well any text model can perform.", "warn")

# ------------------------------------------------------------------ coefficients
with t5:
    ui.callout("Weights show <b>associations the model learned</b> from the data, not causes. A word with a negative weight does not prove that the word, "
               "or the problem it describes, makes customers give fewer stars.", "warn", "Read with care")
    words = coef[coef["kind"] == "word"].copy()
    n = st.slider("Words per side", 5, 30, 15)
    top_up, top_down = words.nlargest(n, "coefficient"), words.nsmallest(n, "coefficient")
    plot = pd.concat([top_down, top_up]).sort_values("coefficient")
    fig = go.Figure(go.Bar(x=plot["coefficient"], y=plot["feature"], orientation="h",
                           marker_color=[ui.ROSE if v < 0 else ui.TEAL for v in plot["coefficient"]],
                           text=[f"{v:+.2f}" for v in plot["coefficient"]], textposition="outside", cliponaxis=False))
    ui.show(charts.style(fig, max(480, 24 * len(plot) + 80), "Words with the strongest weight on the predicted rating", legend=False), key="m_coef")
    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("**Numeric features**")
        num = coef[coef["kind"] == "numeric"][["feature", "coefficient"]].round(3)
        ui.df_show(num, hide_index=True)
        st.caption("These weights are small. In this linear model `exclamation_count` adds almost nothing.")
    with c2:
        st.markdown("**Look up a word or phrase**")
        q = st.text_input("Type a word", placeholder="e.g. refund, will not, fast", label_visibility="collapsed")
        if q:
            hit = words[words["feature"].str.contains(q.strip().lower(), regex=False)].copy()
            hit["abs"] = hit["coefficient"].abs()
            ui.df_show(hit.sort_values("abs", ascending=False).head(15)[["feature", "coefficient"]].round(2), hide_index=True)
            if hit.empty:
                st.caption("Not in the vocabulary (words need to appear in at least 5 reviews).")
