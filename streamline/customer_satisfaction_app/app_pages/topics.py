import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src import charts, data, ui

m = data.load_metrics()
df = data.load_reviews()
tw = data.load_topic_words()
low = df[df["stars"] <= 2].copy()
names = [t["name"] for t in tw]
cmap = charts.topic_color_map(names)
share = (low["topic"].value_counts(normalize=True) * 100)

ui.page_title("Topic modelling · NMF", "Complaint Topics",
              f"What customers write about in {len(low):,} reviews with 1 or 2 stars. Six topics, found without labelling anything by hand.")
ui.callout("<b>Topic names are our interpretation of recurring word patterns.</b> Topic modelling shows what customers write about, "
           "not what caused their dissatisfaction. Each review is placed in its strongest topic only, and some topics overlap in meaning.",
           "warn", "How to read this page")

t1, t2, t3, t4, t5 = st.tabs(["Overview", "Topic explorer", "By category", "1 star vs 2 stars", "Recommendations"])

with t1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        s = share.sort_values()
        fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=[cmap[n] for n in s.index],
                               text=[f"{v:.1f}%" for v in s.values], textposition="outside", cliponaxis=False))
        fig.update_xaxes(range=[0, 45], title="% of low-rated reviews")
        ui.show(charts.style(fig, 400, "Share of each topic", legend=False), key="t_share")
    with c2:
        order = share.index.tolist()
        ui.show(charts.donut(order, share.values, [cmap[n] for n in order], "Topic mix", 400, center=f"{len(low):,}<br>reviews"), key="t_donut")
    general = share.get("General product disappointment", 0)
    ui.callout(f"Approximately <b>{100 - general:.0f}%</b> of low-rated reviews were assigned to topics related to delivery, order fulfilment, returns, refunds, "
               f"missing parcels and customer service. The remaining <b>{general:.0f}%</b> were assigned to a broader product-disappointment topic. "
               "These results indicate that supply-chain and service-related issues are prominent, although some topics overlap in meaning.", "good", "Conclusion")
    ui.section("How the topics were found", "NMF finds groups of words that often appear together in the same reviews.")
    st.markdown("- Only 1 and 2 star reviews are used. The stars are **not** used to find topics.\n"
                "- Common English words are removed. Words in fewer than 10 reviews, or in more than half of all reviews, are ignored.\n"
                "- Between 4 and 8 topics were compared by reading the top words. **6** gave clearly different topics that could each be named. "
                "This is a judgement from reading, so 5 or 7 would also be reasonable.")

with t2:
    pick = st.segmented_control("Topic", names, default=names[0], key="topic_pick") or names[0]
    t = next(x for x in tw if x["name"] == pick)
    c1, c2 = st.columns([1, 1.1])
    with c1:
        k = st.slider("Top words", 5, 15, 10)
        w = pd.Series(t["weights"][:k], index=t["words"][:k]).sort_values()
        fig = go.Figure(go.Bar(x=w.values, y=w.index, orientation="h", marker_color=cmap[pick]))
        ui.show(charts.style(fig, 40 * k + 90, f"Top words · {pick}", legend=False), key="t_words")
    with c2:
        sub = low[low["topic"] == pick]
        ui.kpi_row([dict(label="Reviews", value=f"{len(sub):,}", sub=f"{len(sub) / len(low) * 100:.1f}% of low-rated", accent=cmap[pick]),
                    dict(label="Average stars", value=f"{sub['stars'].mean():.2f}", accent=ui.AMBER)])
        st.markdown("**Example reviews**")
        if st.button("Show other examples", icon=":material/shuffle:"):
            st.session_state["t_seed"] = st.session_state.get("t_seed", 0) + 1
        ex = sub.sample(min(3, len(sub)), random_state=st.session_state.get("t_seed", 1))
        for _, r in ex.iterrows():
            with st.container(border=True):
                st.html(f"<b>{html.escape(str(r['title']).strip())}</b> · {r['stars']} ★")
                st.caption(f"{r['company']} · {r['category']}")
                st.text(r["review"][:380] + ("…" if len(r["review"]) > 380 else ""))

with t3:
    ct = pd.crosstab(low["category"], low["topic"], normalize="index") * 100
    ct = ct[names]
    ui.show(charts.heatmap(ct, "Share of each topic within a category's low-rated reviews (%)", fmt=".1f", height=440), key="t_cat")
    deliv = ct["Late delivery"].sort_values(ascending=False)
    prod = ct["General product disappointment"].sort_values(ascending=False)
    ui.callout(f"The late-delivery topic has the highest share in <b>{deliv.index[0]}</b> ({deliv.iloc[0]:.1f}%), then <b>{deliv.index[1]}</b> ({deliv.iloc[1]:.1f}%). "
               f"General product disappointment is highest in <b>{prod.index[0]}</b> ({prod.iloc[0]:.1f}%). "
               "These are differences in how reviews were assigned to topics. The data cannot explain why they differ.", "info", "Insight")

with t4:
    ct = pd.crosstab(low["stars"], low["topic"], normalize="index")[names] * 100
    fig = go.Figure()
    for n in names:
        fig.add_bar(name=n, y=[f"{s} ★" for s in ct.index], x=ct[n], orientation="h", marker_color=cmap[n],
                    text=[f"{v:.1f}%" for v in ct[n]], textposition="inside")
    fig.update_layout(barmode="stack"); fig.update_xaxes(title="% of reviews", range=[0, 100])
    ui.show(charts.style(fig, 330, "Topic mix of 1-star and 2-star reviews"), key="t_star")
    cs = ct["Poor customer service"]
    ui.callout(f"Poor customer service appears more frequently among 1-star reviews (<b>{cs.loc[1]:.1f}%</b>) than among 2-star reviews (<b>{cs.loc[2]:.1f}%</b>). "
               "This suggests that service-related problems are an important area to investigate when examining the most negative reviews. "
               f"General product disappointment shows the opposite pattern ({ct.loc[1, 'General product disappointment']:.1f}% of 1-star and "
               f"{ct.loc[2, 'General product disappointment']:.1f}% of 2-star reviews).", "good", "Insight")

with t5:
    st.markdown("The topics suggest areas that a retailer **could investigate**. They show what customers write about in low-rated reviews. "
                "They do not prove what caused the dissatisfaction, so each point is a suggestion to check, not a confirmed fix.")
    recs = {
        "General product disappointment": "Compare product photos, descriptions and size guides with the real item, and review feedback on product quality.",
        "Late delivery": "Check whether the delivery times shown to customers are realistic, especially in the categories where this topic is larger.",
        "Poor customer service": "Look at how fast customers receive a reply, particularly for the most negative (1-star) reviews, where this topic is more frequent.",
        "Order delayed or cancelled": "Check whether stock levels on the website match the real stock, and whether customers are told early when an item is not available.",
        "Wrong item, returns and refunds": "Review picking and packing accuracy and the time needed to process refunds.",
        "Parcel not received": "Review tracking information, address checks and how missing-parcel claims are handled.",
    }
    cols = st.columns(2)
    for i, n in enumerate(share.index):
        with cols[i % 2]:
            st.html(ui.card(f"{n} · {share[n]:.1f}%", f"<p>{recs[n]}</p>"))
            st.write("")
