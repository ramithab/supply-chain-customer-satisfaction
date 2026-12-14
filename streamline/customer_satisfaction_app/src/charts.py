"""Plotly charts in one consistent style."""
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui import CAT_COLORS, STAR_COLORS, TEAL, TOPIC_COLORS

GRID = "rgba(148,163,184,0.14)"
FONT = "Inter, Segoe UI, Helvetica, Arial, sans-serif"
STAR_SCALE = [[0, "#F43F5E"], [0.25, "#FB923C"], [0.5, "#FACC15"], [0.75, "#A3E635"], [1, "#34D399"]]
SEQ_TEAL = [[0, "#0F1B33"], [0.5, "#0F5F5A"], [1, "#14A89A"]]


def style(fig, height=380, title=None, legend=True):
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color="#CBD5E1", size=13), height=height,
        margin=dict(l=8, r=8, t=56 if title else 18, b=8),
        title=dict(text=title, x=0.01, font=dict(size=16, color="#E6EDF7")) if title else None,
        hoverlabel=dict(bgcolor="#0F172A", font_size=13), showlegend=legend,
        legend=dict(orientation="h", y=-0.18, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def star_bar(counts, title=None):
    pct = counts / counts.sum() * 100
    fig = go.Figure(go.Bar(
        x=[f"{s} ★" for s in counts.index], y=counts.values,
        marker_color=[STAR_COLORS[s] for s in counts.index],
        text=[f"{v:,}<br>{p:.1f}%" for v, p in zip(counts.values, pct)], textposition="outside",
        hovertemplate="%{x}: %{y:,} reviews<extra></extra>"))
    fig.update_yaxes(title="Number of reviews", range=[0, counts.max() * 1.18])
    return style(fig, 380, title, legend=False)


def hbar(series, title=None, color=TEAL, fmt="{:.2f}", height=None, xrange=None):
    s = series.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=color,
                           text=[fmt.format(v) for v in s.values], textposition="outside", cliponaxis=False))
    if xrange:
        fig.update_xaxes(range=xrange)
    return style(fig, height or max(300, 34 * len(s) + 80), title, legend=False)


def heatmap(df, title=None, fmt=".1f", scale=SEQ_TEAL, height=None, zmid=None, xlabel=None, ylabel=None):
    fig = go.Figure(go.Heatmap(
        z=df.values, x=list(df.columns), y=list(df.index), colorscale=scale, zmid=zmid,
        text=df.round(2).astype(str).values if fmt is None else np.vectorize(lambda v: format(v, fmt))(df.values),
        texttemplate="%{text}", textfont=dict(color="#F8FAFC"), hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>",
        colorbar=dict(thickness=12)))
    fig.update_yaxes(autorange="reversed", title=ylabel)
    fig.update_xaxes(title=xlabel, side="bottom")
    return style(fig, height or max(320, 44 * len(df) + 110), title, legend=False)


def topic_color_map(names):
    return {n: TOPIC_COLORS[i % len(TOPIC_COLORS)] for i, n in enumerate(names)}


def donut(labels, values, colors, title=None, height=340, center=None):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.62, marker=dict(colors=colors, line=dict(color="#0B1220", width=2)),
                           textinfo="percent", sort=False))
    if center:
        fig.add_annotation(text=center, x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#E6EDF7"))
    return style(fig, height, title)
