"""Look and feel: CSS, hero, KPI cards, callouts and a Plotly wrapper."""
import html as _html

import streamlit as st

# ------------------------------------------------------------------ palette
BG = "#0B1220"
SURFACE = "#121C33"
TEXT = "#E6EDF7"
MUTED = "#94A3B8"
TEAL = "#2DD4BF"
AMBER = "#FBBF24"
VIOLET = "#A78BFA"
ROSE = "#FB7185"
BLUE = "#60A5FA"
STAR_COLORS = {1: "#F43F5E", 2: "#FB923C", 3: "#FACC15", 4: "#A3E635", 5: "#34D399"}
CAT_COLORS = ["#2DD4BF", "#60A5FA", "#A78BFA", "#F472B6", "#FBBF24", "#34D399", "#FB923C", "#38BDF8", "#F87171"]
TOPIC_COLORS = ["#60A5FA", "#A78BFA", "#FBBF24", "#FB923C", "#F472B6", "#2DD4BF"]

CSS = f"""
<style>
.block-container {{ padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1280px; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0E1730 0%, #0B1220 100%); border-right: 1px solid rgba(148,163,184,0.12); }}
[data-testid="stHeader"] {{ background: transparent; }}

.hero {{ position: relative; overflow: hidden; border-radius: 24px; padding: 3rem 2.6rem 2.6rem 2.6rem; margin-bottom: 1.6rem;
  background: radial-gradient(900px 400px at 85% -10%, rgba(45,212,191,0.28), transparent 60%),
              radial-gradient(700px 380px at 0% 110%, rgba(167,139,250,0.30), transparent 60%),
              linear-gradient(135deg, #111B36 0%, #0D1730 100%);
  border: 1px solid rgba(148,163,184,0.18); box-shadow: 0 20px 60px rgba(0,0,0,0.35); animation: fadeUp .7s ease both; }}
.hero .eyebrow {{ text-transform: uppercase; letter-spacing: .18em; font-size: .78rem; color: {TEAL}; font-weight: 700; margin-bottom: .6rem; }}
.hero h1 {{ font-size: 2.7rem; line-height: 1.1; margin: 0 0 .8rem 0; font-weight: 800;
  background: linear-gradient(90deg, #FFFFFF 0%, #A7F3D0 55%, #C4B5FD 100%); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.hero p {{ color: #B6C2D6; font-size: 1.12rem; max-width: 760px; margin: 0 0 1.2rem 0; }}
.badge {{ display: inline-block; padding: .32rem .8rem; margin: 0 .45rem .45rem 0; border-radius: 999px; font-size: .82rem; font-weight: 600;
  background: rgba(45,212,191,0.12); color: #7FEBDD; border: 1px solid rgba(45,212,191,0.35); }}
.badge.violet {{ background: rgba(167,139,250,0.12); color: #D2C4FF; border-color: rgba(167,139,250,0.35); }}
.badge.amber {{ background: rgba(251,191,36,0.12); color: #FDE68A; border-color: rgba(251,191,36,0.35); }}

.page-title {{ margin-bottom: 1.2rem; animation: fadeUp .5s ease both; }}
.page-title .eyebrow {{ text-transform: uppercase; letter-spacing: .16em; font-size: .72rem; color: {TEAL}; font-weight: 700; }}
.page-title h1 {{ font-size: 2.1rem; margin: .15rem 0 .3rem 0; font-weight: 800; }}
.page-title p {{ color: {MUTED}; margin: 0; font-size: 1.02rem; max-width: 860px; }}

.kpi {{ background: linear-gradient(160deg, rgba(30,41,70,0.75), rgba(18,28,51,0.9)); border: 1px solid rgba(148,163,184,0.16);
  border-radius: 18px; padding: 1.05rem 1.15rem; height: 100%; min-height: 138px; position: relative; overflow: hidden; animation: fadeUp .6s ease both;
  transition: transform .2s ease, border-color .2s ease; }}
.kpi:hover {{ transform: translateY(-3px); border-color: rgba(45,212,191,0.55); }}
.kpi::before {{ content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--accent, {TEAL}); }}
.kpi .label {{ color: {MUTED}; font-size: .78rem; text-transform: uppercase; letter-spacing: .1em; font-weight: 600; }}
.kpi .value {{ font-size: 2rem; font-weight: 800; color: #FFFFFF; line-height: 1.15; margin-top: .2rem; }}
.kpi .sub {{ color: #9FB0C8; font-size: .84rem; margin-top: .15rem; }}
.kpi .icon {{ position: absolute; right: 14px; bottom: 12px; font-size: 1.5rem; opacity: .8; }}

.card {{ background: rgba(18,28,51,0.85); border: 1px solid rgba(148,163,184,0.16); border-radius: 18px; padding: 1.2rem 1.3rem; height: 100%; min-height: 190px; }}
    .card.short {{ min-height: 0; }}
.card h4 {{ margin: 0 0 .4rem 0; font-size: 1.05rem; }}
.card p, .card li {{ color: #B6C2D6; font-size: .95rem; }}
.card .step {{ display: inline-flex; align-items: center; justify-content: center; width: 30px; height: 30px; border-radius: 50%;
  background: rgba(45,212,191,0.15); color: {TEAL}; font-weight: 800; margin-bottom: .5rem; border: 1px solid rgba(45,212,191,0.4); }}

.callout {{ border-radius: 14px; padding: .9rem 1.1rem; margin: .6rem 0 1rem 0; border: 1px solid; font-size: .96rem; }}
.callout .t {{ font-weight: 700; margin-bottom: .15rem; }}
.callout.tall {{ min-height: 128px; }}
.callout.info {{ background: rgba(96,165,250,0.09); border-color: rgba(96,165,250,0.35); }}
.callout.good {{ background: rgba(45,212,191,0.09); border-color: rgba(45,212,191,0.35); }}
.callout.warn {{ background: rgba(251,191,36,0.09); border-color: rgba(251,191,36,0.4); }}

.section-h {{ margin: 1.6rem 0 .5rem 0; }}
.section-h h3 {{ margin: 0; font-size: 1.35rem; font-weight: 750; }}
.section-h p {{ margin: .15rem 0 0 0; color: {MUTED}; font-size: .95rem; }}

.stars-big {{ font-size: 2.2rem; letter-spacing: .15em; }}
.pred-box {{ text-align: center; border-radius: 22px; padding: 1.6rem 1rem; border: 1px solid rgba(148,163,184,0.2);
  background: radial-gradient(500px 220px at 50% 0%, rgba(45,212,191,0.18), transparent 70%), rgba(18,28,51,0.9); }}
.pred-box .num {{ font-size: 4.2rem; font-weight: 850; line-height: 1; }}
.pred-box .cap {{ color: {MUTED}; font-size: .9rem; margin-top: .3rem; }}
.hl {{ line-height: 2.0; font-size: 1.02rem; background: rgba(18,28,51,0.85); border: 1px solid rgba(148,163,184,0.16);
  border-radius: 14px; padding: 1rem 1.2rem; }}
.hl span.w {{ border-radius: 6px; padding: 2px 4px; margin: 0 1px; }}

div[data-testid="stTabs"] button[role="tab"] {{ font-weight: 650; }}
div[data-testid="stPlotlyChart"] {{ border-radius: 16px; }}
@keyframes fadeUp {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}
@media (max-width: 760px) {{ .hero h1 {{ font-size: 1.9rem; }} .hero {{ padding: 2rem 1.3rem; }} .kpi .value {{ font-size: 1.6rem; }} }}
</style>
"""


def inject_css():
    st.html(CSS)


def page_title(eyebrow, title, subtitle=""):
    st.html(f'<div class="page-title"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p></div>')


def hero(eyebrow, title, subtitle, badges):
    pills = "".join(f'<span class="badge {c}">{_html.escape(t)}</span>' for t, c in badges)
    st.html(f'<div class="hero"><div class="eyebrow">{eyebrow}</div><h1>{title}</h1><p>{subtitle}</p>{pills}</div>')


def kpi_html(label, value, sub="", icon="", accent=TEAL):
    return (f'<div class="kpi" style="--accent:{accent}"><div class="icon">{icon}</div>'
            f'<div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>')


def kpi_row(items):
    """items: list of dicts(label, value, sub, icon, accent)."""
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.html(kpi_html(it["label"], it["value"], it.get("sub", ""), it.get("icon", ""), it.get("accent", TEAL)))


def section(title, subtitle=""):
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.html(f'<div class="section-h"><h3>{title}</h3>{sub}</div>')


def callout(text, kind="info", title="", tall=False):
    t = f'<div class="t">{title}</div>' if title else ""
    extra = " tall" if tall else ""
    st.html(f'<div class="callout {kind}{extra}">{t}{text}</div>')


def card(title, body, step=None, short=False):
    s = f'<div class="step">{step}</div><br>' if step is not None else ""
    return f'<div class="card{" short" if short else ""}">{s}<h4>{title}</h4>{body}</div>'


def show(fig, key=None):
    """Show a Plotly figure full width, without Streamlit's own theme override."""
    try:
        st.plotly_chart(fig, width="stretch", theme=None, key=key, config={"displaylogo": False})
    except TypeError:  # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True, theme=None, key=key, config={"displaylogo": False})


def df_show(df, **kw):
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)
