"""Customer Satisfaction in Product Supply Chains: Streamlit app.  Run:  streamlit run app.py"""
import streamlit as st

st.set_page_config(page_title="Customer Satisfaction Lab", page_icon=":material/insights:", layout="wide",
                   initial_sidebar_state="expanded")

from src import data, ui  # noqa: E402

ui.inject_css()

if not data.artifacts_ready():
    st.error("The saved model and data files are missing.")
    st.code("python build_artifacts.py --csv path/to/trustpilot_reviews_2005.csv", language="bash")
    st.caption("This re-runs the notebook pipeline once (about one minute) and fills the artifacts folder.")
    st.stop()

try:
    data.load_model()
except Exception as exc:  # most often a scikit-learn version difference
    st.error("The saved model could not be loaded. This usually means a different scikit-learn version.")
    st.code("python build_artifacts.py --csv path/to/trustpilot_reviews_2005.csv", language="bash")
    st.caption(f"Technical detail: {exc}")
    st.stop()

pages = {
    "Project": [
        st.Page("app_pages/home.py", title="Overview", icon=":material/home:", default=True),
        st.Page("app_pages/journey.py", title="Data Journey", icon=":material/account_tree:"),
        st.Page("app_pages/explore.py", title="Explore the Data", icon=":material/bar_chart:"),
    ],
    "Machine learning": [
        st.Page("app_pages/models.py", title="Model & Results", icon=":material/model_training:"),
        st.Page("app_pages/predict.py", title="Predict a Rating", icon=":material/auto_awesome:"),
        st.Page("app_pages/topics.py", title="Complaint Topics", icon=":material/forum:"),
    ],
    "Export": [
        st.Page("app_pages/downloads.py", title="Downloads", icon=":material/download:"),
    ],
}

with st.sidebar:
    st.html('<div style="padding:.2rem 0 .6rem 0"><div style="font-size:1.25rem;font-weight:800;'
            'background:linear-gradient(90deg,#fff,#7FEBDD);-webkit-background-clip:text;color:transparent">'
            'Customer Satisfaction Lab</div>'
            '<div style="color:#94A3B8;font-size:.82rem">Supply chain reviews, rated by a model</div></div>')

nav = st.navigation(pages)

with st.sidebar:
    m = data.load_metrics()
    st.divider()
    st.caption(f"Data: Trustpilot Reviews 123k (Kaggle)  \nModel: TF-IDF + Ridge  \n"
               f"Test error: {m['final']['mae']:.2f} stars on {m['split']['test_companies']} unseen companies")

nav.run()
