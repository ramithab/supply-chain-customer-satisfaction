"""
Re-runs the project pipeline from the raw Kaggle CSV and saves everything the app needs.

    python build_artifacts.py --csv path/to/trustpilot_reviews_2005.csv

Every step follows the project notebook (section numbers in the comments).
The app itself never retrains: it only loads what this script saves.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import project_config as cfg
from src.nlp import clean_text

OUT = Path(__file__).parent / "artifacts"
OUT.mkdir(exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--csv", default="trustpilot_reviews_2005.csv")
args = parser.parse_args()
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:5.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 2.1 load
df = pd.read_csv(args.csv)
log(f"raw data {df.shape}")
raw_info = {
    "raw_reviews": int(len(df)),
    "raw_companies": int(df["company"].nunique()),
    "raw_categories": int(df["category"].nunique()),
}
category_table = (
    df.groupby("category").agg(reviews=("review", "size"), companies=("company", "nunique"))
    .reset_index().sort_values("reviews", ascending=False)
)
category_table["selected"] = category_table["category"].isin(cfg.GOODS)
category_table.to_csv(OUT / "category_selection.csv", index=False)

# ------------------------------------------------------------------ 2.5 category selection
df_selected = df[df["category"].isin(cfg.GOODS)].copy()
raw_info["selected_reviews"] = int(len(df_selected))
raw_info["selected_companies"] = int(df_selected["company"].nunique())

# ------------------------------------------------------------------ 2.6 / 2.7 company classification
company = df_selected[["category", "company", "description"]].drop_duplicates(subset=["company"]).copy()
company["description_lower"] = company["description"].fillna("").str.lower()


def score(desc, words):
    return sum(k in desc for k in words)


def classify(p, s):
    if p > 0 and s > 0:
        return "Mixed"
    if p > 0:
        return "Product-based"
    if s > 0:
        return "Service-based"
    return "Unclear"


def classify_with(prod_words, serv_words):
    p = company["description_lower"].apply(lambda d: score(d, prod_words))
    s = company["description_lower"].apply(lambda d: score(d, serv_words))
    return p, s, [classify(a, b) for a, b in zip(p, s)]


_, _, initial = classify_with(cfg.PRODUCT_KEYWORDS, cfg.SERVICE_KEYWORDS)
upd_p = cfg.PRODUCT_KEYWORDS + cfg.ADDITIONAL_PRODUCT_KEYWORDS
upd_s = cfg.SERVICE_KEYWORDS + cfg.ADDITIONAL_SERVICE_KEYWORDS
p, s, refined = classify_with(upd_p, upd_s)
company["product_score"], company["service_score"], company["business_type"] = p, s, refined
raw_info["classification_initial"] = pd.Series(initial).value_counts().to_dict()
raw_info["classification_refined"] = pd.Series(refined).value_counts().to_dict()
company["description"] = company["description"].fillna("").str[:220]
company[["category", "company", "description", "product_score", "service_score", "business_type"]].to_csv(
    OUT / "company_classification.csv", index=False)

# ------------------------------------------------------------------ 2.8 keep product-based only
keep = company.loc[company["business_type"] == "Product-based", "company"].unique()
df_product = df_selected[df_selected["company"].isin(keep)].copy()
assert df_product.shape[0] == 33396 and df_product["company"].nunique() == 435, "does not match the notebook"
log(f"product-based reviews {df_product.shape}, companies {df_product['company'].nunique()}")

# ------------------------------------------------------------------ 3.1 to 3.4 cleaning
df_clean = df_product.copy()
df_clean["title_clean"] = df_clean["title"].apply(clean_text)
df_clean["review_clean"] = df_clean["review"].apply(clean_text)
df_clean["text"] = (df_clean["title_clean"] + " " + df_clean["review_clean"]).str.strip()
df_text = df_clean.loc[~df_clean["text"].str.strip().eq("")].copy()

# ------------------------------------------------------------------ 3.6 / 3.7 features
df_text["word_count"] = df_text["text"].apply(lambda x: len(x.split()))
df_text["text_length"] = df_text["text"].str.len()
df_text["title_length"] = df_text["title_clean"].str.len()
df_text["exclamation_count"] = df_text["review"].str.count("!")
df_text["caps_ratio"] = df_text["review"].apply(lambda t: sum(1 for ch in t if ch.isupper()) / max(len(t), 1))
df_text = df_text.drop(columns=["title_clean", "review_clean"])

# ------------------------------------------------------------------ 4.1 inputs, 4.2 split by company
text_col = "text"
num_cols = ["word_count", "title_length", "exclamation_count"]
feature_cols = [text_col] + num_cols
X, y = df_text[feature_cols].copy(), df_text["stars"]

all_companies = pd.Series(df_text["company"].unique())
test_companies = all_companies.sample(frac=0.2, random_state=42)
test = df_text[df_text["company"].isin(test_companies)].copy()
train = df_text[~df_text["company"].isin(test_companies)].copy()
X_train, y_train, X_test, y_test = X.loc[train.index], y.loc[train.index], X.loc[test.index], y.loc[test.index]
assert len(train) == 26795 and len(test) == 6601, "split does not match the notebook"
df_text["split"] = np.where(df_text["company"].isin(test_companies), "test", "train")


# ------------------------------------------------------------------ 4.3 to 4.7 model
def evaluate(y_true, y_pred):
    y_pred = np.clip(y_pred, 1, 5)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "within_1": float((np.abs(y_true - y_pred) <= 1).mean() * 100),
    }


baseline_value = float(y_train.mean())
baseline = evaluate(y_test.values, np.full(len(y_test), baseline_value))

preprocessor = ColumnTransformer([
    ("text", TfidfVectorizer(min_df=5, sublinear_tf=True), text_col),
    ("numbers", StandardScaler(), num_cols),
])
model = Pipeline([("prep", preprocessor), ("ridge", Ridge())])
param_grid = {"prep__text__ngram_range": [(1, 1), (1, 2)], "ridge__alpha": [1, 3, 10]}
search = GridSearchCV(model, param_grid, cv=GroupKFold(n_splits=3), scoring="neg_mean_absolute_error")
log("cross-validation (about a minute)...")
search.fit(X_train, y_train, groups=train["company"])
best_model = search.best_estimator_
cv_rows = [
    {"ngram": str(p["prep__text__ngram_range"]), "alpha": p["ridge__alpha"], "mae": float(-m)}
    for p, m in zip(search.cv_results_["params"], search.cv_results_["mean_test_score"])
]
test_pred = np.clip(best_model.predict(X_test), 1, 5)
final = evaluate(y_test.values, test_pred)
log(f"test: {final}")
assert round(final["mae"], 3) == 0.632 and round(final["rmse"], 3) == 0.822, "model does not match the notebook"

# ------------------------------------------------------------------ 4.8 error analysis table
results = test[["category", "company", "title", "review", "stars", "text_length"]].copy()
results["predicted"] = test_pred
results["error"] = (results["predicted"] - results["stars"]).abs()
results.to_csv(OUT / "test_predictions.csv.gz", index=True, index_label="row_id")

# ------------------------------------------------------------------ 4.9 coefficients
names = best_model.named_steps["prep"].get_feature_names_out()
coef = pd.DataFrame({"feature": names, "coefficient": best_model.named_steps["ridge"].coef_})
coef["kind"] = np.where(coef["feature"].str.startswith("text__"), "word", "numeric")
coef["feature"] = coef["feature"].str.replace("text__", "", regex=False).str.replace("numbers__", "", regex=False)
coef.to_csv(OUT / "coefficients.csv", index=False)

# ------------------------------------------------------------------ 5 topics (NMF)
low = df_text[df_text["stars"] <= 2].copy()
topic_vec = TfidfVectorizer(stop_words="english", min_df=10, max_df=0.5)
topic_matrix = topic_vec.fit_transform(low["text"])
nmf = NMF(n_components=6, random_state=42, init="nndsvd", max_iter=400)
nmf.fit(topic_matrix)
low["topic"] = nmf.transform(topic_matrix).argmax(axis=1) + 1
topic_names = {1: "General product disappointment", 2: "Order delayed or cancelled", 3: "Late delivery",
               4: "Wrong item, returns and refunds", 5: "Poor customer service", 6: "Parcel not received"}
low["topic_name"] = low["topic"].map(topic_names)
share = (low["topic_name"].value_counts(normalize=True) * 100).round(1)
assert share["General product disappointment"] == 36.0, "topics do not match the notebook"
words = np.array(topic_vec.get_feature_names_out())
topic_words = []
for i, comp in enumerate(nmf.components_):
    top = comp.argsort()[::-1][:15]
    topic_words.append({"topic": i + 1, "name": topic_names[i + 1],
                        "words": words[top].tolist(), "weights": comp[top].round(4).tolist()})
json.dump(topic_words, open(OUT / "topic_words.json", "w"), indent=1)
joblib.dump({"vectorizer": topic_vec, "nmf": nmf, "names": topic_names}, OUT / "topic_model.joblib", compress=3)

df_text["topic"] = low["topic_name"]
keep_cols = ["category", "company", "title", "review", "stars", "word_count", "text_length", "title_length",
             "exclamation_count", "caps_ratio", "split", "topic"]
df_text[keep_cols].to_csv(OUT / "reviews.csv.gz", index=True, index_label="row_id")

# ------------------------------------------------------------------ save model + metrics
joblib.dump(best_model, OUT / "model.joblib", compress=3)
metrics = {
    "info": raw_info,
    "split": {"train_reviews": len(train), "test_reviews": len(test),
              "train_companies": int(train["company"].nunique()), "test_companies": int(test["company"].nunique()),
              "companies_in_both": len(set(train["company"]) & set(test["company"]))},
    "baseline_value": baseline_value, "baseline": baseline, "final": final,
    "improvement_pct": (1 - final["mae"] / baseline["mae"]) * 100,
    "cv": cv_rows, "best_params": {"ngram": str(search.best_params_["prep__text__ngram_range"]),
                                    "alpha": search.best_params_["ridge__alpha"]},
    "features": {"inputs": feature_cols, "numeric": num_cols,
                 "dropped_from_model": ["text_length", "caps_ratio"]},
    "topic_share": share.to_dict(), "low_rated_reviews": int(len(low)),
    "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__},
}
json.dump(metrics, open(OUT / "metrics.json", "w"), indent=1)
log("done. artifacts saved to " + str(OUT))
