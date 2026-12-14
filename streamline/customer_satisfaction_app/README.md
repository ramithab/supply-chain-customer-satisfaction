# Customer Satisfaction Lab (Streamlit app)

Interactive app for the project "Supply Chain – Customer Satisfaction":
predict Trustpilot star ratings from review text (TF-IDF + Ridge regression) and find complaint topics (NMF).

## Run

```bash
pip install -r requirements.txt
streamlit run app.py
```

The `artifacts/` folder already contains the trained model, data and results, so the app starts immediately.

## If the model cannot be loaded (different scikit-learn version)

Rebuild the artifacts once with your own environment. You need the original Kaggle file:

```bash
python build_artifacts.py --csv path/to/trustpilot_reviews_2005.csv
```

The script repeats the notebook pipeline (about one minute) and **checks that the results match the notebook**
(33,396 reviews, 435 companies, 26,795 / 6,601 split, average error 0.632, RMSE 0.822, 36.0% product-disappointment topic).
It stops with an error if anything differs.

## Structure

```
app.py                  entry point, navigation, sidebar
build_artifacts.py      notebook pipeline -> artifacts/
app_pages/              home, journey, explore, models, predict, topics, downloads
src/nlp.py              clean_text and features (identical to the notebook)
src/explain.py          word contributions for one prediction
src/data.py             cached loading
src/charts.py, ui.py    chart style, CSS, KPI cards
src/project_config.py   keyword lists copied from the notebook
artifacts/              model.joblib, reviews, test predictions, coefficients, topics, metrics
```

## Decisions kept from the project

- Goods categories only, product-based companies only (33,396 reviews, 435 companies)
- Model inputs: text, word_count, title_length, exclamation_count (text_length and caps_ratio not used)
- Split by company (80/20, random_state=42), cross-validation grouped by company, test set used once
- One model (TF-IDF + Ridge) compared with a baseline; 6 NMF topics
- Predicted ratings should not replace actual customer ratings; word weights and topics are associations, not causes
