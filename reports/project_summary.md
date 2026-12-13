# Customer Satisfaction in Product Supply Chains: summary

Generated 2026-12-13 from the saved project results.

## Data
- Source: Kaggle, "Trustpilot Reviews 123k" (Trustpilot UK, 19 Dec 2024 to 7 Jan 2025)
- Selected: 9 goods categories, product-based companies only
- Analysed: 33,396 reviews from 435 companies
- Split by company: 26,795 training reviews (348 companies), 6,601 test reviews (87 companies), 0 companies in both

## Model: TF-IDF + Ridge regression
- Inputs: review text, word_count, title_length, exclamation_count
- Best settings: word groups (1, 2), alpha 1

| Metric (test set) | Baseline | Model |
|---|---|---|
| Average error (stars) | 1.284 | 0.632 |
| RMSE | 1.463 | 0.822 |
| R2 | -0.000 | 0.684 |
| Within 1 star (%) | 38.9 | 78.6 |

The model can help prioritise reviews for further inspection by estimating their likely star ratings.
However, predicted ratings should not replace the actual customer ratings.
Word weights are associations learned by the model, not causes.

## Complaint topics (NMF, 11,857 reviews with 1 or 2 stars)
- General product disappointment: 36.0%
- Late delivery: 16.4%
- Poor customer service: 15.3%
- Order delayed or cancelled: 13.0%
- Wrong item, returns and refunds: 11.4%
- Parcel not received: 7.9%

Approximately 64% of low-rated reviews were assigned to topics related to delivery, order fulfilment, returns, refunds, missing parcels and customer service.
The remaining 36% were assigned to a broader product-disappointment topic.
Topic names are interpretations of recurring word patterns. Topic modelling does not prove the causes of dissatisfaction.

## Limitations
- No review dates, so changes over time and delivery times cannot be studied.
- Some star ratings do not match the review text. This limits any text model.
- Only Trustpilot UK reviews in English. The number of topics (6) was chosen by reading.
