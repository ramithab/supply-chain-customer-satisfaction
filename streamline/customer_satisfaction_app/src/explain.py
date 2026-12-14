"""Explain one prediction: which words pushed the rating up or down."""
import html
import re

import numpy as np
import pandas as pd
from scipy import sparse


def contributions(model, feats):
    """Return (intercept, table of feature contributions) for one prepared row. Ridge is linear, so
    prediction = intercept + sum(weight * value)."""
    prep, ridge = model.named_steps["prep"], model.named_steps["ridge"]
    row = sparse.csr_matrix(prep.transform(feats))
    names = prep.get_feature_names_out()
    idx = row.indices
    vals = row.data
    table = pd.DataFrame({
        "feature": [names[i] for i in idx],
        "value": vals,
        "weight": ridge.coef_[idx],
    })
    table["contribution"] = table["value"] * table["weight"]
    table["kind"] = np.where(table["feature"].str.startswith("text__"), "word", "numeric")
    table["feature"] = table["feature"].str.replace("text__", "", regex=False).str.replace("numbers__", "", regex=False)
    return float(ridge.intercept_), table.sort_values("contribution", key=abs, ascending=False).reset_index(drop=True)


def highlight_html(text, table):
    """Colour every single word of the cleaned text by its contribution (green up, red down)."""
    words = table[table["kind"] == "word"]
    uni = {r.feature: r.contribution for r in words.itertuples() if " " not in r.feature}
    top = max([abs(v) for v in uni.values()] + [0.05])
    out = []
    for tok in re.findall(r"\w+|\W+", text):
        c = uni.get(tok.lower())
        if c is None or not re.match(r"\w\w+", tok):
            out.append(html.escape(tok))
            continue
        alpha = min(0.15 + 0.7 * abs(c) / top, 0.85)
        color = f"rgba(52,211,153,{alpha:.2f})" if c > 0 else f"rgba(244,63,94,{alpha:.2f})"
        out.append(f'<span class="w" style="background:{color}" title="{c:+.2f}">{html.escape(tok)}</span>')
    return "".join(out)
