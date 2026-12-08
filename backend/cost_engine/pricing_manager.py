import pandas as pd
from ..ingestion.csv_loader import read_any


def load_pricing(src):
    p = read_any(src)
    need = ["model", "input_price_per_1m", "output_price_per_1m"]
    if any(c not in p.columns for c in need):
        raise ValueError(f"pricing.csv needs columns {need}")
    if "effective_from" not in p.columns:
        p["effective_from"] = "1970-01-01"
    p["effective_from"] = pd.to_datetime(p.effective_from).astype("datetime64[ns]")
    return p.sort_values("effective_from").reset_index(drop=True)


def latest_prices(pricing):
    last = pricing.groupby("model").last()
    return {m: (float(r.input_price_per_1m), float(r.output_price_per_1m)) for m, r in last.iterrows()}


def price_calls(df, pricing):
    left = df.sort_values("timestamp").copy()
    left["timestamp"] = left.timestamp.astype("datetime64[ns]")
    cols = ["model", "effective_from", "input_price_per_1m", "output_price_per_1m"]
    m = pd.merge_asof(left, pricing[cols], left_on="timestamp", right_on="effective_from", by="model")
    first = pricing.groupby("model").first()
    fb = m.input_price_per_1m.isna() & m.model.isin(first.index)
    for c in ("input_price_per_1m", "output_price_per_1m"):
        m.loc[fb, c] = m.loc[fb, "model"].map(first[c])
    m["actual_cost"] = ((m.input_tokens * m.input_price_per_1m + m.output_tokens * m.output_price_per_1m) / 1e6).fillna(0.0)
    return m.reset_index(drop=True)
