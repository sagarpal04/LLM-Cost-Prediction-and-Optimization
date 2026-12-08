import pandas as pd

REQUIRED = ["call_id", "timestamp", "model", "input_tokens", "output_tokens", "status"]
OPTIONAL = {"provider": "unknown", "prompt": "", "response": "", "feature_tag": "unknown", "task_tag": None, "retry_of_call_id": None}


def read_any(src):
    return src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src)


def load_traces(src):
    df = read_any(src)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"traces.csv is missing required columns: {missing}")
    for col, default in OPTIONAL.items():
        if col not in df.columns:
            df[col] = default
    report = {"rows_in": int(len(df)), "duplicate_ids_dropped": int(df.call_id.duplicated().sum())}
    df = df.drop_duplicates("call_id")
    df["timestamp"] = pd.to_datetime(df.timestamp, errors="coerce")
    for c in ("input_tokens", "output_tokens"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    bad = df.timestamp.isna() | df.input_tokens.isna() | df.output_tokens.isna() | (df.input_tokens < 0) | (df.output_tokens < 0)
    report["invalid_rows_dropped"] = int(bad.sum())
    df = df[~bad].copy()
    df["status"] = df.status.astype(str).str.lower()
    df["prompt"] = df.prompt.fillna("").astype(str)
    df["response"] = df.response.fillna("").astype(str)
    df["feature_tag"] = df.feature_tag.fillna("unknown")
    df["task_tag"] = df.task_tag.astype(object).where(df.task_tag.notna(), None)
    df["date"] = df.timestamp.dt.strftime("%Y-%m-%d")
    report["rows_used"] = int(len(df))
    return df.reset_index(drop=True), report
