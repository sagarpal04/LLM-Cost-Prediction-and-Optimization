import hashlib
import pandas as pd


def prompt_key(task, prompt):
    return hashlib.md5(f"{task}|{prompt}".encode()).hexdigest()[:12]


def detect_cache_hits(df, ttl_hours=24):
    d = df.sort_values("timestamp")
    ttl, last, hits = pd.Timedelta(hours=ttl_hours), {}, []
    for key, ts, st in zip(d.prompt_key, d.timestamp, d.status):
        if st != "success":
            hits.append(False); continue
        prev = last.get(key)
        hits.append(prev is not None and ts - prev <= ttl)
        last[key] = ts
    return pd.Series(hits, index=d.index)


def retry_stats(df):
    failed = df[df.status == "error"]
    return {"failed_calls": int(len(failed)), "retry_calls": int(df.retry_of_call_id.notna().sum()),
            "failed_cost": float(failed.actual_cost.sum())}
