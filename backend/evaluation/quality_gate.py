import numpy as np
import pandas as pd
from ..ingestion.csv_loader import read_any


def build_gate(quality, traces, threshold=2.0):
    empty = {"routing": {}, "cap": set(), "table": pd.DataFrame(columns=["optimization_type", "task_tag", "loss", "n", "decision"])}
    if quality is None:
        return empty
    q = read_any(quality)
    if q.empty:
        return empty
    if "quality_loss_pct" not in q:
        q["quality_loss_pct"] = 100 * (q.original_quality - q.alternative_quality) / q.original_quality
    if "optimization_type" not in q:
        q["optimization_type"] = "model_routing"
    if "task_tag" not in q:
        q = q.merge(traces[["call_id", "task_tag"]], on="call_id", how="left")
    g = q.groupby(["optimization_type", "task_tag"]).agg(loss=("quality_loss_pct", "mean"), n=("call_id", "count")).reset_index()
    g["decision"] = np.where(g.loss <= threshold, "accept", "reject")
    routing = {}
    for _, r in g[(g.optimization_type == "model_routing") & (g.decision == "accept")].iterrows():
        sel = q[(q.optimization_type == "model_routing") & (q.task_tag == r.task_tag)]
        routing[r.task_tag] = sel.alternative_model.mode().iloc[0]
    cap = set(g[(g.optimization_type == "output_cap") & (g.decision == "accept")].task_tag)
    return {"routing": routing, "cap": cap, "table": g}
