import json
import pandas as pd
from .ingestion.csv_loader import load_traces, read_any
from .cost_engine.pricing_manager import load_pricing, price_calls, latest_prices
from .task_detection.classifier import assign_tasks
from .evaluation.quality_gate import build_gate
from .recommendations.savings_calculator import compute_savings
from .recommendations.forecast import forecast_daily
from .optimization.detectors import retry_stats

STRATEGIES = [("Fix failed retries", "sv_retry", "Fix timeouts and add backoff so failed calls stop billing input tokens"),
              ("Cache repeats", "sv_cache", "Serve exact-match repeats from a cache (Redis)"),
              ("Route to cheaper model", "sv_route", "Send quality-approved task types to the cheaper model"),
              ("Cap output", "sv_cap", "Set max output tokens for approved short-answer tasks")]
COUNT = {"sv_retry": lambda a: (a.status == "error").sum(), "sv_cache": lambda a: a.cache_hit.sum(),
         "sv_route": lambda a: a.route_to_alt.sum(), "sv_cap": lambda a: a.capped.sum()}


def run_analysis(traces, pricing, quality=None, ttl_hours=24, threshold=2.0, horizon=7):
    df, ing = load_traces(traces)
    pr = load_pricing(pricing)
    df = assign_tasks(df)
    ing["unpriced_calls"] = int((~df.model.isin(pr.model)).sum())
    df = price_calls(df, pr)
    gate = build_gate(quality, df, threshold)
    a = compute_savings(df, gate, latest_prices(pr), ttl_hours)

    dly = a.groupby("date").agg(cost=("actual_cost", "sum"), calls=("call_id", "count"),
                                failed=("status", lambda s: int((s == "error").sum())), cache=("cache_hit", "sum"),
                                in_tok=("input_tokens", "sum"), out_tok=("output_tokens", "sum"),
                                saving=("total_saving", "sum")).reset_index()
    sv = {n: float(a[c].sum()) for n, c, _ in STRATEGIES}
    total = float(a.actual_cost.sum())
    rec = pd.DataFrame([{"strategy": n, "saving_usd": float(a[c].sum()), "pct_of_spend": 100 * float(a[c].sum()) / total if total else 0,
                         "calls_affected": int(COUNT[c](a)), "action": act} for n, c, act in STRATEGIES]
                       ).sort_values("saving_usd", ascending=False)

    def grp(col):
        g = a.groupby(col).agg(cost=("actual_cost", "sum"), saving=("total_saving", "sum"), calls=("call_id", "count"))
        return [[k, float(r.cost), float(r.saving), int(r.calls)] for k, r in g.sort_values("cost", ascending=False).iterrows()]

    ok = a[a.status == "success"]
    task_examples = {}
    for t, grp_df in a[a.task_tag.notna() & (a.task_tag != "unknown")].groupby("task_tag"):
        prompts = [str(p).strip()[:140] for p in grp_df["prompt"].dropna().unique() if str(p).strip()]
        if prompts:
            task_examples[str(t)] = prompts[:5]

    routed_rows = a[a.route_to_alt]
    routing_policy = (
        {str(t): str(s.mode().iloc[0]) for t, s in routed_rows.groupby("task_tag")["recommended_model"]}
        if len(routed_rows) else {}
    )
    policy = dict(
        default_model=str(a.model.mode().iloc[0]) if len(a) else "",
        routing=routing_policy,
        cap_tasks=sorted(str(t) for t in gate["cap"]),
        cap_tokens=120,
        ttl_hours=int(ttl_hours),
        task_examples=task_examples,
    )

    summary = dict(
        kpi=dict(total=total, calls=int(len(a)), failed=int((a.status == "error").sum()), cache=int(a.cache_hit.sum()),
                 routed=int(a.route_to_alt.sum()), capped=int(a.capped.sum()), saving=float(sum(sv.values())),
                 in_tok=int(a.input_tokens.sum()), out_tok=int(a.output_tokens.sum()),
                 p50=int(ok.latency_ms.median()) if "latency_ms" in ok and len(ok) else 0),
        daily=dly.round(6).values.tolist(), forecast=forecast_daily(dly, horizon), savings=sv,
        task=grp("task_tag"), feature=grp("feature_tag"),
        quality=[[r.optimization_type, r.task_tag, float(r.loss), r.decision] for r in gate["table"].itertuples()],
        thresh=threshold, start=str(dly.date.min()), end=str(dly.date.max()), retries=retry_stats(a), policy=policy)
    summary = json.loads(json.dumps(summary, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    return dict(summary=summary, ingestion=ing, recommendations=rec, calls=a, daily=dly)
