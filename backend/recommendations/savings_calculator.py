import numpy as np
from ..optimization.detectors import prompt_key, detect_cache_hits


def compute_savings(df, gate, prices, ttl_hours=24, cap_tokens=120, cap_trigger=150):
    a = df.copy()
    a["prompt_key"] = [prompt_key(t, p) for t, p in zip(a.task_tag, a.prompt)]
    a["sv_retry"] = np.where(a.status == "error", a.actual_cost, 0.0)
    a["cache_hit"] = detect_cache_hits(a, ttl_hours)
    a["sv_cache"] = np.where(a.cache_hit, a.actual_cost, 0.0)
    rem = (a.status == "success") & ~a.cache_hit

    alt = a.task_tag.map(gate["routing"])
    can = rem & alt.notna() & alt.isin(list(prices))
    rec = a.model.copy()
    rec[can] = alt[can]
    pin = rec.map(lambda m: prices.get(m, (0, 0))[0])
    pout = rec.map(lambda m: prices.get(m, (0, 0))[1])
    after = (a.input_tokens * pin + a.output_tokens * pout) / 1e6
    route = can & (after < a.actual_cost)
    a["route_to_alt"] = route
    a["recommended_model"] = np.where(route, rec, a.model)
    a["sv_route"] = np.where(route, a.actual_cost - after, 0.0)

    out_price = np.where(route, pout, a.output_price_per_1m)
    a["capped"] = rem & a.task_tag.isin(gate["cap"]) & (a.output_tokens > cap_trigger)
    a["sv_cap"] = np.where(a.capped, (a.output_tokens - cap_tokens) * out_price / 1e6, 0.0)
    a["total_saving"] = a[["sv_retry", "sv_cache", "sv_route", "sv_cap"]].sum(axis=1)
    return a
