import argparse, json
from pathlib import Path
from .analyze import run_analysis

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--traces", default=ROOT / "datasets/traces.csv")
p.add_argument("--pricing", default=ROOT / "datasets/pricing.csv")
p.add_argument("--quality", default=ROOT / "datasets/quality_evaluations.csv")
p.add_argument("--out", default=ROOT / "reports")
p.add_argument("--ttl-hours", type=int, default=24)
p.add_argument("--threshold", type=float, default=2.0)
a = p.parse_args()
r = run_analysis(a.traces, a.pricing, a.quality, a.ttl_hours, a.threshold)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
keep = ["call_id", "date", "task_tag", "feature_tag", "model", "input_tokens", "output_tokens", "status", "actual_cost", "cache_hit",
        "route_to_alt", "recommended_model", "capped", "sv_retry", "sv_cache", "sv_route", "sv_cap", "total_saving"]
r["calls"].sort_values("call_id")[keep].round(8).to_csv(out / "cost_analysis.csv", index=False)
r["recommendations"].round(6).to_csv(out / "optimization_recommendations.csv", index=False)
r["daily"].round(6).to_csv(out / "savings_report.csv", index=False)
(out / "summary.json").write_text(json.dumps(r["summary"], indent=2))
k = r["summary"]["kpi"]
print(f"{k['calls']} calls | spend ${k['total']:.4f} | savings ${k['saving']:.4f} ({100*k['saving']/k['total']:.1f}%)")
print(r["recommendations"][["strategy", "saving_usd", "calls_affected"]].to_string(index=False))
print("ingestion:", r["ingestion"]); print("reports written to", out)
