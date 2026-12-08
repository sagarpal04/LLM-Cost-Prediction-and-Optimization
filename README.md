# LLM Cost Optimizer

Read-only analyzer for LLM API traces. Upload a `traces.csv` (LangSmith export or similar) and it will:
price every call, find waste (failed retries, exact repeats, over-expensive models, over-long outputs), check each
optimization against measured quality, report non-overlapping savings, and forecast the next 7 days of spend.

## Quick start (Python backend + Next.js frontend)
Terminal 1 - backend (Python 3.10-3.13 recommended):
```bash
pip install -r requirements.txt
python -m uvicorn backend.main:app --reload
```
Terminal 2 - frontend (Node 18.17+):
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:3000. Next.js proxies `/api/*` to the backend; set `BACKEND_URL` if it runs elsewhere.

Without the UI:
```bash
python -m backend.cli
python -m pytest -v
```
The bundled `datasets/` hold a synthetic 30-day trace (3,768 calls) with illustrative Groq prices - verify prices
before using any figure for real billing.

## CSV inputs
| File | Required columns | Notes |
|---|---|---|
| `traces.csv` | call_id, timestamp, model, input_tokens, output_tokens, status | optional: provider, prompt, response, latency_ms, feature_tag, task_tag, retry_of_call_id |
| `pricing.csv` | model, input_price_per_1m, output_price_per_1m | optional effective_from (dated prices) |
| `quality_evaluations.csv` | call_id, alternative_model, original_quality, alternative_quality | optional optimization_type (`model_routing`/`output_cap`), task_tag |

Without a quality file nothing is routed or capped; only retries and cache hits are reported.

## Pipeline
`ingestion` validate -> `cost_engine` price each call -> `task_detection` use tag, else TF-IDF similarity/KMeans
(`unknown` if too far) -> `optimization` retry + exact-match cache detection -> `evaluation` per-task quality gate
(accept if mean loss <= 2%) -> `recommendations` sequential savings (retries -> cache -> routing -> output cap) and forecast.

## API
- `GET /api/analysis` - latest result (defaults to `datasets/`)
- `POST /api/analyze` - multipart: `traces` (required), `pricing`, `quality`; query: `threshold`, `ttl_hours`

## Outputs (`reports/`)
`cost_analysis.csv` (per call), `optimization_recommendations.csv`, `savings_report.csv` (per day), `summary.json`.

## Known limits / next steps
- Cache hits use exact prompt matching in a TTL window; semantic caching needs validation first.
- Quality scores in the bundled file are simulated. Produce real ones with an LLM-as-judge on your own traces.
- Retry savings assume the full cost of failed calls is avoidable, which is an upper bound.
- Stack: Next.js 14 (App Router) + Recharts in `frontend/`; FastAPI + pandas + scikit-learn in `backend/`.
- Next: swap TF-IDF for sentence-transformers + HDBSCAN, add PostgreSQL persistence, then a live gateway (Redis cache + router).
