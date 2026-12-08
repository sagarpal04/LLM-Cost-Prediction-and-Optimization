import io
import os
from pathlib import Path
from typing import Optional
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from .analyze import run_analysis
from .cost_engine.pricing_manager import load_pricing
from .evaluation.groq_generator import DEFAULT_JUDGE_MODEL, GROQ_MODELS, generate_quality_evaluations
from .ingestion.csv_loader import load_traces
from .ingestion.langsmith_loader import DEFAULT_LANGSMITH_URL, fetch_langsmith_traces
from .task_detection.classifier import assign_tasks

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
app = FastAPI(title="LLM Cost Optimizer")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"])
STATE = {}


def _default():
    q_df = pd.read_csv(DS / "quality_evaluations.csv")
    r = run_analysis(DS / "traces.csv", DS / "pricing.csv", q_df)
    meta = {"trace_source": "bundled", "quality_source": "bundled", "quality_rows": int(len(q_df)), "quality_csv": None}
    return r, meta


def _payload(r, meta=None):
    out = {"summary": r["summary"], "ingestion": r["ingestion"], "recommendations": r["recommendations"].to_dict("records")}
    if meta:
        out.update(meta)
    return out


@app.get("/api/config")
def config():
    return {
        "groq_configured": bool(os.getenv("GROQ_API_KEY")),
        "langsmith_configured": bool(os.getenv("LANGSMITH_API_KEY")),
        "default_langsmith_url": DEFAULT_LANGSMITH_URL,
        "default_judge_model": DEFAULT_JUDGE_MODEL,
        "groq_models": GROQ_MODELS,
    }


@app.get("/api/analysis")
def analysis():
    if "r" not in STATE:
        STATE["r"], STATE["meta"] = _default()
    return _payload(STATE["r"], STATE.get("meta"))


@app.post("/api/analyze")
async def analyze(
    traces: Optional[UploadFile] = File(None),
    pricing: Optional[UploadFile] = File(None),
    quality: Optional[UploadFile] = File(None),
    trace_mode: str = Form("upload"),
    langsmith_api_key: Optional[str] = Form(None),
    langsmith_project: Optional[str] = Form(None),
    langsmith_days: int = Form(7),
    langsmith_limit: int = Form(500),
    langsmith_url: Optional[str] = Form(None),
    quality_mode: str = Form("upload"),
    groq_api_key: Optional[str] = Form(None),
    groq_model: str = Form(DEFAULT_JUDGE_MODEL),
    alternative_model: Optional[str] = Form(None),
    samples_per_task: int = Form(5),
    threshold: float = 2.0,
    ttl_hours: int = 24,
):
    try:
        t_mode = (trace_mode or "upload").strip().lower()
        if t_mode == "langsmith":
            traces_src = fetch_langsmith_traces(
                project_name=langsmith_project,
                api_key=langsmith_api_key,
                days=langsmith_days,
                limit=langsmith_limit,
                api_url=langsmith_url or DEFAULT_LANGSMITH_URL,
            )
            trace_meta = {"trace_source": "langsmith", "trace_project": (langsmith_project or "").strip()}
        elif t_mode == "upload":
            traces_src = io.BytesIO(await traces.read()) if traces else io.BytesIO((DS / "traces.csv").read_bytes())
            trace_meta = {"trace_source": "upload" if traces else "bundled"}
        else:
            raise ValueError(f"Unsupported trace_mode '{trace_mode}'. Use 'upload' or 'langsmith'.")

        pricing_bytes = await pricing.read() if pricing else (DS / "pricing.csv").read_bytes()
        mode = (quality_mode or "upload").strip().lower()

        if mode == "groq":
            traces_df, _ = load_traces(traces_src)
            if isinstance(traces_src, io.BytesIO):
                traces_src.seek(0)
            traces_df = assign_tasks(traces_df)
            pricing_df = load_pricing(io.BytesIO(pricing_bytes))
            q_df = generate_quality_evaluations(
                traces_df,
                pricing_df,
                api_key=groq_api_key,
                judge_model=groq_model,
                alternative_model=alternative_model,
                samples_per_task=samples_per_task,
                threshold=threshold,
            )
            quality_src = q_df
            meta = {
                **trace_meta,
                "quality_source": "groq",
                "quality_model": (groq_model or DEFAULT_JUDGE_MODEL).strip(),
                "quality_rows": int(len(q_df)),
                "quality_csv": q_df.to_csv(index=False),
            }
        elif mode == "upload":
            quality_bytes = await quality.read() if quality else None
            if quality_bytes:
                q_df = pd.read_csv(io.BytesIO(quality_bytes))
                quality_src = q_df
                meta = {**trace_meta, "quality_source": "upload", "quality_rows": int(len(q_df)), "quality_csv": None}
            else:
                quality_src = None
                meta = {**trace_meta, "quality_source": "none", "quality_rows": 0, "quality_csv": None}
        elif mode == "none":
            quality_src = None
            meta = {**trace_meta, "quality_source": "none", "quality_rows": 0, "quality_csv": None}
        else:
            raise ValueError(f"Unsupported quality_mode '{quality_mode}'. Use 'upload', 'groq', or 'none'.")

        STATE["r"] = run_analysis(traces_src, io.BytesIO(pricing_bytes), quality_src, ttl_hours, threshold)
        STATE["meta"] = meta
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _payload(STATE["r"], STATE["meta"])


@app.get("/")
def root():
    return {"service": "LLM Cost Optimizer API", "docs": "/docs", "frontend": "http://localhost:3000"}
