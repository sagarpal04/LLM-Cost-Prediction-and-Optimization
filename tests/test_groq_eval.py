import asyncio
import json
import httpx
import pandas as pd
import pytest

from backend.analyze import run_analysis
from backend.evaluation.groq_generator import (
    EVAL_COLUMNS,
    generate_quality_evaluations,
    pick_cheaper_model,
    sample_traces_for_eval,
)
from backend.main import app


M = "openai/gpt-oss-120b"
S = "openai/gpt-oss-20b"
TRACES = pd.DataFrame([
    dict(call_id="C1", timestamp="2026-12-01 10:00:00", model=M, provider="Groq", prompt="Extract date A", response="[20-token answer] Extract date A", input_tokens=800, output_tokens=20, status="success", feature_tag="doc", task_tag="extraction"),
    dict(call_id="C2", timestamp="2026-12-01 10:01:00", model=M, provider="Groq", prompt="Extract date A", response="", input_tokens=800, output_tokens=25, status="success", feature_tag="doc", task_tag="extraction"),
    dict(call_id="C3", timestamp="2026-12-01 10:02:00", model=M, provider="Groq", prompt="Extract date B", response="2026-12-01", input_tokens=800, output_tokens=30, status="success", feature_tag="doc", task_tag="extraction"),
    dict(call_id="C4", timestamp="2026-12-01 10:03:00", model=M, provider="Groq", prompt="Write Python merge sort", response="def merge_sort(): pass", input_tokens=900, output_tokens=400, status="success", feature_tag="code", task_tag="code_generation"),
    dict(call_id="C5", timestamp="2026-12-01 10:04:00", model=M, provider="Groq", prompt="Failed call", response="", input_tokens=900, output_tokens=0, status="error", feature_tag="code", task_tag="code_generation"),
])
PRICING = pd.DataFrame([
    ["Groq", M, 0.33, 0.71, "USD", "2026-12-01"],
    ["Groq", S, 0.17, 0.36, "USD", "2026-12-01"],
], columns=["provider", "model", "input_price_per_1m", "output_price_per_1m", "currency", "effective_from"])


def test_pick_cheaper_model():
    assert pick_cheaper_model(TRACES, PRICING) == S
    assert pick_cheaper_model(TRACES, PRICING, "llama-3.1-8b-instant") == "llama-3.1-8b-instant"


def test_sample_traces_for_eval_filters_and_dedupes():
    routing, cap = sample_traces_for_eval(TRACES, samples_per_task=2)
    assert "C5" not in set(routing["call_id"])
    assert set(cap["call_id"]) == {"C4"}
    ext_ids = set(routing[routing["task_tag"] == "extraction"]["call_id"])
    assert ext_ids == {"C1", "C3"}


def test_generate_requires_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValueError, match="Groq API key is required"):
        generate_quality_evaluations(TRACES, PRICING, api_key="")


def test_generate_handles_401():
    transport = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": {"message": "Invalid API Key"}}))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(ValueError, match="Invalid or unauthorized Groq API key"):
            generate_quality_evaluations(TRACES, PRICING, api_key="gsk_bad", client=client)


def test_generate_and_pipeline_integration():
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        if len(seen_payloads) == 1 and "response_format" in body:
            return httpx.Response(400, text="response_format is not supported")
        user_obj = json.loads(body["messages"][1]["content"])
        evals = []
        for call in user_obj["calls"]:
            if user_obj["task_tag"] == "extraction":
                evals.append({"call_id": call["call_id"], "original_quality": 96, "alternative_quality": 95})
            else:
                evals.append({"call_id": call["call_id"], "original_quality": 96, "alternative_quality": 80})
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"evaluations": evals})}}]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        q_df = generate_quality_evaluations(TRACES, PRICING, api_key="gsk_test", samples_per_task=2, client=client)

    assert list(q_df.columns) == EVAL_COLUMNS
    assert len(q_df) == 4
    ext = q_df[q_df["task_tag"] == "extraction"]
    assert (ext["decision"] == "accept").all()
    assert (ext["alternative_model"] == S).all()

    res = run_analysis(TRACES, PRICING, q_df)["calls"].set_index("call_id")
    assert res.loc["C1", "route_to_alt"] and res.loc["C3", "route_to_alt"]
    assert not res.loc["C4", "route_to_alt"]


def test_api_config_and_dual_quality_modes(monkeypatch):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
            cfg = await ac.get("/api/config")
            assert cfg.status_code == 200
            assert "groq_models" in cfg.json()

            traces_csv = TRACES.to_csv(index=False).encode()
            pricing_csv = PRICING.to_csv(index=False).encode()

            r_none = await ac.post(
                "/api/analyze",
                files={"traces": ("traces.csv", traces_csv, "text/csv"), "pricing": ("pricing.csv", pricing_csv, "text/csv")},
                data={"quality_mode": "upload"},
            )
            assert r_none.status_code == 200
            j_none = r_none.json()
            assert j_none["quality_source"] == "none"
            assert j_none["summary"]["kpi"]["routed"] == 0

            q_csv = pd.DataFrame([["C1", M, S, 96, 95]], columns=["call_id", "original_model", "alternative_model", "original_quality", "alternative_quality"]).to_csv(index=False).encode()
            r_up = await ac.post(
                "/api/analyze",
                files={
                    "traces": ("traces.csv", traces_csv, "text/csv"),
                    "pricing": ("pricing.csv", pricing_csv, "text/csv"),
                    "quality": ("quality.csv", q_csv, "text/csv"),
                },
                data={"quality_mode": "upload"},
            )
            assert r_up.status_code == 200
            j_up = r_up.json()
            assert j_up["quality_source"] == "upload"
            assert j_up["summary"]["kpi"]["routed"] > 0

            def fake_gen(*args, **kwargs):
                return pd.DataFrame([
                    {"call_id": "C1", "optimization_type": "model_routing", "original_model": M, "alternative_model": S,
                     "original_quality": 96.0, "alternative_quality": 95.0, "quality_loss_pct": 1.04, "task_tag": "extraction", "decision": "accept"}
                ])

            monkeypatch.setattr("backend.main.generate_quality_evaluations", fake_gen)
            r_groq = await ac.post(
                "/api/analyze",
                files={"traces": ("traces.csv", traces_csv, "text/csv"), "pricing": ("pricing.csv", pricing_csv, "text/csv")},
                data={"quality_mode": "groq", "groq_api_key": "gsk_test", "groq_model": "llama-3.3-70b-versatile"},
            )
            assert r_groq.status_code == 200
            j_groq = r_groq.json()
            assert j_groq["quality_source"] == "groq"
            assert j_groq["quality_rows"] == 1
            assert "CALL" in j_groq["quality_csv"] or "C1" in j_groq["quality_csv"]
            assert j_groq["summary"]["kpi"]["routed"] > 0

    asyncio.run(run())
