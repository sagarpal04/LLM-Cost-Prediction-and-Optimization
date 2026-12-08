import pandas as pd
from fastapi.testclient import TestClient
from backend.analyze import run_analysis
from backend.main import app

M = "openai/gpt-oss-120b"
S = "openai/gpt-oss-20b"
ROWS = [
    ("CALL001", "What is machine learning?", 800, 300, "success", "chatbot", "explanation", None),
    ("CALL002", "What is machine learning?", 800, 310, "success", "chatbot", "explanation", None),
    ("CALL003", "Explain machine learning", 800, 290, "success", "chatbot", "explanation", None),
    ("CALL004", "Extract date from Meeting on 5 May", 800, 40, "success", "document", "extraction", None),
    ("CALL005", "Extract date from Due 12 June", 800, 35, "success", "document", "extraction", None),
    ("CALL006", "Summarize contract A", 4000, 900, "success", "document", "summarization", None),
    ("CALL007", "Write Python function to merge intervals", 800, 700, "success", "coding", "code_generation", None),
    ("CALL008", "Translate Good morning to French", 800, 25, "success", "translator", "translation", None),
    ("CALL009", "Summarize contract B", 4000, 0, "error", "document", "summarization", None),
    ("CALL010", "Summarize contract B", 4000, 880, "success", "document", "summarization", "CALL009"),
]
traces = pd.DataFrame([dict(call_id=r[0], timestamp=f"2026-12-01 10:{i:02d}:00", model=M, provider="Groq", prompt=r[1],
                            input_tokens=r[2], output_tokens=r[3], status=r[4], feature_tag=r[5], task_tag=r[6],
                            retry_of_call_id=r[7]) for i, r in enumerate(ROWS)])
pricing = pd.DataFrame([["Groq", M, .33, .71, "USD", "2026-12-01"], ["Groq", S, .17, .36, "USD", "2026-12-01"]],
                       columns=["provider", "model", "input_price_per_1m", "output_price_per_1m", "currency", "effective_from"])
quality = pd.DataFrame([["CALL004", M, S, 95, 94], ["CALL005", M, S, 96, 95], ["CALL007", M, S, 98, 84]],
                       columns=["call_id", "original_model", "alternative_model", "original_quality", "alternative_quality"])


def calls():
    return run_analysis(traces, pricing, quality)["calls"].set_index("call_id")


def test_cost_formula():
    assert abs(calls().loc["CALL001", "actual_cost"] - 0.000477) < 1e-9


def test_failed_retry_waste():
    assert abs(calls().loc["CALL009", "sv_retry"] - 0.00132) < 1e-9


def test_exact_duplicate_is_cached_but_paraphrase_is_not():
    c = calls()
    assert c.loc["CALL002", "cache_hit"] and not c.loc["CALL003", "cache_hit"]


def test_routing_follows_quality_gate():
    c = calls()
    assert c.loc["CALL004", "route_to_alt"] and c.loc["CALL005", "route_to_alt"]
    assert not c.loc["CALL007", "route_to_alt"]


def test_no_double_counting():
    c = calls()
    assert (c.total_saving <= c.actual_cost + 1e-12).all()


def test_api_serves_default_dataset():
    r = TestClient(app).get("/api/analysis").json()
    assert r["summary"]["kpi"]["calls"] > 3000 and r["summary"]["kpi"]["saving"] > 0
