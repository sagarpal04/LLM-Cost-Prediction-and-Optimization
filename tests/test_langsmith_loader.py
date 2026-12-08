import json
import httpx
import pandas as pd
import pytest

from backend.analyze import run_analysis
from backend.ingestion.langsmith_loader import TRACE_COLUMNS, fetch_langsmith_traces


PRICING = pd.DataFrame(
    [["LangSmith", "gpt-4o-mini", 0.15, 0.60, "USD", "2026-12-01"]],
    columns=["provider", "model", "input_price_per_1m", "output_price_per_1m", "currency", "effective_from"],
)


def test_fetch_langsmith_requires_key_and_project(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="LangSmith API key is required"):
        fetch_langsmith_traces("my-proj", api_key="")
    with pytest.raises(ValueError, match="project name is required"):
        fetch_langsmith_traces("", api_key="lsv2_test")


def test_fetch_langsmith_project_not_found():
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/sessions"):
            return httpx.Response(200, json=[])
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ValueError, match="not found"):
            fetch_langsmith_traces("missing-proj", api_key="lsv2_test", client=client)


def test_fetch_langsmith_paginates_and_normalizes_to_pipeline():
    pages = [0]

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("x-api-key") == "lsv2_test"
        if req.url.path.endswith("/sessions"):
            return httpx.Response(200, json=[{"id": "sess-123", "name": "prod"}])
        if req.url.path.endswith("/runs/query"):
            body = json.loads(req.content)
            pages[0] += 1
            if "cursor" not in body:
                return httpx.Response(
                    200,
                    json={
                        "runs": [
                            {
                                "id": "run-1",
                                "name": "ChatOpenAI",
                                "start_time": "2026-12-01T10:00:00+00:00",
                                "end_time": "2026-12-01T10:00:01.250000+00:00",
                                "status": "success",
                                "error": None,
                                "inputs": {"messages": [{"role": "user", "content": "Extract date from invoice #42"}]},
                                "outputs": {"generations": [[{"text": "2026-12-01"}]]},
                                "extra": {
                                    "invocation_params": {"model": "gpt-4o-mini"},
                                    "metadata": {"ls_provider": "LangSmith", "feature_tag": "invoices"},
                                },
                                "tags": ["prod"],
                                "prompt_tokens": 500,
                                "completion_tokens": 20,
                            }
                        ],
                        "cursors": {"next": "cur-2"},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "runs": [
                        {
                            "id": "run-2",
                            "name": "ChatOpenAI",
                            "start_time": "2026-12-01T10:05:00+00:00",
                            "end_time": "2026-12-01T10:05:00.500000+00:00",
                            "status": "error",
                            "error": "RateLimitError",
                            "inputs": {"messages": [{"role": "user", "content": "Extract date from invoice #42"}]},
                            "outputs": None,
                            "extra": {"invocation_params": {"model": "gpt-4o-mini"}},
                            "tags": [],
                            "prompt_tokens": 500,
                            "completion_tokens": 0,
                        }
                    ],
                    "cursors": {},
                },
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        df = fetch_langsmith_traces("prod", api_key="lsv2_test", days=7, limit=10, client=client)

    assert pages[0] == 2
    assert list(df.columns) == TRACE_COLUMNS
    assert len(df) == 2
    assert df.loc[0, "latency_ms"] == 1250
    assert df.loc[0, "feature_tag"] == "invoices"
    assert df.loc[1, "status"] == "error"

    res = run_analysis(df, PRICING)
    assert res["summary"]["kpi"]["calls"] == 2
    assert res["summary"]["kpi"]["failed"] == 1
    assert res["summary"]["kpi"]["saving"] > 0
