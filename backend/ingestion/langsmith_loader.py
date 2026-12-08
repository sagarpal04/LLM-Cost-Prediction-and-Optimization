from datetime import datetime, timedelta, timezone
import json
import os
import httpx
import pandas as pd

DEFAULT_LANGSMITH_URL = "https://api.smith.langchain.com"
TRACE_COLUMNS = [
    "call_id", "timestamp", "model", "provider", "prompt", "response",
    "input_tokens", "output_tokens", "status", "latency_ms",
    "feature_tag", "task_tag", "retry_of_call_id",
]


def _normalize_api_base(url):
    base = (url or DEFAULT_LANGSMITH_URL).strip().rstrip("/")
    if not base.endswith("/api/v1"):
        base = f"{base}/api/v1"
    return base


def _extract_prompt(inputs):
    if not isinstance(inputs, dict):
        return str(inputs or "")
    if "messages" in inputs and isinstance(inputs["messages"], list):
        parts = []
        for msg in inputs["messages"]:
            if isinstance(msg, dict):
                content = msg.get("content") or msg.get("kwargs", {}).get("content")
                if content:
                    parts.append(str(content))
            elif isinstance(msg, list):
                for inner in msg:
                    if isinstance(inner, dict):
                        c = inner.get("content") or inner.get("kwargs", {}).get("content")
                        if c:
                            parts.append(str(c))
        if parts:
            return "\n".join(parts)
    if "prompts" in inputs and isinstance(inputs["prompts"], list) and inputs["prompts"]:
        return "\n".join(str(p) for p in inputs["prompts"])
    for key in ("input", "prompt", "query", "question"):
        if key in inputs and inputs[key]:
            return str(inputs[key])
    return json.dumps(inputs, default=str)[:1000] if inputs else ""


def _extract_response(outputs):
    if not isinstance(outputs, dict):
        return str(outputs or "")
    gens = outputs.get("generations")
    if isinstance(gens, list) and gens:
        first = gens[0][0] if isinstance(gens[0], list) and gens[0] else gens[0]
        if isinstance(first, dict):
            text = first.get("text") or first.get("message", {}).get("kwargs", {}).get("content") or first.get("message", {}).get("content")
            if text:
                return str(text)
    choices = outputs.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        msg = choices[0].get("message", {})
        if isinstance(msg, dict) and msg.get("content"):
            return str(msg["content"])
        if choices[0].get("text"):
            return str(choices[0]["text"])
    for key in ("output", "response", "content", "text", "answer"):
        if key in outputs and outputs[key]:
            return str(outputs[key])
    return json.dumps(outputs, default=str)[:1000] if outputs else ""


def _parse_iso(ts):
    if not ts:
        return None
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def _run_to_row(run):
    extra = run.get("extra") if isinstance(run.get("extra"), dict) else {}
    inv = extra.get("invocation_params") if isinstance(extra.get("invocation_params"), dict) else {}
    meta = extra.get("metadata") if isinstance(extra.get("metadata"), dict) else {}
    inputs = run.get("inputs") if isinstance(run.get("inputs"), dict) else {}
    outputs = run.get("outputs") if isinstance(run.get("outputs"), dict) else {}
    token_usage = (outputs.get("llm_output") or {}).get("token_usage") or {} if isinstance(outputs.get("llm_output"), dict) else {}

    model = (
        inv.get("model")
        or inv.get("model_name")
        or meta.get("ls_model_name")
        or meta.get("model")
        or run.get("name")
        or "unknown"
    )
    provider = meta.get("ls_provider") or meta.get("provider") or "LangSmith"

    in_tok = run.get("prompt_tokens")
    if in_tok is None:
        in_tok = token_usage.get("prompt_tokens", 0)
    out_tok = run.get("completion_tokens")
    if out_tok is None:
        out_tok = token_usage.get("completion_tokens", 0)

    start_dt = _parse_iso(run.get("start_time"))
    end_dt = _parse_iso(run.get("end_time"))
    latency_ms = int(max(0.0, (end_dt - start_dt).total_seconds() * 1000)) if (start_dt and end_dt) else 0
    if start_dt:
        ts_utc = start_dt.astimezone(timezone.utc).replace(tzinfo=None) if start_dt.tzinfo else start_dt
        ts_str = ts_utc.strftime("%Y-%m-%d %H:%M:%S")
    else:
        ts_str = run.get("start_time")

    has_err = bool(run.get("error")) or str(run.get("status", "")).lower() == "error"
    tags = run.get("tags") if isinstance(run.get("tags"), list) else []
    feature_tag = meta.get("feature_tag") or (tags[0] if tags else None) or run.get("name") or "langsmith"
    task_tag = meta.get("task_tag") or None

    return {
        "call_id": str(run.get("id")),
        "timestamp": ts_str,
        "model": str(model),
        "provider": str(provider),
        "prompt": _extract_prompt(inputs),
        "response": _extract_response(outputs),
        "input_tokens": int(in_tok or 0),
        "output_tokens": int(out_tok or 0),
        "status": "error" if has_err else "success",
        "latency_ms": latency_ms,
        "feature_tag": str(feature_tag),
        "task_tag": task_tag,
        "retry_of_call_id": None,
    }


def fetch_langsmith_traces(
    project_name,
    api_key=None,
    days=7,
    limit=500,
    api_url=DEFAULT_LANGSMITH_URL,
    client=None,
):
    key = (api_key or os.getenv("LANGSMITH_API_KEY") or "").strip()
    if not key:
        raise ValueError("LangSmith API key is required. Enter a key or set LANGSMITH_API_KEY on the server.")
    project = (project_name or "").strip()
    if not project:
        raise ValueError("LangSmith project name is required.")

    base = _normalize_api_base(api_url)
    headers = {"x-api-key": key, "Content-Type": "application/json"}
    max_runs = max(1, min(int(limit or 500), 2000))
    lookback_days = max(1, min(int(days or 7), 90))
    start_time = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).isoformat()

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        proj_resp = http.get(f"{base}/sessions", headers=headers, params={"name": project, "limit": 1})
        if proj_resp.status_code in (401, 403):
            raise ValueError("Invalid or unauthorized LangSmith API key.")
        if proj_resp.status_code >= 400:
            raise ValueError(f"LangSmith API error ({proj_resp.status_code}): {proj_resp.text[:250]}")

        sessions = proj_resp.json()
        if not isinstance(sessions, list) or not sessions:
            raise ValueError(f"LangSmith project '{project}' not found.")
        session_id = sessions[0]["id"]

        runs = []
        cursor = None
        select_fields = [
            "id", "name", "start_time", "end_time", "status", "error",
            "inputs", "outputs", "extra", "tags", "prompt_tokens", "completion_tokens",
        ]
        while len(runs) < max_runs:
            page_limit = min(100, max_runs - len(runs))
            body = {
                "session": [session_id],
                "run_type": "llm",
                "start_time": start_time,
                "select": select_fields,
                "limit": page_limit,
            }
            if cursor:
                body["cursor"] = cursor
            r = http.post(f"{base}/runs/query", headers=headers, json=body)
            if r.status_code in (401, 403):
                raise ValueError("Invalid or unauthorized LangSmith API key.")
            if r.status_code >= 400:
                raise ValueError(f"LangSmith runs query error ({r.status_code}): {r.text[:250]}")
            payload = r.json() or {}
            batch = payload.get("runs") or []
            if not batch:
                break
            runs.extend(batch)
            cursor = (payload.get("cursors") or {}).get("next")
            if not cursor:
                break
    except httpx.RequestError as exc:
        raise ValueError(f"Failed to reach LangSmith API: {exc}") from exc
    finally:
        if owns_client:
            http.close()

    if not runs:
        raise ValueError(f"No LLM runs found in LangSmith project '{project}' over the last {lookback_days} days.")

    rows = [_run_to_row(run) for run in runs[:max_runs]]
    return pd.DataFrame(rows, columns=TRACE_COLUMNS)
