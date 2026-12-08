import json
import os
import re
import time
import httpx
import pandas as pd
from ..cost_engine.pricing_manager import latest_prices

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_JUDGE_MODEL = "llama-3.3-70b-versatile"
GROQ_MODELS = [
    {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3 70B Versatile (Recommended)"},
    {"id": "openai/gpt-oss-20b", "label": "OpenAI GPT-OSS 20B"},
    {"id": "openai/gpt-oss-120b", "label": "OpenAI GPT-OSS 120B"},
    {"id": "llama-3.1-8b-instant", "label": "Llama 3.1 8B Instant (Fastest)"},
    {"id": "qwen/qwen3-32b", "label": "Qwen3 32B"},
]
EVAL_COLUMNS = [
    "call_id", "optimization_type", "original_model", "alternative_model",
    "original_quality", "alternative_quality", "quality_loss_pct", "task_tag", "decision",
]
_PLACEHOLDER_RE = re.compile(r"^\[\d+-token answer\]")


def _clean_text(text, limit=360):
    s = " ".join(str(text or "").split())
    return s[:limit] + ("..." if len(s) > limit else "")


def _is_placeholder_response(text):
    s = str(text or "").strip()
    return not s or bool(_PLACEHOLDER_RE.match(s))


def pick_cheaper_model(traces_df, pricing_df, alternative_model=None):
    if alternative_model and str(alternative_model).strip():
        return str(alternative_model).strip()
    prices = latest_prices(pricing_df)
    primary = traces_df["model"].mode().iloc[0] if len(traces_df) else None
    candidates = [(inp + out, m) for m, (inp, out) in prices.items() if m != primary]
    if candidates:
        candidates.sort()
        return candidates[0][1]
    if prices:
        return min(prices.items(), key=lambda kv: kv[1][0] + kv[1][1])[0]
    return "openai/gpt-oss-20b"


def _sample_group(group, n):
    unique = group.drop_duplicates(subset=["prompt"])
    if len(unique) >= n:
        return unique.sample(n=n, random_state=42)
    rest = group.drop(unique.index)
    need = min(n - len(unique), len(rest))
    return pd.concat([unique, rest.sample(n=need, random_state=42)]) if need else unique


def sample_traces_for_eval(traces_df, samples_per_task=5, cap_trigger=150):
    ok = traces_df[traces_df["status"] == "success"].copy()
    if ok.empty:
        return ok, ok
    ok["task_tag"] = ok["task_tag"].fillna("unknown")
    routing = pd.concat([_sample_group(g, samples_per_task) for _, g in ok.groupby("task_tag", sort=True)], ignore_index=True)
    long_calls = ok[ok["output_tokens"] > cap_trigger]
    cap = (
        pd.concat([_sample_group(g, samples_per_task) for _, g in long_calls.groupby("task_tag", sort=True)], ignore_index=True)
        if not long_calls.empty else ok.iloc[0:0].copy()
    )
    return routing, cap


def _extract_json(content):
    text = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise ValueError(f"Groq returned non-JSON output: {text[:200]}")


def _call_groq_json(client, base_url, api_key, model, messages, max_retries=2):
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {"model": model, "messages": messages, "temperature": 0.1, "response_format": {"type": "json_object"}}
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(base_url, headers=headers, json=payload)
        except httpx.RequestError as exc:
            raise ValueError(f"Failed to reach Groq API: {exc}") from exc
        if resp.status_code in (401, 403):
            raise ValueError("Invalid or unauthorized Groq API key. Verify your key at console.groq.com.")
        if resp.status_code == 400 and "response_format" in resp.text and "response_format" in payload:
            payload = {k: v for k, v in payload.items() if k != "response_format"}
            continue
        if resp.status_code == 429:
            if attempt < max_retries:
                wait = min(float(resp.headers.get("Retry-After", 2 * (attempt + 1))), 15.0)
                time.sleep(max(wait, 0.5))
                continue
            raise ValueError("Groq free-tier rate limit reached (429). Lower samples per task or wait a few seconds.")
        if resp.status_code >= 400:
            try:
                detail = resp.json().get("error", {}).get("message", resp.text[:300])
            except Exception:
                detail = resp.text[:300]
            raise ValueError(f"Groq API error ({resp.status_code}): {detail}")
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        return _extract_json(content)
    raise ValueError("Groq API request failed after retries.")


def _build_batch_messages(opt_type, task_tag, batch_df, alt_model, cap_tokens):
    items = []
    for row in batch_df.itertuples():
        item = {
            "call_id": row.call_id,
            "original_model": row.model,
            "output_tokens": int(row.output_tokens),
            "prompt": _clean_text(row.prompt) or f"(no prompt recorded; task={task_tag})",
        }
        resp = getattr(row, "response", "")
        if not _is_placeholder_response(resp):
            item["recorded_response"] = _clean_text(resp)
        items.append(item)

    if opt_type == "model_routing":
        objective = (
            f"Evaluate routing task '{task_tag}' from its original model to cheaper alternative model '{alt_model}'. "
            "Score how well the cheaper model preserves accuracy, completeness, and formatting compared to the original model "
            "(simple extraction/classification/short translation usually retains high quality; complex code generation, deep "
            "explanation, or long summarization typically loses more quality)."
        )
    else:
        objective = (
            f"Evaluate capping output length at {cap_tokens} tokens for task '{task_tag}' (these calls currently generate more "
            f"than {cap_tokens} tokens). Score original_quality (uncapped) vs alternative_quality (capped at {cap_tokens} tokens) "
            "based on whether a concise answer still satisfies the prompt without losing essential details or code."
        )

    system = (
        "You are an objective LLM evaluation judge. Return ONLY valid JSON with key 'evaluations', a list of objects "
        "each containing: 'call_id' (string), 'original_quality' (number 0-100), 'alternative_quality' (number 0-100)."
    )
    user = json.dumps({"optimization_type": opt_type, "task_tag": task_tag, "objective": objective, "calls": items})
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def generate_quality_evaluations(
    traces_df,
    pricing_df,
    api_key=None,
    judge_model=DEFAULT_JUDGE_MODEL,
    alternative_model=None,
    samples_per_task=5,
    threshold=2.0,
    cap_tokens=120,
    cap_trigger=150,
    base_url=GROQ_API_URL,
    client=None,
):
    key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise ValueError("Groq API key is required. Enter a Groq API key or set GROQ_API_KEY on the server.")

    n = max(1, min(int(samples_per_task), 25))
    model = (judge_model or DEFAULT_JUDGE_MODEL).strip()
    alt = pick_cheaper_model(traces_df, pricing_df, alternative_model)
    routing_df, cap_df = sample_traces_for_eval(traces_df, samples_per_task=n, cap_trigger=cap_trigger)
    if routing_df.empty and cap_df.empty:
        raise ValueError("No successful traces found to evaluate with Groq.")

    rows = []
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0)
    try:
        for opt_type, sample_df in (("model_routing", routing_df), ("output_cap", cap_df)):
            if sample_df.empty:
                continue
            for task_tag, group in sample_df.groupby("task_tag", sort=True):
                for start in range(0, len(group), 8):
                    batch = group.iloc[start:start + 8]
                    messages = _build_batch_messages(opt_type, task_tag, batch, alt, cap_tokens)
                    result = _call_groq_json(http, base_url, key, model, messages)
                    by_id = {str(e.get("call_id")): e for e in result.get("evaluations", []) if isinstance(e, dict)}
                    for r in batch.itertuples():
                        ev = by_id.get(str(r.call_id))
                        if not ev:
                            continue
                        orig_q = max(1.0, min(100.0, float(ev.get("original_quality", 95.0))))
                        alt_q = max(0.0, min(100.0, float(ev.get("alternative_quality", orig_q))))
                        loss = round(100.0 * (orig_q - alt_q) / orig_q, 2)
                        rows.append({
                            "call_id": r.call_id,
                            "optimization_type": opt_type,
                            "original_model": r.model,
                            "alternative_model": alt if opt_type == "model_routing" else r.model,
                            "original_quality": round(orig_q, 2),
                            "alternative_quality": round(alt_q, 2),
                            "quality_loss_pct": loss,
                            "task_tag": task_tag,
                            "decision": "accept" if loss <= threshold else "reject",
                        })
    finally:
        if owns_client:
            http.close()

    if not rows:
        raise ValueError("Groq returned no usable quality evaluation scores.")
    return pd.DataFrame(rows, columns=EVAL_COLUMNS)
