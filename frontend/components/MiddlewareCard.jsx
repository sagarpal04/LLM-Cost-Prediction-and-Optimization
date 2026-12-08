"use client";
import { useMemo, useState } from "react";

function normalizePrompt(text) {
  return String(text || "").toLowerCase().replace(/\d+/g, "#");
}

function tokenizeNgrams(text) {
  const words = normalizePrompt(text).match(/[a-z0-9#]+/g) || [];
  const terms = [...words];
  for (let i = 0; i < words.length - 1; i++) {
    terms.push(`${words[i]} ${words[i + 1]}`);
  }
  return terms;
}

function classifyPromptLocal(prompt, taskExamples, minSim = 0.2) {
  const entries = Object.entries(taskExamples || {});
  if (!entries.length || !String(prompt || "").trim()) return { task: "unknown", score: 0 };

  const docs = [];
  const labels = [];
  for (const [task, examples] of entries) {
    for (const ex of examples) {
      docs.push(tokenizeNgrams(ex));
      labels.push(task);
    }
  }

  const df = new Map();
  for (const tokens of docs) {
    for (const t of new Set(tokens)) df.set(t, (df.get(t) || 0) + 1);
  }
  const nDocs = docs.length;
  const vectorize = (tokens) => {
    const tf = new Map();
    for (const t of tokens) tf.set(t, (tf.get(t) || 0) + 1);
    const vec = new Map();
    let norm = 0;
    for (const [t, count] of tf.entries()) {
      const idf = Math.log((nDocs + 1) / ((df.get(t) || 0) + 1)) + 1;
      const w = count * idf;
      vec.set(t, w);
      norm += w * w;
    }
    return { vec, norm: Math.sqrt(norm) || 1 };
  };

  const centroids = new Map();
  docs.forEach((tokens, i) => {
    const label = labels[i];
    if (!centroids.has(label)) centroids.set(label, new Map());
    const c = centroids.get(label);
    const { vec, norm } = vectorize(tokens);
    for (const [t, w] of vec.entries()) c.set(t, (c.get(t) || 0) + w / norm);
  });

  const q = vectorize(tokenizeNgrams(prompt));
  let bestTask = "unknown";
  let bestScore = 0;
  for (const [task, c] of centroids.entries()) {
    let dot = 0;
    let cNorm = 0;
    for (const w of c.values()) cNorm += w * w;
    cNorm = Math.sqrt(cNorm) || 1;
    for (const [t, qw] of q.vec.entries()) {
      dot += (qw / q.norm) * ((c.get(t) || 0) / cNorm);
    }
    if (dot > bestScore) {
      bestScore = dot;
      bestTask = task;
    }
  }
  return bestScore >= minSim ? { task: bestTask, score: bestScore } : { task: "unknown", score: bestScore };
}

function buildPythonCode(policy) {
  const defaultModel = policy.default_model || "openai/gpt-oss-120b";
  const routingJson = JSON.stringify(policy.routing || {}, null, 4);
  const capTasksJson = JSON.stringify(policy.cap_tasks || []);
  const examplesJson = JSON.stringify(policy.task_examples || {}, null, 4);
  const capTokens = policy.cap_tokens || 120;
  const ttlHours = policy.ttl_hours || 24;

  return `import hashlib
import re
import time
from typing import Callable, Optional

DEFAULT_MODEL = ${JSON.stringify(defaultModel)}
ROUTING_MAP = ${routingJson}
CAP_TASKS = set(${capTasksJson})
CAP_TOKENS = ${capTokens}
CACHE_TTL_SECONDS = ${ttlHours} * 3600
TASK_EXAMPLES = ${examplesJson}

_CACHE: dict[str, tuple[float, dict]] = {}


def _norm(text: str) -> str:
    return re.sub(r"\\d+", "#", text.lower())


def classify_task(prompt: str, min_sim: float = 0.25) -> str:
    if not TASK_EXAMPLES or not prompt.strip():
        return "unknown"
    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        corpus, labels = [], []
        for task, samples in TASK_EXAMPLES.items():
            for s in samples:
                corpus.append(_norm(s))
                labels.append(task)
        vec = TfidfVectorizer(ngram_range=(1, 2))
        X = vec.fit_transform(corpus)
        q = vec.transform([_norm(prompt)])
        best_task, best_score = "unknown", 0.0
        for task in TASK_EXAMPLES:
            idx = [i for i, lbl in enumerate(labels) if lbl == task]
            centroid = np.asarray(X[idx].mean(axis=0))
            centroid = centroid / (np.linalg.norm(centroid) + 1e-12)
            score = float((q @ centroid.T).item())
            if score > best_score:
                best_task, best_score = task, score
        return best_task if best_score >= min_sim else "unknown"
    except ImportError:
        q_tokens = set(_norm(prompt).split())
        best_task, best_score = "unknown", 0.0
        for task, samples in TASK_EXAMPLES.items():
            s_tokens = set(" ".join(_norm(s) for s in samples).split())
            overlap = len(q_tokens & s_tokens) / max(len(q_tokens | s_tokens), 1)
            if overlap > best_score:
                best_task, best_score = task, overlap
        return best_task if best_score >= 0.12 else "unknown"


def optimized_llm_call(
    prompt: str,
    llm_fn: Callable[..., str],
    *,
    task_tag: Optional[str] = None,
    max_tokens: Optional[int] = None,
    max_retries: int = 2,
) -> dict:
    task = task_tag or classify_task(prompt)
    cache_key = hashlib.md5(f"{task}|{prompt}".encode()).hexdigest()[:12]
    now = time.time()

    cached = _CACHE.get(cache_key)
    if cached and (now - cached[0]) <= CACHE_TTL_SECONDS:
        return {**cached[1], "cache_hit": True}

    selected_model = ROUTING_MAP.get(task, DEFAULT_MODEL)
    effective_max_tokens = CAP_TOKENS if task in CAP_TASKS else max_tokens

    last_err = None
    for attempt in range(max_retries + 1):
        try:
            response = llm_fn(
                prompt=prompt,
                model=selected_model,
                max_tokens=effective_max_tokens,
            )
            result = {
                "response": response,
                "task_tag": task,
                "model": selected_model,
                "routed": selected_model != DEFAULT_MODEL,
                "max_tokens": effective_max_tokens,
                "capped": task in CAP_TASKS,
                "cache_hit": False,
            }
            _CACHE[cache_key] = (now, result)
            return result
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(0.5 * (2 ** attempt))

    raise RuntimeError(f"LLM call failed after {max_retries + 1} attempts: {last_err}") from last_err
`;
}

function buildJsCode(policy) {
  const defaultModel = policy.default_model || "openai/gpt-oss-120b";
  const routingJson = JSON.stringify(policy.routing || {}, null, 2);
  const capTasksJson = JSON.stringify(policy.cap_tasks || []);
  const examplesJson = JSON.stringify(policy.task_examples || {}, null, 2);
  const capTokens = policy.cap_tokens || 120;
  const ttlHours = policy.ttl_hours || 24;

  return `const DEFAULT_MODEL = ${JSON.stringify(defaultModel)};
const ROUTING_MAP = ${routingJson};
const CAP_TASKS = new Set(${capTasksJson});
const CAP_TOKENS = ${capTokens};
const CACHE_TTL_MS = ${ttlHours} * 3600 * 1000;
const TASK_EXAMPLES = ${examplesJson};

const responseCache = new Map();

function ngrams(text) {
  const words = String(text || "").toLowerCase().replace(/\\d+/g, "#").match(/[a-z0-9#]+/g) || [];
  const out = [...words];
  for (let i = 0; i < words.length - 1; i++) out.push(\`\${words[i]} \${words[i + 1]}\`);
  return out;
}

export function classifyTask(prompt, minSim = 0.2) {
  const entries = Object.entries(TASK_EXAMPLES);
  if (!entries.length || !String(prompt || "").trim()) return "unknown";
  const docs = [], labels = [];
  for (const [task, samples] of entries) {
    for (const s of samples) { docs.push(ngrams(s)); labels.push(task); }
  }
  const df = new Map();
  docs.forEach((toks) => new Set(toks).forEach((t) => df.set(t, (df.get(t) || 0) + 1)));
  const vec = (toks) => {
    const tf = new Map(), out = new Map();
    toks.forEach((t) => tf.set(t, (tf.get(t) || 0) + 1));
    let norm = 0;
    for (const [t, c] of tf) {
      const w = c * (Math.log((docs.length + 1) / ((df.get(t) || 0) + 1)) + 1);
      out.set(t, w); norm += w * w;
    }
    return { out, norm: Math.sqrt(norm) || 1 };
  };
  const q = vec(ngrams(prompt));
  let best = "unknown", bestScore = 0;
  for (const [task] of entries) {
    const c = new Map();
    docs.forEach((toks, i) => {
      if (labels[i] !== task) return;
      const v = vec(toks);
      for (const [t, w] of v.out) c.set(t, (c.get(t) || 0) + w / v.norm);
    });
    let dot = 0, cNorm = 0;
    for (const w of c.values()) cNorm += w * w;
    cNorm = Math.sqrt(cNorm) || 1;
    for (const [t, qw] of q.out) dot += (qw / q.norm) * ((c.get(t) || 0) / cNorm);
    if (dot > bestScore) { bestScore = dot; best = task; }
  }
  return bestScore >= minSim ? best : "unknown";
}

export async function optimizedLlmCall(prompt, llmFn, { taskTag, maxTokens, maxRetries = 2 } = {}) {
  const task = taskTag || classifyTask(prompt);
  const cacheKey = \`\${task}|\${prompt}\`;
  const now = Date.now();
  const cached = responseCache.get(cacheKey);
  if (cached && now - cached.ts <= CACHE_TTL_MS) return { ...cached.value, cacheHit: true };

  const model = ROUTING_MAP[task] || DEFAULT_MODEL;
  const effectiveMaxTokens = CAP_TASKS.has(task) ? CAP_TOKENS : maxTokens;

  let lastErr;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await llmFn({ prompt, model, maxTokens: effectiveMaxTokens });
      const value = {
        response,
        taskTag: task,
        model,
        routed: model !== DEFAULT_MODEL,
        maxTokens: effectiveMaxTokens,
        capped: CAP_TASKS.has(task),
        cacheHit: false,
      };
      responseCache.set(cacheKey, { ts: now, value });
      return value;
    } catch (err) {
      lastErr = err;
      if (attempt < maxRetries) await new Promise((r) => setTimeout(r, 500 * 2 ** attempt));
    }
  }
  throw lastErr;
}
`;
}

export function MiddlewareCard({ policy }) {
  const [lang, setLang] = useState("python");
  const [copied, setCopied] = useState(false);
  const [testPrompt, setTestPrompt] = useState("Extract date from invoice #402");

  const safePolicy = useMemo(
    () => ({
      default_model: policy?.default_model || "openai/gpt-oss-120b",
      routing: policy?.routing || {},
      cap_tasks: policy?.cap_tasks || [],
      cap_tokens: policy?.cap_tokens || 120,
      ttl_hours: policy?.ttl_hours || 24,
      task_examples: policy?.task_examples || {},
    }),
    [policy]
  );

  const code = useMemo(
    () => (lang === "python" ? buildPythonCode(safePolicy) : buildJsCode(safePolicy)),
    [lang, safePolicy]
  );

  const preview = useMemo(() => {
    const { task, score } = classifyPromptLocal(testPrompt, safePolicy.task_examples);
    const model = safePolicy.routing[task] || safePolicy.default_model;
    const capped = safePolicy.cap_tasks.includes(task);
    return {
      task,
      score,
      model,
      routed: model !== safePolicy.default_model,
      capped,
      capTokens: safePolicy.cap_tokens,
    };
  }, [testPrompt, safePolicy]);

  const copyCode = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
    }
  };

  const downloadCode = () => {
    const ext = lang === "python" ? "py" : "js";
    const blob = new Blob([code], { type: "text/plain;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `llm_optimizer_middleware.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="card col-12">
      <div className="card-head">
        <div>
          <h2 className="card-title">Drop-in Middleware Function (Prompt → Optimizer → LLM)</h2>
          <p className="card-desc">
            Auto-generated wrapper combining task classification, {safePolicy.ttl_hours}h exact cache, quality-approved model routing, output cap ({safePolicy.cap_tokens} tokens), and retries
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <div className="seg" role="tablist" aria-label="Middleware language">
            <button type="button" className={lang === "python" ? "active" : ""} onClick={() => setLang("python")}>
              Python
            </button>
            <button type="button" className={lang === "js" ? "active" : ""} onClick={() => setLang("js")}>
              JavaScript / TS
            </button>
          </div>
          <button type="button" className="btn-secondary" onClick={copyCode}>
            {copied ? "Copied!" : "Copy Code"}
          </button>
          <button type="button" className="btn-secondary" onClick={downloadCode}>
            Download .{lang === "python" ? "py" : "js"}
          </button>
        </div>
      </div>

      <div className="mw-sim">
        <label className="field" style={{ flex: 1, minWidth: 240 }}>
          Test Prompt Classification &amp; Routing Live
          <input
            type="text"
            value={testPrompt}
            onChange={(e) => setTestPrompt(e.target.value)}
            placeholder="Type any user prompt to see how the middleware routes it..."
          />
        </label>
        <div className="mw-badges">
          <span className="mw-chip">
            <span className="mw-chip-lbl">Task</span>
            <strong className="mono">{preview.task}</strong>
          </span>
          <span className="mw-chip">
            <span className="mw-chip-lbl">Model</span>
            <strong className="mono" style={{ color: preview.routed ? "var(--g)" : "var(--tx)" }}>
              {preview.model}
            </strong>
          </span>
          <span className="mw-chip">
            <span className="mw-chip-lbl">Output Cap</span>
            <strong className="mono" style={{ color: preview.capped ? "var(--o)" : "var(--mut)" }}>
              {preview.capped ? `${preview.capTokens} tokens` : "Uncapped"}
            </strong>
          </span>
        </div>
      </div>

      <pre className="code-block mono">
        <code>{code}</code>
      </pre>
    </div>
  );
}
