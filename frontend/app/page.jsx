"use client";
import { useEffect, useState } from "react";
import { DailyChart, SavingsChart, TaskChart, FeatureChart, CallsChart } from "../components/Charts";
import { MiddlewareCard } from "../components/MiddlewareCard";

const usd = (x) => {
  const n = Number(x || 0);
  return "$" + n.toFixed(n > 0 && n < 10 ? 4 : 2);
};
const num = (x) => Number(x || 0).toLocaleString();
const compact = (x) => {
  const n = Number(x || 0);
  if (n >= 1_000_000) return (n / 1_000_000).toFixed(2) + "M";
  if (n >= 1_000) return (n / 1_000).toFixed(1) + "K";
  return n.toLocaleString();
};
const fmtBytes = (bytes) => {
  if (!bytes) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
};

const FALLBACK_MODELS = [
  { id: "llama-3.3-70b-versatile", label: "Llama 3.3 70B Versatile (Recommended)" },
  { id: "openai/gpt-oss-20b", label: "OpenAI GPT-OSS 20B" },
  { id: "openai/gpt-oss-120b", label: "OpenAI GPT-OSS 120B" },
  { id: "llama-3.1-8b-instant", label: "Llama 3.1 8B Instant (Fastest)" },
  { id: "qwen/qwen3-32b", label: "Qwen3 32B" },
];

const STRATEGY_COLORS = {
  "Fix failed retries": "#f43f5e",
  "Cache repeats": "#0ea5e9",
  "Route to cheaper model": "#10b981",
  "Cap output": "#f59e0b",
};

const PIPELINE_STEPS = [
  "Traces CSV",
  "Cost Engine",
  "Task Detection",
  "Waste Detection",
  "Quality Gate",
  "Savings + Forecast",
];

function DropZone({ label, hint, file, onPick, onClear }) {
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer?.files?.[0];
    if (f) onPick(f);
  };

  return (
    <div
      className={`dropzone${file ? " has-file" : ""}${dragging ? " dragging" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
    >
      <input
        type="file"
        accept=".csv"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) onPick(f);
        }}
      />
      <div className="drop-badge" aria-hidden="true">
        {file ? (
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
            <polyline points="20 6 9 17 4 12" />
          </svg>
        ) : (
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
            <polyline points="17 8 12 3 7 8" />
            <line x1="12" y1="3" x2="12" y2="15" />
          </svg>
        )}
      </div>
      <div className="drop-meta">
        <div className="drop-label">{label}</div>
        <div className="drop-sub">
          {file ? `${file.name} · ${fmtBytes(file.size)}` : hint}
        </div>
      </div>
      {file && (
        <button
          type="button"
          className="clear-file"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            onClear();
          }}
        >
          Clear
        </button>
      )}
    </div>
  );
}

export default function Home() {
  const [data, setData] = useState(null);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [loading, setLoading] = useState(true);
  const [studioOpen, setStudioOpen] = useState(true);
  const [theme, setTheme] = useState("dark");

  const [files, setFiles] = useState({});
  const [config, setConfig] = useState({
    groq_configured: false,
    langsmith_configured: false,
    default_langsmith_url: "https://api.smith.langchain.com",
    default_judge_model: "llama-3.3-70b-versatile",
    groq_models: FALLBACK_MODELS,
  });
  const [traceMode, setTraceMode] = useState("upload");
  const [langsmithApiKey, setLangsmithApiKey] = useState("");
  const [langsmithProject, setLangsmithProject] = useState("");
  const [langsmithDays, setLangsmithDays] = useState(7);
  const [langsmithLimit, setLangsmithLimit] = useState(500);
  const [langsmithUrl, setLangsmithUrl] = useState("https://api.smith.langchain.com");
  const [qualityMode, setQualityMode] = useState("upload");
  const [groqApiKey, setGroqApiKey] = useState("");
  const [groqModel, setGroqModel] = useState("llama-3.3-70b-versatile");
  const [customModel, setCustomModel] = useState("");
  const [altModel, setAltModel] = useState("");
  const [samplesPerTask, setSamplesPerTask] = useState(5);
  const [threshold, setThreshold] = useState(2.0);
  const [ttlHours, setTtlHours] = useState(24);

  useEffect(() => {
    const saved = typeof window !== "undefined" ? localStorage.getItem("llm-opt-theme") : null;
    const prefersDark = typeof window !== "undefined" && window.matchMedia?.("(prefers-color-scheme: dark)")?.matches;
    const initial = saved || (prefersDark ? "dark" : "dark");
    setTheme(initial);
    document.documentElement.setAttribute("data-theme", initial);
  }, []);

  const toggleTheme = () => {
    const next = theme === "dark" ? "light" : "dark";
    setTheme(next);
    localStorage.setItem("llm-opt-theme", next);
    document.documentElement.setAttribute("data-theme", next);
  };

  const load = () => {
    setLoading(true);
    fetch("/api/analysis")
      .then((r) => {
        if (!r.ok) throw new Error(`Backend returned ${r.status}`);
        return r.json();
      })
      .then((d) => {
        setData(d);
        setErr("");
      })
      .catch((e) => setErr(`${e.message}. Is the Python backend running on port 8000?`))
      .finally(() => setLoading(false));

    fetch("/api/config")
      .then((r) => (r.ok ? r.json() : null))
      .then((c) => {
        if (c) {
          setConfig(c);
          if (c.default_judge_model) setGroqModel(c.default_judge_model);
          if (c.default_langsmith_url) setLangsmithUrl(c.default_langsmith_url);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    load();
  }, []);

  const analyze = async () => {
    if (traceMode === "langsmith") {
      if (!langsmithApiKey.trim() && !config.langsmith_configured) {
        setErr("Enter a LangSmith API key or set LANGSMITH_API_KEY on the server.");
        return;
      }
      if (!langsmithProject.trim()) {
        setErr("Enter your LangSmith project name.");
        return;
      }
    }

    const selectedModel = groqModel === "__custom__" ? customModel.trim() : groqModel;
    if (qualityMode === "groq") {
      if (!groqApiKey.trim() && !config.groq_configured) {
        setErr("Enter a Groq API key (get a free key at console.groq.com) or set GROQ_API_KEY on the server.");
        return;
      }
      if (!selectedModel) {
        setErr("Enter a Groq model ID.");
        return;
      }
    }

    setBusy(true);
    setErr("");
    const f = new FormData();
    f.append("trace_mode", traceMode);
    if (traceMode === "langsmith") {
      if (langsmithApiKey.trim()) f.append("langsmith_api_key", langsmithApiKey.trim());
      f.append("langsmith_project", langsmithProject.trim());
      f.append("langsmith_days", String(langsmithDays || 7));
      f.append("langsmith_limit", String(langsmithLimit || 500));
      if (langsmithUrl.trim()) f.append("langsmith_url", langsmithUrl.trim());
    } else if (files.traces) {
      f.append("traces", files.traces);
    }
    if (files.pricing) f.append("pricing", files.pricing);
    f.append("quality_mode", qualityMode);

    if (qualityMode === "upload") {
      if (files.quality) f.append("quality", files.quality);
    } else if (qualityMode === "groq") {
      if (groqApiKey.trim()) f.append("groq_api_key", groqApiKey.trim());
      f.append("groq_model", selectedModel);
      if (altModel.trim()) f.append("alternative_model", altModel.trim());
      f.append("samples_per_task", String(samplesPerTask || 5));
    }

    const params = new URLSearchParams({
      threshold: String(Number.isFinite(Number(threshold)) ? threshold : 2.0),
      ttl_hours: String(Math.max(1, parseInt(ttlHours || 24, 10))),
    });

    try {
      const r = await fetch(`/api/analyze?${params.toString()}`, { method: "POST", body: f });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Analysis failed");
      setData(j);
      setErr("");
    } catch (e) {
      setErr(e.message);
    }
    setBusy(false);
  };

  const downloadGeneratedCsv = () => {
    if (!data?.quality_csv) return;
    const blob = new Blob([data.quality_csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "quality_evaluations.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  const S = data?.summary;
  const K = S?.kpi;
  const I = data?.ingestion;
  const models = config.groq_models?.length ? config.groq_models : FALLBACK_MODELS;

  const qualityBadge = () => {
    if (!data) return null;
    if (data.quality_source === "groq") return `Groq Judge · ${data.quality_model} (${data.quality_rows} rows)`;
    if (data.quality_source === "upload") return `Uploaded CSV (${data.quality_rows} rows)`;
    if (data.quality_source === "bundled") return `Bundled sample (${data.quality_rows} rows)`;
    return "No quality data";
  };

  const pctReduction = K?.total ? (100 * K.saving) / K.total : 0;
  const optimizedSpend = K ? Math.max(0, K.total - K.saving) : 0;
  const forecast7d = S?.forecast?.reduce((acc, r) => acc + Number(r[1] || 0), 0) || 0;
  const maxRecSaving = data?.recommendations?.length
    ? Math.max(...data.recommendations.map((r) => Number(r.saving_usd || 0)), 0.0001)
    : 1;

  return (
    <div className="page-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-icon" aria-hidden="true">
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 2v4" />
                <path d="m16.24 7.76 2.83-2.83" />
                <path d="M18 12h4" />
                <path d="m16.24 16.24 2.83 2.83" />
                <path d="M12 18v4" />
                <path d="m4.93 19.07 2.83-2.83" />
                <path d="M2 12h4" />
                <path d="m4.93 4.93 2.83 2.83" />
                <circle cx="12" cy="12" r="3" />
              </svg>
            </div>
            <div>
              <h1 className="brand-title">
                LLM Cost Optimizer
                <span className="pill pill-accent" style={{ padding: "2px 8px", fontSize: 10.5 }}>FinOps Studio</span>
              </h1>
              <div className="brand-sub">
                {S ? (
                  <span className="mono">
                    {S.start} → {S.end} · {num(K.calls)} API traces
                  </span>
                ) : (
                  "Quality-gated LLM trace analysis & spend forecasting"
                )}
              </div>
            </div>
          </div>

          <div className="topbar-actions">
            {data && (
              <span className="pill">
                <span className="pill-dot" />
                {qualityBadge()}
              </span>
            )}
            <button type="button" className="icon-btn" onClick={() => setStudioOpen((v) => !v)}>
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <line x1="4" y1="21" x2="4" y2="14" />
                <line x1="4" y1="10" x2="4" y2="3" />
                <line x1="12" y1="21" x2="12" y2="12" />
                <line x1="12" y1="8" x2="12" y2="3" />
                <line x1="20" y1="21" x2="20" y2="16" />
                <line x1="20" y1="12" x2="20" y2="3" />
                <line x1="1" y1="14" x2="7" y2="14" />
                <line x1="9" y1="8" x2="15" y2="8" />
                <line x1="17" y1="16" x2="23" y2="16" />
              </svg>
              {studioOpen ? "Hide Setup" : "Configure & Upload"}
            </button>
            <button type="button" className="icon-btn" onClick={toggleTheme} aria-label="Toggle color theme">
              {theme === "dark" ? (
                <>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <circle cx="12" cy="12" r="5" />
                    <line x1="12" y1="1" x2="12" y2="3" />
                    <line x1="12" y1="21" x2="12" y2="23" />
                    <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
                    <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
                    <line x1="1" y1="12" x2="3" y2="12" />
                    <line x1="21" y1="12" x2="23" y2="12" />
                    <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
                    <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
                  </svg>
                  Light
                </>
              ) : (
                <>
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
                  </svg>
                  Dark
                </>
              )}
            </button>
          </div>
        </div>
      </header>

      <main className="wrap">
        {studioOpen && (
          <section className="card studio" aria-label="Analysis Configuration">
            <div className="studio-head">
              <div className="studio-head-left">
                <div className="studio-icon" aria-hidden="true">
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                    <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                    <polyline points="14 2 14 8 20 8" />
                    <line x1="16" y1="13" x2="8" y2="13" />
                    <line x1="16" y1="17" x2="8" y2="17" />
                  </svg>
                </div>
                <div>
                  <div className="card-title">Trace & Quality Evaluation Studio</div>
                  <div className="card-desc">Drop your LangSmith/LLM trace exports or run on the bundled 30-day synthetic dataset</div>
                </div>
              </div>
              <span className="pill mono" style={{ fontSize: 11 }}>
                {traceMode === "langsmith"
                  ? `LangSmith: ${langsmithProject.trim() || "configure project"}`
                  : files.traces
                    ? `Custom CSV: ${files.traces.name}`
                    : "Default: datasets/traces.csv (3,768 calls)"}
              </span>
            </div>

            <div className="studio-body">
              <div className="qsection">
                <div className="qhead">
                  <div>
                    <div className="card-title" style={{ fontSize: 13.5 }}>Trace Data Source</div>
                    <div className="card-desc">Upload a CSV export or fetch live LLM runs directly from LangSmith</div>
                  </div>
                  <div className="seg" role="tablist" aria-label="Trace data source">
                    <button
                      type="button"
                      className={traceMode === "upload" ? "active" : ""}
                      onClick={() => setTraceMode("upload")}
                    >
                      Upload CSV / Default
                    </button>
                    <button
                      type="button"
                      className={traceMode === "langsmith" ? "active" : ""}
                      onClick={() => setTraceMode("langsmith")}
                    >
                      Fetch from LangSmith
                    </button>
                  </div>
                </div>

                {traceMode === "upload" ? (
                  <div className="drop-grid">
                    <DropZone
                      label="traces.csv"
                      hint="Optional · defaults to bundled 3,768 calls"
                      file={files.traces}
                      onPick={(f) => setFiles((p) => ({ ...p, traces: f }))}
                      onClear={() => setFiles((p) => ({ ...p, traces: undefined }))}
                    />
                    <DropZone
                      label="pricing.csv"
                      hint="Optional · model token prices per 1M"
                      file={files.pricing}
                      onPick={(f) => setFiles((p) => ({ ...p, pricing: f }))}
                      onClear={() => setFiles((p) => ({ ...p, pricing: undefined }))}
                    />
                    {qualityMode === "upload" && (
                      <DropZone
                        label="quality_evaluations.csv"
                        hint="Optional · leave blank for retries & cache only"
                        file={files.quality}
                        onPick={(f) => setFiles((p) => ({ ...p, quality: f }))}
                        onClear={() => setFiles((p) => ({ ...p, quality: undefined }))}
                      />
                    )}
                  </div>
                ) : (
                  <>
                    <div className="form-grid">
                      <label className="field">
                        LangSmith API Key
                        <input
                          type="password"
                          value={langsmithApiKey}
                          onChange={(e) => setLangsmithApiKey(e.target.value)}
                          placeholder={config.langsmith_configured ? "Using server LANGSMITH_API_KEY (override optional)" : "lsv2_pt_..."}
                          autoComplete="off"
                        />
                      </label>

                      <label className="field">
                        Project Name
                        <input
                          type="text"
                          value={langsmithProject}
                          onChange={(e) => setLangsmithProject(e.target.value)}
                          placeholder="e.g. default or my-llm-app"
                        />
                      </label>

                      <label className="field">
                        Lookback Days <span className="field-hint">(1–90)</span>
                        <input
                          type="number"
                          min={1}
                          max={90}
                          value={langsmithDays}
                          onChange={(e) => setLangsmithDays(Number(e.target.value))}
                        />
                      </label>

                      <label className="field">
                        Max LLM Runs <span className="field-hint">(up to 2,000)</span>
                        <input
                          type="number"
                          min={1}
                          max={2000}
                          value={langsmithLimit}
                          onChange={(e) => setLangsmithLimit(Number(e.target.value))}
                        />
                      </label>

                      <label className="field">
                        LangSmith Endpoint
                        <input
                          type="text"
                          value={langsmithUrl}
                          onChange={(e) => setLangsmithUrl(e.target.value)}
                          placeholder="https://api.smith.langchain.com"
                        />
                      </label>
                    </div>

                    <div className="drop-grid">
                      <DropZone
                        label="pricing.csv"
                        hint="Optional · model token prices per 1M"
                        file={files.pricing}
                        onPick={(f) => setFiles((p) => ({ ...p, pricing: f }))}
                        onClear={() => setFiles((p) => ({ ...p, pricing: undefined }))}
                      />
                      {qualityMode === "upload" && (
                        <DropZone
                          label="quality_evaluations.csv"
                          hint="Optional · leave blank for retries & cache only"
                          file={files.quality}
                          onPick={(f) => setFiles((p) => ({ ...p, quality: f }))}
                          onClear={() => setFiles((p) => ({ ...p, quality: undefined }))}
                        />
                      )}
                    </div>
                    <div className="note">
                      Queries LLM runs directly from LangSmith&apos;s REST API (<span className="mono">/api/v1/runs/query</span>) and normalizes tokens, latency, errors, and prompts into the optimizer pipeline. Keys are not stored.
                    </div>
                  </>
                )}
              </div>

              <div className="qsection">
                <div className="qhead">
                  <div>
                    <div className="card-title" style={{ fontSize: 13.5 }}>Quality Gate Evaluation Mode</div>
                    <div className="card-desc">Verify model routing &amp; output token capping don&apos;t degrade answer quality</div>
                  </div>
                  <div className="seg" role="tablist" aria-label="Quality evaluation source">
                    <button
                      type="button"
                      className={qualityMode === "upload" ? "active" : ""}
                      onClick={() => setQualityMode("upload")}
                    >
                      Upload Quality CSV
                    </button>
                    <button
                      type="button"
                      className={qualityMode === "groq" ? "active" : ""}
                      onClick={() => setQualityMode("groq")}
                    >
                      Generate with Groq Free API
                    </button>
                    <button
                      type="button"
                      className={qualityMode === "none" ? "active" : ""}
                      onClick={() => setQualityMode("none")}
                    >
                      Retries &amp; Cache Only
                    </button>
                  </div>
                </div>

                {qualityMode === "groq" && (
                  <>
                    <div className="form-grid">
                      <label className="field">
                        Groq API Key
                        <input
                          type="password"
                          value={groqApiKey}
                          onChange={(e) => setGroqApiKey(e.target.value)}
                          placeholder={config.groq_configured ? "Using server GROQ_API_KEY (override optional)" : "gsk_..."}
                          autoComplete="off"
                        />
                      </label>

                      <label className="field">
                        Groq Judge Model
                        <select value={groqModel} onChange={(e) => setGroqModel(e.target.value)}>
                          {models.map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.label}
                            </option>
                          ))}
                          <option value="__custom__">Custom model ID…</option>
                        </select>
                      </label>

                      {groqModel === "__custom__" && (
                        <label className="field">
                          Custom Groq Model ID
                          <input
                            type="text"
                            value={customModel}
                            onChange={(e) => setCustomModel(e.target.value)}
                            placeholder="e.g. llama-3.3-70b-versatile"
                          />
                        </label>
                      )}

                      <label className="field">
                        Alternative Model <span className="field-hint">(routing target)</span>
                        <input
                          type="text"
                          value={altModel}
                          onChange={(e) => setAltModel(e.target.value)}
                          placeholder="Auto (cheapest in pricing.csv)"
                        />
                      </label>

                      <label className="field">
                        Samples per task <span className="field-hint">(1–20 calls/task)</span>
                        <input
                          type="number"
                          min={1}
                          max={20}
                          value={samplesPerTask}
                          onChange={(e) => setSamplesPerTask(Number(e.target.value))}
                        />
                      </label>
                    </div>
                    <div className="note">
                      Samples up to {samplesPerTask || 5} successful calls per task (prioritizing unique prompts) for both routing and output capping (&gt;150 tokens) via Groq&apos;s LLM-as-a-Judge. Keys are never persisted.
                    </div>
                  </>
                )}

                {qualityMode === "upload" && (
                  <div className="note">
                    Upload your own <span className="mono">quality_evaluations.csv</span> above, or leave it empty to evaluate retries and exact-match caching safely without routing or capping.
                  </div>
                )}

                {qualityMode === "none" && (
                  <div className="note">
                    Quality-gated optimizations (model routing &amp; output capping) will be skipped; only failed retries and exact-match cache hits are calculated.
                  </div>
                )}
              </div>

              <div className="studio-footer">
                <div className="params-inline">
                  <label className="param-chip">
                    Max quality loss (%)
                    <input
                      type="number"
                      step="0.5"
                      min="0"
                      max="50"
                      value={threshold}
                      onChange={(e) => setThreshold(Number(e.target.value))}
                    />
                  </label>
                  <label className="param-chip">
                    Cache TTL (hours)
                    <input
                      type="number"
                      min="1"
                      max="720"
                      value={ttlHours}
                      onChange={(e) => setTtlHours(Number(e.target.value))}
                    />
                  </label>
                </div>

                <button type="button" className="btn-primary" onClick={analyze} disabled={busy}>
                  {busy ? (
                    <>
                      <svg className="spin" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4">
                        <path d="M21 12a9 9 0 1 1-6.219-8.56" />
                      </svg>
                      {qualityMode === "groq" ? "Scoring with Groq & Analyzing…" : "Running Analysis…"}
                    </>
                  ) : (
                    <>
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round">
                        <polygon points="5 3 19 12 5 21 5 3" />
                      </svg>
                      Run Optimization Analysis
                    </>
                  )}
                </button>
              </div>
            </div>
          </section>
        )}

        {err && (
          <div className="err" role="alert">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--r)" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" style={{ flexShrink: 0 }}>
              <circle cx="12" cy="12" r="10" />
              <line x1="12" y1="8" x2="12" y2="12" />
              <line x1="12" y1="16" x2="12.01" y2="16" />
            </svg>
            <span>{err}</span>
          </div>
        )}

        <div className="pipe-wrap">
          <div className="pipe">
            {PIPELINE_STEPS.map((s, i) => (
              <span key={s} style={{ display: "contents" }}>
                <span className="pipe-step">
                  <span className="pipe-num">{i + 1}</span>
                  {s}
                </span>
                {i < PIPELINE_STEPS.length - 1 && <span className="pipe-arrow">→</span>}
              </span>
            ))}
          </div>
          {I && (
            <div className="ingest-chips mono">
              <span className="ingest-chip">{num(I.rows_used)} rows used</span>
              {I.duplicate_ids_dropped > 0 && <span className="ingest-chip">{I.duplicate_ids_dropped} dupes dropped</span>}
              {I.invalid_rows_dropped > 0 && <span className="ingest-chip">{I.invalid_rows_dropped} invalid dropped</span>}
              <span className="ingest-chip">{I.unpriced_calls} unpriced</span>
            </div>
          )}
        </div>

        {loading && !S && (
          <div className="skeleton-grid">
            <div className="skeleton" />
            <div className="skeleton" />
            <div className="skeleton" />
          </div>
        )}

        {S && (
          <>
            <section className="hero-grid">
              <div className="card hero-card">
                <div className="card-head" style={{ marginBottom: 12 }}>
                  <div>
                    <h2 className="card-title">Spend &amp; Optimization Waterfall</h2>
                    <p className="card-desc">Sequential non-overlapping savings across retries, caching, routing, and output capping</p>
                  </div>
                  <span className="status-pill ok mono">-{pctReduction.toFixed(1)}% Spend Reduction</span>
                </div>

                <div className="hero-metrics">
                  <div>
                    <div className="hero-stat-label">Actual Spend</div>
                    <div className="hero-stat-val mono">{usd(K.total)}</div>
                    <div className="hero-stat-sub">{num(K.calls)} total calls</div>
                  </div>
                  <div>
                    <div className="hero-stat-label">Potential Savings</div>
                    <div className="hero-stat-val green mono">{usd(K.saving)}</div>
                    <div className="hero-stat-sub">Quality-gated (≤ {S.thresh}% loss)</div>
                  </div>
                  <div>
                    <div className="hero-stat-label">Optimized Spend</div>
                    <div className="hero-stat-val mono">{usd(optimizedSpend)}</div>
                    <div className="hero-stat-sub">7-day raw forecast: {usd(forecast7d)}</div>
                  </div>
                </div>

                <div className="waterfall-bar" aria-label="Savings composition">
                  {Object.entries(S.savings).map(([name, val]) => {
                    const pct = K.saving > 0 ? (val / K.saving) * 100 : 0;
                    if (pct <= 0) return null;
                    return (
                      <div
                        key={name}
                        title={`${name}: ${usd(val)} (${pct.toFixed(1)}% of savings)`}
                        style={{
                          width: `${pct}%`,
                          background: STRATEGY_COLORS[name] || "var(--a)",
                          borderRadius: 4,
                        }}
                      />
                    );
                  })}
                </div>

                <div className="waterfall-legend">
                  {Object.entries(S.savings).map(([name, val]) => (
                    <span key={name} className="legend-item">
                      <span className="legend-dot" style={{ background: STRATEGY_COLORS[name] || "var(--a)" }} />
                      <span>{name}:</span>
                      <strong className="mono">{usd(val)}</strong>
                    </span>
                  ))}
                </div>
              </div>

              <div className="kpi-grid">
                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Token Volume</span>
                    <span className="kpi-icon" style={{ background: "var(--a-soft)", color: "var(--a)" }}>Σ</span>
                  </div>
                  <div className="kpi-val mono">{compact(K.in_tok + K.out_tok)}</div>
                  <div className="kpi-foot mono">{compact(K.in_tok)} in · {compact(K.out_tok)} out</div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Median Latency</span>
                    <span className="kpi-icon" style={{ background: "var(--b-soft)", color: "var(--b)" }}>⚡</span>
                  </div>
                  <div className="kpi-val mono">{num(K.p50)} ms</div>
                  <div className="kpi-foot">p50 on successful calls</div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Failed &amp; Retries</span>
                    <span className="kpi-icon" style={{ background: "var(--r-soft)", color: "var(--r)" }}>!</span>
                  </div>
                  <div className="kpi-val mono">{num(K.failed)}</div>
                  <div className="kpi-foot mono">
                    {num(S.retries?.retry_calls)} retries · {usd(S.retries?.failed_cost)} wasted
                  </div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Cache Candidates</span>
                    <span className="kpi-icon" style={{ background: "var(--b-soft)", color: "var(--b)" }}>↺</span>
                  </div>
                  <div className="kpi-val mono">{num(K.cache)}</div>
                  <div className="kpi-foot">Exact prompt hits within TTL</div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Routable Calls</span>
                    <span className="kpi-icon" style={{ background: "var(--g-soft)", color: "var(--g)" }}>⇄</span>
                  </div>
                  <div className="kpi-val mono">{num(K.routed)}</div>
                  <div className="kpi-foot">Approved cheaper model swaps</div>
                </div>

                <div className="kpi-tile">
                  <div className="kpi-top">
                    <span className="kpi-label">Output-Capped</span>
                    <span className="kpi-icon" style={{ background: "var(--o-soft)", color: "var(--o)" }}>✂</span>
                  </div>
                  <div className="kpi-val mono">{num(K.capped)}</div>
                  <div className="kpi-foot">Calls &gt;150 tok capped at 120</div>
                </div>
              </div>
            </section>

            <section className="bento">
              <div className="card col-12">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Daily Spend: Actual vs After Optimization &amp; 7-Day Forecast</h2>
                    <p className="card-desc">Daily API cost trajectory with 90% forecast confidence band</p>
                  </div>
                  <span className="pill mono" style={{ fontSize: 11.5 }}>
                    7-day projection: {usd(forecast7d)}
                  </span>
                </div>
                <DailyChart daily={S.daily} forecast={S.forecast} />
              </div>

              <div className="card col-6">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Savings by Strategy</h2>
                    <p className="card-desc">Non-overlapping waterfall attribution (no double-counting)</p>
                  </div>
                </div>
                <SavingsChart savings={S.savings} />
              </div>

              <div className="card col-6">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Spend vs Savings by Task</h2>
                    <p className="card-desc">Cost breakdown across detected or tagged task categories</p>
                  </div>
                </div>
                <TaskChart task={S.task} />
              </div>

              <div className="card col-5">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Spend by Application Feature</h2>
                    <p className="card-desc">Share of total LLM spend by <span className="mono">feature_tag</span></p>
                  </div>
                </div>
                <FeatureChart feature={S.feature} />
              </div>

              <div className="card col-7">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Daily Request Volume &amp; Waste Breakdown</h2>
                    <p className="card-desc">Successful executions, cache-hit candidates, and failed requests</p>
                  </div>
                </div>
                <CallsChart daily={S.daily} />
              </div>

              <div className="card col-6">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Quality Gate Matrix</h2>
                    <p className="card-desc">Accepted only when mean quality loss ≤ <span className="mono">{S.thresh}%</span></p>
                  </div>
                  <span className="pill" style={{ fontSize: 11 }}>{qualityBadge()}</span>
                </div>

                {S.quality.length > 0 ? (
                  <div className="tw">
                    <table>
                      <thead>
                        <tr>
                          <th>Optimization</th>
                          <th>Task</th>
                          <th>Avg Loss</th>
                          <th>Decision</th>
                        </tr>
                      </thead>
                      <tbody>
                        {S.quality.map((r, i) => {
                          const loss = Number(r[2] || 0);
                          const accepted = r[3] === "accept";
                          const barPct = Math.min(100, Math.max(4, (loss / Math.max(S.thresh * 2, 10)) * 100));
                          return (
                            <tr key={i}>
                              <td>
                                <span className="opt-tag">
                                  {r[0] === "model_routing" ? "⇄ Route model" : "✂ Cap output"}
                                </span>
                              </td>
                              <td style={{ fontWeight: 600 }}>{r[1]}</td>
                              <td>
                                <div className="loss-cell">
                                  <div className="loss-track">
                                    <div
                                      className="loss-fill"
                                      style={{
                                        width: `${barPct}%`,
                                        background: accepted ? "var(--g)" : "var(--r)",
                                      }}
                                    />
                                  </div>
                                  <span className="mono">{loss.toFixed(2)}%</span>
                                </div>
                              </td>
                              <td>
                                <span className={`status-pill ${accepted ? "ok" : "no"}`}>{r[3]}</span>
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <div className="empty-state">
                    No quality evaluations applied. Upload a <span className="mono">quality_evaluations.csv</span> or generate evaluations with Groq above.
                  </div>
                )}

                {data?.quality_csv && (
                  <div style={{ marginTop: 14 }}>
                    <button type="button" className="btn-secondary" onClick={downloadGeneratedCsv}>
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4" />
                        <polyline points="7 10 12 15 17 10" />
                        <line x1="12" y1="15" x2="12" y2="3" />
                      </svg>
                      Download generated quality_evaluations.csv
                    </button>
                  </div>
                )}
              </div>

              <div className="card col-6">
                <div className="card-head">
                  <div>
                    <h2 className="card-title">Ranked Action Playbook</h2>
                    <p className="card-desc">Prioritized optimizations ordered by net dollar impact</p>
                  </div>
                </div>

                <div className="rec-list">
                  {data.recommendations.map((r, idx) => {
                    const widthPct = Math.max(3, (Number(r.saving_usd || 0) / maxRecSaving) * 100);
                    return (
                      <div className="rec-item" key={r.strategy}>
                        <div className="rec-top">
                          <div className="rec-title-wrap">
                            <span className="rec-rank">{idx + 1}</span>
                            <span className="rec-name">{r.strategy}</span>
                          </div>
                          <span className="rec-saving mono">
                            +{usd(r.saving_usd)} ({r.pct_of_spend.toFixed(1)}%)
                          </span>
                        </div>
                        <div className="rec-bar-track">
                          <div className="rec-bar-fill" style={{ width: `${r.saving_usd > 0 ? widthPct : 0}%` }} />
                        </div>
                        <div className="rec-meta">
                          <span>{r.action}.</span>
                          <span className="mono">{num(r.calls_affected)} calls</span>
                        </div>
                      </div>
                    );
                  })}
                </div>

                <div className="note" style={{ marginTop: 12 }}>
                  Savings apply strictly in order: <strong>retries → cache → routing → output cap</strong>. Tasks marked <span className="mono">reject</span> or lacking evaluation data are excluded.
                </div>
              </div>

              <MiddlewareCard policy={S.policy} />
            </section>
          </>
        )}
      </main>
    </div>
  );
}
