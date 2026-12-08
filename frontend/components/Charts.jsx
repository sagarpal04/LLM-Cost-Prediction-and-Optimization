"use client";
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
  CartesianGrid,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
} from "recharts";

const PALETTE = {
  indigo: "#6366f1",
  emerald: "#10b981",
  rose: "#f43f5e",
  amber: "#f59e0b",
  sky: "#0ea5e9",
  violet: "#8b5cf6",
};

const SERIES_COLORS = [PALETTE.indigo, PALETTE.sky, PALETTE.emerald, PALETTE.amber, PALETTE.rose, PALETTE.violet];

const axisTick = { style: { fill: "var(--mut)" }, fontSize: 11.5 };

const fmtUsd = (v) => {
  const n = Number(v || 0);
  return "$" + n.toFixed(n > 0 && n < 10 ? 3 : 2);
};

function CustomTooltip({ active, payload, label, mode = "usd" }) {
  if (!active || !payload || !payload.length) return null;
  return (
    <div
      style={{
        background: "var(--bg-elev)",
        border: "1px solid var(--bd-strong)",
        borderRadius: 11,
        padding: "10px 12px",
        boxShadow: "var(--shadow-md)",
        minWidth: 165,
        fontSize: 12,
      }}
    >
      {label !== undefined && label !== "" && (
        <div style={{ fontWeight: 700, color: "var(--tx)", marginBottom: 6, fontSize: 12 }}>{label}</div>
      )}
      <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
        {payload.map((entry, idx) => {
          const val = entry.value;
          const formatted = Array.isArray(val)
            ? val.map(fmtUsd).join(" – ")
            : mode === "count"
              ? Number(val || 0).toLocaleString()
              : fmtUsd(val);
          return (
            <div key={idx} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 14 }}>
              <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--tx-sec)" }}>
                <span
                  style={{
                    width: 8,
                    height: 8,
                    borderRadius: 3,
                    background: entry.color || entry.payload?.fill || PALETTE.indigo,
                    flexShrink: 0,
                  }}
                />
                {entry.name}
              </span>
              <span className="mono" style={{ fontWeight: 700, color: "var(--tx)" }}>
                {formatted}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

const ChartBox = ({ h = 265, children }) => (
  <div style={{ width: "100%", height: h }}>
    <ResponsiveContainer>{children}</ResponsiveContainer>
  </div>
);

export function DailyChart({ daily, forecast }) {
  const rows = daily.map((r) => ({
    d: r[0].slice(5),
    actual: r[1],
    optimized: Math.max(0, r[1] - r[7]),
  }));
  if (rows.length && forecast.length) rows[rows.length - 1].forecast = rows[rows.length - 1].actual;
  forecast.forEach((r) => rows.push({ d: r[0].slice(5), forecast: r[1], band: [r[2], r[3]] }));

  return (
    <ChartBox h={310}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="actualFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor={PALETTE.indigo} stopOpacity={0.22} />
            <stop offset="95%" stopColor={PALETTE.indigo} stopOpacity={0.0} />
          </linearGradient>
          <linearGradient id="optFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor={PALETTE.emerald} stopOpacity={0.2} />
            <stop offset="95%" stopColor={PALETTE.emerald} stopOpacity={0.0} />
          </linearGradient>
        </defs>
        <CartesianGrid stroke="var(--bd)" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="d" tick={axisTick} tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={24} />
        <YAxis tick={axisTick} tickLine={false} axisLine={false} tickFormatter={(v) => "$" + Number(v).toFixed(2)} width={56} />
        <Tooltip content={<CustomTooltip mode="usd" />} />
        <Legend wrapperStyle={{ fontSize: 12, paddingTop: 8 }} />
        <Area dataKey="band" name="90% forecast band" stroke="none" fill={PALETTE.amber} fillOpacity={0.18} />
        <Area type="monotone" dataKey="actual" name="Actual spend" stroke={PALETTE.indigo} strokeWidth={2.2} fill="url(#actualFill)" dot={false} />
        <Area type="monotone" dataKey="optimized" name="After optimization" stroke={PALETTE.emerald} strokeWidth={2.2} fill="url(#optFill)" dot={false} />
        <Line type="monotone" dataKey="forecast" name="7-day forecast" stroke={PALETTE.amber} strokeWidth={2.2} strokeDasharray="5 4" dot={false} />
      </ComposedChart>
    </ChartBox>
  );
}

export function SavingsChart({ savings }) {
  const data = Object.entries(savings)
    .map(([name, value]) => ({ name, value }))
    .sort((x, y) => y.value - x.value);
  const col = [PALETTE.emerald, PALETTE.sky, PALETTE.amber, PALETTE.indigo];

  return (
    <ChartBox h={265}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 18, left: 10, bottom: 4 }}>
        <CartesianGrid stroke="var(--bd)" strokeDasharray="3 3" horizontal={false} />
        <XAxis type="number" tick={axisTick} tickLine={false} axisLine={false} tickFormatter={(v) => "$" + Number(v).toFixed(2)} />
        <YAxis type="category" dataKey="name" tick={{ style: { fill: "var(--tx-sec)", fontWeight: 600 }, fontSize: 11.5 }} tickLine={false} axisLine={false} width={145} />
        <Tooltip content={<CustomTooltip mode="usd" />} cursor={{ fill: "var(--bg-soft)", opacity: 0.45 }} />
        <Bar dataKey="value" name="Estimated saving" radius={[0, 7, 7, 0]} barSize={22}>
          {data.map((_, i) => (
            <Cell key={i} fill={col[i % col.length]} />
          ))}
        </Bar>
      </BarChart>
    </ChartBox>
  );
}

export function TaskChart({ task }) {
  const data = task.map((r) => ({
    name: r[0],
    remaining: Math.max(0, r[1] - r[2]),
    saving: r[2],
  }));

  return (
    <ChartBox h={265}>
      <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 4 }}>
        <CartesianGrid stroke="var(--bd)" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="name" tick={axisTick} tickLine={false} axisLine={false} interval={0} angle={-20} textAnchor="end" height={56} />
        <YAxis tick={axisTick} tickLine={false} axisLine={false} tickFormatter={(v) => "$" + Number(v).toFixed(2)} width={52} />
        <Tooltip content={<CustomTooltip mode="usd" />} cursor={{ fill: "var(--bg-soft)", opacity: 0.45 }} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12, paddingBottom: 8 }} />
        <Bar dataKey="remaining" name="Remaining spend" stackId="s" fill={PALETTE.indigo} radius={[0, 0, 4, 4]} />
        <Bar dataKey="saving" name="Potential saving" stackId="s" fill={PALETTE.emerald} radius={[5, 5, 0, 0]} />
      </BarChart>
    </ChartBox>
  );
}

export function FeatureChart({ feature }) {
  const data = feature.map((r) => ({ name: r[0], value: r[1], saving: r[2], calls: r[3] }));
  const total = data.reduce((acc, item) => acc + item.value, 0);

  return (
    <div className="feature-split">
      <div style={{ position: "relative", width: "100%", height: 245 }}>
        <ResponsiveContainer>
          <PieChart>
            <Pie
              data={data}
              dataKey="value"
              nameKey="name"
              innerRadius={58}
              outerRadius={92}
              paddingAngle={2.5}
              stroke="var(--bg-elev)"
              strokeWidth={2}
            >
              {data.map((_, i) => (
                <Cell key={i} fill={SERIES_COLORS[i % SERIES_COLORS.length]} />
              ))}
            </Pie>
            <Tooltip content={<CustomTooltip mode="usd" />} />
          </PieChart>
        </ResponsiveContainer>
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            flexDirection: "column",
            alignItems: "center",
            justifyContent: "center",
            pointerEvents: "none",
          }}
        >
          <span style={{ fontSize: 10.5, color: "var(--mut)", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.04em" }}>
            Total
          </span>
          <span className="mono" style={{ fontSize: 16, fontWeight: 800, color: "var(--tx)" }}>
            {fmtUsd(total)}
          </span>
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {data.map((item, i) => {
          const pct = total ? ((item.value / total) * 100).toFixed(1) : "0.0";
          return (
            <div
              key={item.name}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                padding: "6px 9px",
                borderRadius: 8,
                background: "var(--bg-input)",
                border: "1px solid var(--bd)",
                fontSize: 12,
              }}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 7, color: "var(--tx-sec)", fontWeight: 600, minWidth: 0 }}>
                <span style={{ width: 9, height: 9, borderRadius: 3, background: SERIES_COLORS[i % SERIES_COLORS.length], flexShrink: 0 }} />
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{item.name}</span>
              </span>
              <span className="mono" style={{ color: "var(--tx)", fontWeight: 700, fontSize: 11.5 }}>
                {fmtUsd(item.value)} <span style={{ color: "var(--mut)", fontWeight: 500 }}>({pct}%)</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function CallsChart({ daily }) {
  const data = daily.map((r) => ({
    d: r[0].slice(5),
    ok: Math.max(0, r[2] - r[3] - r[4]),
    cache: r[4],
    failed: r[3],
  }));

  return (
    <ChartBox h={265}>
      <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 0 }}>
        <CartesianGrid stroke="var(--bd)" strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="d" tick={axisTick} tickLine={false} axisLine={false} interval="preserveStartEnd" minTickGap={24} />
        <YAxis tick={axisTick} tickLine={false} axisLine={false} width={44} />
        <Tooltip content={<CustomTooltip mode="count" />} cursor={{ fill: "var(--bg-soft)", opacity: 0.45 }} />
        <Legend verticalAlign="top" wrapperStyle={{ fontSize: 12, paddingBottom: 8 }} />
        <Bar dataKey="ok" name="Successful" stackId="c" fill={PALETTE.indigo} />
        <Bar dataKey="cache" name="Cache hits" stackId="c" fill={PALETTE.sky} />
        <Bar dataKey="failed" name="Failed" stackId="c" fill={PALETTE.rose} radius={[4, 4, 0, 0]} />
      </BarChart>
    </ChartBox>
  );
}
