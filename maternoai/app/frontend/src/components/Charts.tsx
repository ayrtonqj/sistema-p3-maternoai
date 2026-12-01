export function BarChartSvg({
  data,
  labelKey,
  valueKey,
  color = "#2563eb",
  unit = "",
  horizontal = false,
}: {
  data: Array<Record<string, string | number>>;
  labelKey: string;
  valueKey: string;
  color?: string;
  unit?: string;
  horizontal?: boolean;
}) {
  if (!data.length) return <p style={{ color: "var(--muted)" }}>Sin datos disponibles.</p>;
  const maxVal = Math.max(...data.map((d) => Number(d[valueKey]) || 0), 1e-6);

  if (horizontal) {
    const W = 620;
    const rowH = 26;
    const pad = { t: 12, r: 66, b: 14, l: 195 };
    const H = pad.t + pad.b + data.length * rowH;
    const barMaxW = W - pad.l - pad.r;

    return (
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
        {data.map((d, idx) => {
          const val = Number(d[valueKey]) || 0;
          const bw = Math.max(2, (val / maxVal) * barMaxW);
          const y = pad.t + idx * rowH;
          const label = String(d[labelKey]);
          const shortLabel = label.length > 26 ? `${label.slice(0, 24)}…` : label;
          return (
            <g key={idx}>
              <text x={pad.l - 10} y={y + 15} textAnchor="end" fontSize="11" fill="var(--text)">
                {shortLabel}
              </text>
              <rect x={pad.l} y={y + 3} width={barMaxW} height={16} rx={4} fill="var(--surface-alt)" stroke="var(--border)" strokeWidth={0.8} />
              <rect x={pad.l} y={y + 3} width={bw} height={16} rx={4} fill={color} />
              <text x={pad.l + barMaxW + 8} y={y + 15} textAnchor="start" fontSize="10.5" fill="var(--text)">
                {val.toFixed(val < 1 ? 4 : 1)}{unit}
              </text>
            </g>
          );
        })}
      </svg>
    );
  }

  const W = 520;
  const H = 225;
  const pad = { t: 20, r: 16, b: 38, l: 42 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const barW = Math.max(10, plotW / data.length - 8);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke="var(--border)" />
      <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke="var(--border)" />
      {data.map((d, idx) => {
        const val = Number(d[valueKey]) || 0;
        const h = (val / maxVal) * plotH;
        const x = pad.l + idx * (plotW / data.length) + 4;
        const y = H - pad.b - h;
        return (
          <g key={idx}>
            <rect x={x} y={y} width={barW} height={h} rx={4} fill={color} />
            <text x={x + barW / 2} y={y - 4} textAnchor="middle" fontSize="10" fill="var(--text)">
              {val.toFixed(1)}{unit}
            </text>
            <text x={x + barW / 2} y={H - pad.b + 16} textAnchor="middle" fontSize="10" fill="var(--muted)">
              {String(d[labelKey]).slice(0, 12)}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

export function GroupedHistogramSvg({
  data,
  xLabel,
}: {
  data: Array<{ bin: string; Urbana: number; Rural: number }>;
  xLabel: string;
}) {
  if (!data.length) return <p style={{ color: "var(--muted)" }}>Sin datos disponibles.</p>;
  const maxVal = Math.max(...data.map((d) => Math.max(d.Urbana, d.Rural)), 1);
  const W = 560;
  const H = 252;
  const pad = { t: 16, r: 16, b: 64, l: 44 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;
  const groupW = plotW / data.length;
  const bw = Math.max(4, groupW / 2 - 3);

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke="var(--border)" />
      <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke="var(--border)" />
      {data.map((d, i) => {
        const x0 = pad.l + i * groupW + 2;
        const hU = (d.Urbana / maxVal) * plotH;
        const hR = (d.Rural / maxVal) * plotH;
        return (
          <g key={i}>
            <rect x={x0} y={H - pad.b - hU} width={bw} height={hU} fill="#2563eb" opacity={0.85} />
            <rect x={x0 + bw + 1} y={H - pad.b - hR} width={bw} height={hR} fill="#d97706" opacity={0.85} />
            {i % Math.max(1, Math.floor(data.length / 6)) === 0 && (
              <text x={x0 + bw} y={H - pad.b + 15} textAnchor="middle" fontSize="9.5" fill="var(--muted)">
                {d.bin}
              </text>
            )}
          </g>
        );
      })}
      <text x={W / 2} y={H - 28} textAnchor="middle" fontSize="10" fill="var(--muted)">
        {xLabel}
      </text>
      <g transform={`translate(${pad.l}, ${H - 12})`}>
        <rect x={0} y={-8} width={10} height={10} fill="#2563eb" />
        <text x={14} y={0} fontSize="10" fill="var(--text)">Urbana</text>
        <rect x={76} y={-8} width={10} height={10} fill="#d97706" />
        <text x={90} y={0} fontSize="10" fill="var(--text)">Rural</text>
      </g>
    </svg>
  );
}

const MODEL_COLORS: Record<string, string> = {
  M1: "#64748b",
  M2: "#10b981",
  M3: "#f59e0b",
  M4: "#6366f1",
  M5: "#ec4899",
};

export function MultiCurveSvg({
  series,
  xLabel,
  yLabel,
  diagonal = false,
  xMin = 0,
  xMax = 1,
  yMin,
  yMax,
}: {
  series: Record<string, Array<{ x: number; y: number }>>;
  xLabel: string;
  yLabel: string;
  diagonal?: boolean;
  xMin?: number;
  xMax?: number;
  yMin?: number;
  yMax?: number;
}) {
  const keys = Object.keys(series);
  if (!keys.length) return <p style={{ color: "var(--muted)" }}>No hay curvas disponibles.</p>;

  const allY = keys.flatMap((k) => series[k].map((pt) => pt.y));
  const minY = yMin ?? Math.min(0, ...allY);
  const maxY = yMax ?? Math.max(1, ...allY);

  const W = 580;
  const H = 326;
  const pad = { t: 18, r: 22, b: 68, l: 50 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const mapX = (x: number) => pad.l + ((x - xMin) / Math.max(1e-9, xMax - xMin)) * plotW;
  const mapY = (y: number) => H - pad.b - ((y - minY) / Math.max(1e-9, maxY - minY)) * plotH;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto" }}>
      {[0, 0.25, 0.5, 0.75, 1].map((f) => {
        const yv = minY + f * (maxY - minY);
        const py = mapY(yv);
        return (
          <g key={f}>
            <line x1={pad.l} y1={py} x2={W - pad.r} y2={py} stroke="var(--border)" strokeDasharray="3 3" />
            <text x={pad.l - 6} y={py + 3} textAnchor="end" fontSize="9.5" fill="var(--muted)">
              {yv.toFixed(2)}
            </text>
          </g>
        );
      })}
      <line x1={pad.l} y1={pad.t} x2={pad.l} y2={H - pad.b} stroke="var(--border)" />
      <line x1={pad.l} y1={H - pad.b} x2={W - pad.r} y2={H - pad.b} stroke="var(--border)" />

      {diagonal && (
        <line
          x1={mapX(xMin)}
          y1={mapY(xMin)}
          x2={mapX(xMax)}
          y2={mapY(xMax)}
          stroke="#94a3b8"
          strokeDasharray="5 5"
        />
      )}

      {keys.map((k, idx) => {
        const pts = series[k];
        if (!pts.length) return null;
        const d = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${mapX(p.x).toFixed(1)} ${mapY(p.y).toFixed(1)}`).join(" ");
        const col = MODEL_COLORS[k] ?? ["#2563eb", "#0d9488", "#94a3b8"][idx % 3];
        return <path key={k} d={d} fill="none" stroke={col} strokeWidth={2.2} />;
      })}

      <text x={W / 2} y={H - 34} textAnchor="middle" fontSize="10.5" fill="var(--muted)">
        {xLabel}
      </text>
      <text
        x={14}
        y={(H - pad.b + pad.t) / 2}
        textAnchor="middle"
        fontSize="10.5"
        fill="var(--muted)"
        transform={`rotate(-90 14 ${(H - pad.b + pad.t) / 2})`}
      >
        {yLabel}
      </text>

      {keys.map((k, idx) => {
        const col = MODEL_COLORS[k] ?? ["#2563eb", "#0d9488", "#94a3b8"][idx % 3];
        const lx = pad.l + idx * 92;
        const ly = H - 12;
        return (
          <g key={k} transform={`translate(${lx}, ${ly})`}>
            <line x1={0} y1={-4} x2={14} y2={-4} stroke={col} strokeWidth={2.6} />
            <text x={18} y={0} fontSize="10" fill="var(--text)">{k}</text>
          </g>
        );
      })}
    </svg>
  );
}
