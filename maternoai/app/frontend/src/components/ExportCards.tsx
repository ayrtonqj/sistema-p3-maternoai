import { useRef, useState, type ReactNode } from "react";
import { exportSvgChartToPng600, exportTableToExcel, exportTableToPng600 } from "../utils/exportMedia";

export function ChartCard({
  title,
  filename,
  subtitle,
  children,
}: {
  title: string;
  filename: string;
  subtitle?: string;
  children: ReactNode;
}) {
  const containerRef = useRef<HTMLDivElement>(null);
  const [busy, setBusy] = useState(false);

  const handleExport = async () => {
    setBusy(true);
    try {
      await exportSvgChartToPng600(containerRef.current, title, filename);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="card">
      <div className="card-header-row">
        <div>
          <h3 style={{ margin: 0 }}>{title}</h3>
          {subtitle && <div className="stat-sub">{subtitle}</div>}
        </div>
        <button type="button" className="btn btn-outline btn-xs" onClick={handleExport} disabled={busy} title="Descargar gráfico en PNG a 600 DPI">
          {busy ? "Generando..." : "PNG 600 DPI"}
        </button>
      </div>
      <div ref={containerRef} style={{ marginTop: 10 }}>
        {children}
      </div>
    </div>
  );
}

export function DataTableCard({
  title,
  filename,
  columns,
  rows,
  maxHeight,
  renderCell,
}: {
  title: string;
  filename: string;
  columns: string[];
  rows: Array<Array<string | number>>;
  maxHeight?: number;
  renderCell?: (val: string | number, rowIdx: number, colIdx: number) => ReactNode;
}) {
  const [busyImg, setBusyImg] = useState(false);
  const [busyXls, setBusyXls] = useState(false);

  const handlePng = async () => {
    setBusyImg(true);
    try {
      await exportTableToPng600(title, columns, rows, filename);
    } finally {
      setBusyImg(false);
    }
  };

  const handleExcel = async () => {
    setBusyXls(true);
    try {
      await exportTableToExcel(title, columns, rows, filename);
    } finally {
      setBusyXls(false);
    }
  };

  return (
    <div className="card">
      <div className="card-header-row">
        <h3 style={{ margin: 0 }}>{title}</h3>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <button type="button" className="btn btn-outline btn-xs" onClick={handlePng} disabled={busyImg || !rows.length}>
            {busyImg ? "Generando..." : "PNG 600 DPI"}
          </button>
          <button type="button" className="btn btn-outline btn-xs" onClick={handleExcel} disabled={busyXls || !rows.length}>
            {busyXls ? "Exportando..." : "Excel (.xlsx)"}
          </button>
        </div>
      </div>

      <div className="table-wrap" style={{ marginTop: 10, maxHeight }}>
        <table>
          <thead>
            <tr>
              {columns.map((c, i) => (
                <th key={i}>{c}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r, ri) => (
              <tr key={ri}>
                {r.map((val, ci) => (
                  <td key={ci}>
                    {renderCell ? renderCell(val, ri, ci) : ci === 0 ? <strong>{String(val)}</strong> : String(val)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
