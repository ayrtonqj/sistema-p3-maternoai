import { useEffect, useState } from "react";
import { api } from "../api/client";
import { DataTableCard } from "../components/ExportCards";
import type { TripodData } from "../types";

export function ReportsPage() {
  const [data, setData] = useState<TripodData | null>(null);

  useEffect(() => {
    api.getTripod().then(setData).catch(console.error);
  }, []);

  return (
    <div>
      <div className="page-header">
        <h2>Reportes Científicos (TRIPOD+AI) y Exportación</h2>
        <p>Lista de verificación de transparencia científica, referencias Vancouver y descargas oficiales.</p>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <h3>Descarga de Informes y Datos</h3>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 12 }}>
          <a className="btn btn-primary" href={api.exportUrls.excel} download>
            Descargar Excel (.xlsx)
          </a>
          <a className="btn btn-primary" href={api.exportUrls.pdf} download>
            Descargar Informe PDF (.pdf)
          </a>
          <a className="btn btn-outline" href={api.exportUrls.tripodMd} download>
            Descargar Síntesis TRIPOD+AI (.md)
          </a>
          <a className="btn btn-outline" href={api.exportUrls.csv} download>
            Descargar Muestra Cohorte (.csv)
          </a>
        </div>
      </div>

      {data && (
        <div className="grid grid-2">
          <DataTableCard
            title="Checklist TRIPOD+AI"
            filename="tabla_checklist_tripod_ai"
            columns={["Ítem", "Sección", "Criterio", "Estado"]}
            rows={data.checklist.map((c) => [c.item, c.section, c.criterion, c.status])}
            renderCell={(val, _ri, ci) =>
              ci === 3 ? <span className="badge badge-ok">{String(val)}</span> : ci === 0 ? <strong>{String(val)}</strong> : String(val)
            }
          />

          <div className="card">
            <h3>Síntesis Metodológica y Referencias Vancouver</h3>
            <pre style={{
              whiteSpace: "pre-wrap",
              fontFamily: "inherit",
              fontSize: "0.84rem",
              background: "var(--surface-alt)",
              padding: 12,
              borderRadius: 8,
              border: "1px solid var(--border)",
              maxHeight: 340,
              overflowY: "auto",
            }}>
              {data.markdown}
            </pre>
            <h3 style={{ marginTop: 14 }}>Referencias (Estilo Vancouver)</h3>
            <ul style={{ paddingLeft: 18, fontSize: "0.83rem", display: "flex", flexDirection: "column", gap: 6 }}>
              {data.references.map((r, i) => <li key={i}>{r}</li>)}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
