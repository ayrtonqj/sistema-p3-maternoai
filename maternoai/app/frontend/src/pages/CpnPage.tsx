import { useEffect, useState } from "react";
import { api } from "../api/client";
import { GroupedHistogramSvg } from "../components/Charts";
import { ChartCard, DataTableCard } from "../components/ExportCards";
import type { CpnData } from "../types";

export function CpnPage() {
  const [data, setData] = useState<CpnData | null>(null);

  useEffect(() => {
    api.getCpn().then(setData).catch(console.error);
  }, []);

  return (
    <div>
      <div className="page-header">
        <h2>Controles Prenatales y Barreras de Acceso</h2>
        <p>Oportunidad de captación (&le; 14 semanas), adecuación (&ge; 6 CPN) y distancia al establecimiento de salud.</p>
      </div>

      <div className="grid grid-4" style={{ marginBottom: 16 }}>
        <div className="card"><div className="stat-label">Promedio CPN</div><div className="stat-value">{data ? `${data.avg_checks} CPN` : "—"}</div></div>
        <div className="card"><div className="stat-label">% Control Inadecuado (&lt;6)</div><div className="stat-value">{data ? `${data.pct_inadequate}%` : "—"}</div></div>
        <div className="card"><div className="stat-label">% Inicio Tardío (&gt;14s)</div><div className="stat-value">{data ? `${data.pct_late_start}%` : "—"}</div></div>
        <div className="card"><div className="stat-label">Distancia Media</div><div className="stat-value">{data ? `${data.avg_distance_min} min` : "—"}</div></div>
      </div>

      {data && (
        <>
          <div className="grid grid-2" style={{ marginBottom: 16 }}>
            <ChartCard title="Distribución del Número de Controles Prenatales" filename="fig_distribucion_cpn">
              <GroupedHistogramSvg data={data.cpn_histogram} xLabel="Total de controles" />
            </ChartCard>
            <ChartCard title="Semana Gestacional del Primer Control" filename="fig_semana_primer_control">
              <GroupedHistogramSvg data={data.start_week_histogram} xLabel="Semana de gestación" />
            </ChartCard>
          </div>

          <DataTableCard
            title="Brechas Geográficas Departamentales en Atención Prenatal"
            filename="tabla_brechas_cpn_departamentales"
            columns={["Departamento", "Región", "N°", "Distancia Media (min)", "% CPN < 6", "% Rural"]}
            rows={data.departmental_barriers.map((d) => [
              d.departamento,
              d.region_natural,
              d.total,
              d.distancia_media,
              `${d.pct_inadecuado}%`,
              `${d.pct_rural}%`,
            ])}
          />
        </>
      )}
    </div>
  );
}
