import { useEffect, useState } from "react";
import { api } from "../api/client";
import { BarChartSvg } from "../components/Charts";
import { ChartCard, DataTableCard } from "../components/ExportCards";
import type { TerritorialData } from "../types";

export function TerritorialPage() {
  const [modelCode, setModelCode] = useState("M4");
  const [data, setData] = useState<TerritorialData | null>(null);

  useEffect(() => {
    api.getTerritorial(modelCode).then(setData).catch(console.error);
  }, [modelCode]);

  const ru = data?.fairness_rural_urban;

  return (
    <div>
      <div className="page-header">
        <h2>Análisis Territorial y Equidad Algorítmica (Fairness)</h2>
        <p>Estratificación departamental, macro-regiones (Costa, Sierra, Selva, Lima) y auditoría rural/urbana.</p>
      </div>

      <div className="card" style={{ marginBottom: 16, display: "flex", alignItems: "center", gap: 12 }}>
        <strong style={{ fontSize: "0.86rem" }}>Modelo auditado en Fairness:</strong>
        {["M1", "M2", "M3", "M4", "M5"].map((c) => (
          <button key={c} className={`tab-btn ${modelCode === c ? "active" : ""}`} onClick={() => setModelCode(c)}>
            {c}
          </button>
        ))}
      </div>

      {ru && (
        <div className="grid grid-4" style={{ marginBottom: 16 }}>
          <div className="card">
            <div className="stat-label">TPR Rural / Urbana</div>
            <div className="stat-value" style={{ fontSize: "1.25rem" }}>{(ru.tpr_rural * 100).toFixed(1)}% / {(ru.tpr_urban * 100).toFixed(1)}%</div>
          </div>
          <div className="card">
            <div className="stat-label">Disparity Ratio (TPR)</div>
            <div className="stat-value">{ru.disparity_ratio_tpr.toFixed(4)}</div>
            <span className={`badge ${ru.fairness_compliant ? "badge-ok" : "badge-danger"}`}>
              {ru.fairness_compliant ? "Cumple regla 80% [0.80–1.25]" : "Fuera de banda [0.80–1.25]"}
            </span>
          </div>
          <div className="card">
            <div className="stat-label">AUC Rural / Urbana</div>
            <div className="stat-value" style={{ fontSize: "1.25rem" }}>{ru.auc_rural.toFixed(4)} / {ru.auc_urban.toFixed(4)}</div>
          </div>
          <div className="card">
            <div className="stat-label">Diferencia Paridad Estadística</div>
            <div className="stat-value">{ru.statistical_parity_diff.toFixed(4)}</div>
          </div>
        </div>
      )}

      {data && (
        <div className="grid grid-2">
          <ChartCard title="Top Departamentos por % de Riesgo Compuesto" filename="fig_departamentos_riesgo">
            <BarChartSvg
              data={data.departmental_summary.slice(0, 14)}
              labelKey="departamento"
              valueKey="pct_riesgo"
              color="#dc2626"
              unit="%"
              horizontal
            />
          </ChartCard>

          <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
            <DataTableCard
              title={`Desempeño por Macro-Región (${data.fairness_model_code})`}
              filename={`tabla_fairness_regional_${data.fairness_model_code}`}
              columns={["Región", "N", "Prevalencia", "ROC-AUC", "Brier", "Sensib."]}
              rows={data.fairness_regional.map((r) => [
                r.region,
                r.n_muestras,
                `${r.prevalencia}%`,
                r.roc_auc.toFixed(4),
                r.brier_score.toFixed(4),
                r.sensibilidad.toFixed(4),
              ])}
            />

            <DataTableCard
              title="Ranking Departamental Completo"
              filename="tabla_ranking_departamental"
              maxHeight={300}
              columns={["Departamento", "Región", "N", "% Riesgo", "% Bajo Peso", "% CPN<6", "% Rural"]}
              rows={data.departmental_summary.map((d) => [
                d.departamento,
                d.region_natural,
                d.n_mujeres,
                `${d.pct_riesgo}%`,
                `${d.pct_bajo_peso}%`,
                `${d.pct_cpn_inadecuado}%`,
                `${d.pct_rural}%`,
              ])}
            />
          </div>
        </div>
      )}
    </div>
  );
}
