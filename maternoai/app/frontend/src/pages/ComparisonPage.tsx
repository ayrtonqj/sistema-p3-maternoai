import { useEffect, useState } from "react";
import { api } from "../api/client";
import { MultiCurveSvg } from "../components/Charts";
import { ChartCard, DataTableCard } from "../components/ExportCards";
import type { ModelsComparisonData } from "../types";

export function ComparisonPage() {
  const [data, setData] = useState<ModelsComparisonData | null>(null);
  const [tab, setTab] = useState<"roc" | "pr" | "dca" | "cal">("roc");

  useEffect(() => {
    api.getModelsComparison().then(setData).catch(console.error);
  }, []);

  const dcaSeries: Record<string, Array<{ x: number; y: number }>> = {};
  if (data?.dca_curves.thresholds.length) {
    const th = data.dca_curves.thresholds;
    if (data.dca_curves.treat_all.length) {
      dcaSeries["Tratar a Todas"] = th.map((t, i) => ({ x: t, y: data.dca_curves.treat_all[i] ?? 0 }));
    }
    Object.entries(data.dca_curves.models).forEach(([code, vals]) => {
      dcaSeries[code] = th.map((t, i) => ({ x: t, y: vals[i] ?? 0 }));
    });
  }

  const calSeries: Record<string, Array<{ x: number; y: number }>> = {};
  if (data?.calibration_curves) {
    Object.entries(data.calibration_curves).forEach(([code, pts]) => {
      calSeries[code] = pts.map((p) => ({ x: p.pred, y: p.obs }));
    });
  }

  const metricRows = (data?.metrics ?? []).map((r) => [
    String(r.codigo),
    String(r.nombre),
    String(r.tipo),
    Number(r.roc_auc).toFixed(4),
    Number(r.pr_auc).toFixed(4),
    Number(r.sensibilidad).toFixed(4),
    Number(r.especificidad).toFixed(4),
    Number(r.f1_score).toFixed(4),
    Number(r.brier_score).toFixed(4),
    Number(r.disparity_ratio_rural_urbano).toFixed(4),
    r.delong_p_value !== null && r.delong_p_value !== undefined ? Number(r.delong_p_value).toFixed(6) : "—",
    r.mcnemar_p_value !== null && r.mcnemar_p_value !== undefined ? Number(r.mcnemar_p_value).toFixed(6) : "—",
  ]);

  return (
    <div>
      <div className="page-header">
        <h2>Comparación de Modelos (M1–M5)</h2>
        <p>Desempeño en discriminación, calibración probabilística, curvas DCA y pruebas pareadas DeLong / McNemar.</p>
      </div>

      <div style={{ marginBottom: 18 }}>
        <DataTableCard
          title="Tabla Comparativa de Rendimiento Clínico (M1–M5)"
          filename="tabla_comparacion_modelos_m1_m5"
          columns={[
            "Código", "Nombre", "Tipo", "ROC-AUC", "PR-AUC",
            "Sensib.", "Especif.", "F1", "Brier", "Disp. Ratio", "DeLong p", "McNemar p",
          ]}
          rows={metricRows}
        />
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === "roc" ? "active" : ""}`} onClick={() => setTab("roc")}>Curvas ROC</button>
        <button className={`tab-btn ${tab === "pr" ? "active" : ""}`} onClick={() => setTab("pr")}>Curvas Precision-Recall</button>
        <button className={`tab-btn ${tab === "dca" ? "active" : ""}`} onClick={() => setTab("dca")}>Decision Curve Analysis (DCA)</button>
        <button className={`tab-btn ${tab === "cal" ? "active" : ""}`} onClick={() => setTab("cal")}>Calibración Probabilística</button>
      </div>

      {data && (
        <>
          {tab === "roc" && (
            <ChartCard title="Curvas ROC Comparativas (M1–M5)" filename="fig_curvas_roc_m1_m5">
              <MultiCurveSvg series={data.roc_curves} xLabel="1 - Especificidad (FPR)" yLabel="Sensibilidad (TPR)" diagonal />
            </ChartCard>
          )}
          {tab === "pr" && (
            <ChartCard title="Curvas Precision-Recall (M1–M5)" filename="fig_curvas_pr_m1_m5">
              <MultiCurveSvg series={data.pr_curves} xLabel="Recall / Sensibilidad" yLabel="Precisión" />
            </ChartCard>
          )}
          {tab === "dca" && (
            <ChartCard title="Curvas de Decisión Clínica (DCA)" filename="fig_curvas_dca_m1_m5">
              <MultiCurveSvg series={dcaSeries} xLabel="Umbral de Decisión (pt)" yLabel="Beneficio Neto" xMin={0.05} xMax={0.5} />
            </ChartCard>
          )}
          {tab === "cal" && (
            <ChartCard title="Calibración Probabilística (M1–M5)" filename="fig_calibracion_m1_m5">
              <MultiCurveSvg series={calSeries} xLabel="Probabilidad Predicha Media" yLabel="Fracción Observada" diagonal />
            </ChartCard>
          )}
        </>
      )}
    </div>
  );
}
