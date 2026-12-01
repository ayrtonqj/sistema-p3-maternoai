import React, { useEffect, useState } from "react";
import { api } from "../api/client";
import { BarChartSvg } from "../components/Charts";
import { ChartCard, DataTableCard } from "../components/ExportCards";
import type { XaiGlobalData, XaiLocalResult } from "../types";

export function XaiPage() {
  const [modelCode, setModelCode] = useState<"M3" | "M2" | "M1">("M3");
  const [globalData, setGlobalData] = useState<XaiGlobalData | null>(null);
  const [localInput, setLocalInput] = useState({
    numero_controles_total: 3,
    area_residencia: "Rural",
    anemia_gestacional: 1,
    semana_primer_control: 18,
    distancia_minutos: 75,
    quintil_riqueza: 1,
    edad_materna: 24,
  });
  const [localRes, setLocalRes] = useState<XaiLocalResult | null>(null);
  const [loadingGlobal, setLoadingGlobal] = useState(false);
  const [loadingLocal, setLoadingLocal] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    setLoadingGlobal(true);
    setErrorMsg(null);
    api.getXaiGlobal(modelCode)
      .then(setGlobalData)
      .catch((e) => setErrorMsg(String(e)))
      .finally(() => setLoadingGlobal(false));

    api.postXaiLocal({ model_code: modelCode, ...localInput })
      .then(setLocalRes)
      .catch(() => {});
  }, [modelCode]);

  const explainCase = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoadingLocal(true);
    setErrorMsg(null);
    try {
      const res = await api.postXaiLocal({ model_code: modelCode, ...localInput });
      setLocalRes(res);
    } catch (err) {
      setErrorMsg(String(err));
    } finally {
      setLoadingLocal(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <h2>Explicabilidad Algorítmica SHAP (XAI)</h2>
        <p>Importancia global (|SHAP|) y explicación local individualizada por determinante social y clínico.</p>
      </div>

      <div className="card" style={{ marginBottom: 16, display: "flex", alignItems: "center", gap: 14 }}>
        <strong style={{ fontSize: "0.86rem" }}>Arquitectura a explicar:</strong>
        {(["M3", "M2", "M1"] as const).map((c) => (
          <button key={c} className={`tab-btn ${modelCode === c ? "active" : ""}`} onClick={() => setModelCode(c)}>
            {c === "M3" ? "M3 (XGBoost)" : c === "M2" ? "M2 (Random Forest)" : "M1 (LogReg)"}
          </button>
        ))}
      </div>

      {errorMsg && <div className="alert alert-warn">{errorMsg}</div>}

      <div className="grid grid-2">
        <ChartCard title={`Importancia Global Top 12 (|SHAP| medio) — ${modelCode}`} filename={`fig_shap_global_${modelCode}`}>
          {loadingGlobal ? (
            <p style={{ color: "var(--muted)" }}>Calculando valores Shapley globales...</p>
          ) : (
            <BarChartSvg
              data={globalData?.features ?? []}
              labelKey="feature"
              valueKey="mean_abs_shap"
              color="#0d9488"
              horizontal
            />
          )}
        </ChartCard>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="card">
            <h3>Explicación Local para Gestante Individual</h3>
            <form onSubmit={explainCase}>
              <div className="form-grid" style={{ marginBottom: 12 }}>
                <div className="field">
                  <label>Controles Prenatales</label>
                  <input type="number" min={0} max={20} value={localInput.numero_controles_total} onChange={(e) => setLocalInput({ ...localInput, numero_controles_total: Number(e.target.value) })} />
                </div>
                <div className="field">
                  <label>Área</label>
                  <select value={localInput.area_residencia} onChange={(e) => setLocalInput({ ...localInput, area_residencia: e.target.value })}>
                    <option value="Rural">Rural</option>
                    <option value="Urbana">Urbana</option>
                  </select>
                </div>
                <div className="field">
                  <label>Anemia Gestacional</label>
                  <select value={localInput.anemia_gestacional} onChange={(e) => setLocalInput({ ...localInput, anemia_gestacional: Number(e.target.value) })}>
                    <option value={0}>0: Normal</option>
                    <option value={1}>1: Leve</option>
                    <option value={2}>2: Moderada-Severa</option>
                  </select>
                </div>
                <div className="field">
                  <label>Semana Primer Control</label>
                  <input type="number" min={1} max={36} value={localInput.semana_primer_control} onChange={(e) => setLocalInput({ ...localInput, semana_primer_control: Number(e.target.value) })} />
                </div>
                <div className="field">
                  <label>Distancia (min)</label>
                  <input type="number" min={5} max={300} value={localInput.distancia_minutos} onChange={(e) => setLocalInput({ ...localInput, distancia_minutos: Number(e.target.value) })} />
                </div>
                <div className="field">
                  <label>Quintil (1–5)</label>
                  <select value={localInput.quintil_riqueza} onChange={(e) => setLocalInput({ ...localInput, quintil_riqueza: Number(e.target.value) })}>
                    {[1, 2, 3, 4, 5].map((q) => <option key={q} value={q}>Q{q}</option>)}
                  </select>
                </div>
              </div>
              <button className="btn btn-primary" type="submit" disabled={loadingLocal}>
                {loadingLocal ? "Explicando caso..." : "Explicar Caso Individual (SHAP Local)"}
              </button>
            </form>

            {localRes && (
              <div className="alert" style={{ marginTop: 14, marginBottom: 0 }}>
                Riesgo predicho: <strong>{(localRes.predicted_risk * 100).toFixed(2)}%</strong> | Valor base: <strong>{localRes.base_value.toFixed(4)}</strong>
              </div>
            )}
          </div>

          {localRes && (
            <DataTableCard
              title={`Contribuciones SHAP Locales (${modelCode})`}
              filename={`tabla_shap_local_${modelCode}`}
              columns={["Variable", "Valor", "SHAP", "Efecto"]}
              rows={localRes.contributions.map((c) => [c.feature, c.value, c.shap_value.toFixed(4), c.direction])}
              renderCell={(val, ri, ci) => {
                if (ci === 3) {
                  const sv = localRes.contributions[ri]?.shap_value ?? 0;
                  return <span className={`badge ${sv > 0 ? "badge-danger" : "badge-ok"}`}>{String(val)}</span>;
                }
                return ci === 0 ? <strong>{String(val)}</strong> : String(val);
              }}
            />
          )}
        </div>
      </div>
    </div>
  );
}
