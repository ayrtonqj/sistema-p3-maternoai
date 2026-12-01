import { useEffect, useState } from "react";
import { api } from "../api/client";
import type { OverviewData } from "../types";

export function HomePage({ lang, onNavigate }: { lang: "es" | "en"; onNavigate: (tab: string) => void }) {
  const [data, setData] = useState<OverviewData | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    api.getOverview().then(setData).catch((e) => setErr(String(e)));
  }, []);

  return (
    <div>
      <div className="page-header">
        <h2>{lang === "es" ? "MaternoAI (INV-03) — Vigilancia Materno-Neonatal" : "MaternoAI (INV-03) — Maternal-Neonatal Surveillance"}</h2>
        <p>
          {lang === "es"
            ? "Plataforma híbrida explicable basada en ENDES/DHS y determinantes sociales bajo directrices TRIPOD+AI."
            : "Explainable hybrid AI platform based on ENDES/DHS data and social determinants following TRIPOD+AI."}
        </p>
      </div>

      {err && <div className="alert alert-warn">{err}</div>}

      <div className="grid grid-4" style={{ marginBottom: 18 }}>
        <div className="card">
          <div className="stat-label">{lang === "es" ? "Registros en Cohorte" : "Cohort Records"}</div>
          <div className="stat-value">{data ? data.dataset_rows.toLocaleString() : "—"}</div>
          <div className="stat-sub">{data?.is_synthetic ? "Cohorte sintética" : "ENDES Oficial"}</div>
        </div>
        <div className="card">
          <div className="stat-label">{lang === "es" ? "Modelos en BD" : "Models in DB"}</div>
          <div className="stat-value">{data ? data.total_models : "—"}</div>
          <div className="stat-sub">Artefactos: {data?.available_models.join(", ") || "—"}</div>
        </div>
        <div className="card">
          <div className="stat-label">{lang === "es" ? "Experimentos" : "Experiments"}</div>
          <div className="stat-value">{data ? data.total_experiments : "—"}</div>
          <div className="stat-sub">M1–M5 Benchmarking</div>
        </div>
        <div className="card">
          <div className="stat-label">{lang === "es" ? "Base de Datos" : "Database"}</div>
          <div className="stat-value" style={{ fontSize: "1.2rem", marginTop: 10 }}>
            <span className={`badge ${data?.db_connected ? "badge-ok" : "badge-warn"}`}>
              {data?.db_connected ? (lang === "es" ? "Conectada" : "Connected") : "Offline / Parquet"}
            </span>
          </div>
          <div className="stat-sub">PostgreSQL / SQLite fallback</div>
        </div>
      </div>

      <div className="grid grid-2">
        <div className="card">
          <h3>{lang === "es" ? "Arquitecturas Predictivas (M1–M5)" : "Predictive Architectures (M1–M5)"}</h3>
          <ul style={{ paddingLeft: 18, margin: 0, display: "flex", flexDirection: "column", gap: 8, fontSize: "0.9rem" }}>
            <li><strong>M1 — Regresión Logística:</strong> Referencia interpretable con regularización L1/L2/ElasticNet.</li>
            <li><strong>M2 — Random Forest:</strong> Ensamble bagging para capturar interacciones no lineales.</li>
            <li><strong>M3 — XGBoost:</strong> Potenciación de gradiente con ponderación para desbalance clínico.</li>
            <li><strong>M4 — Stacking Ensemble Híbrido:</strong> Meta-aprendiz logístico sobre predicciones OOF de M1–M3.</li>
            <li><strong>M5 — Red Bayesiana OOF + HistGradientBoosting:</strong> DAG causal sobre determinantes sociales + boosting residual.</li>
          </ul>
        </div>

        <div className="card">
          <h3>{lang === "es" ? "Acceso Rápido a Módulos" : "Quick Module Access"}</h3>
          <div className="grid grid-2" style={{ gap: 10 }}>
            <button className="btn btn-primary" onClick={() => onNavigate("vulnerabilidad")}>
              {lang === "es" ? "Evaluar Gestante (M1–M5)" : "Assess Patient Risk"}
            </button>
            <button className="btn btn-outline" onClick={() => onNavigate("dashboard")}>
              {lang === "es" ? "Ver Dashboard Epidemiológico" : "Epidemiological Dashboard"}
            </button>
            <button className="btn btn-outline" onClick={() => onNavigate("comparacion")}>
              {lang === "es" ? "Comparar Modelos & DCA" : "Model Comparison & DCA"}
            </button>
            <button className="btn btn-outline" onClick={() => onNavigate("entrenamiento")}>
              {lang === "es" ? "Entrenamiento Optuna" : "Optuna Training"}
            </button>
          </div>
          <div className="alert alert-warn" style={{ marginTop: 14, marginBottom: 0 }}>
            {lang === "es"
              ? "Nota ética TRIPOD+AI: Los indicadores OMS son contexto macroestructural; el sistema apoya la priorización de recursos y no sustituye el criterio médico."
              : "TRIPOD+AI Note: WHO indicators serve as macro context only; predictions support clinical prioritization and do not replace medical judgment."}
          </div>
        </div>
      </div>
    </div>
  );
}
