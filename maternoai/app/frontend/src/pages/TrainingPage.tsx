import { useEffect, useState } from "react";
import { api } from "../api/client";
import { DataTableCard } from "../components/ExportCards";
import type { TrainingJobStatus, TrainingStartPayload } from "../types";

const ALL_MODELS = ["M1", "M2", "M3", "M4", "M5"];

export function TrainingPage() {
  const [cfg, setCfg] = useState<TrainingStartPayload>({
    selected_models: ["M1", "M2", "M3", "M4", "M5"],
    target_col: "riesgo_compuesto",
    group_col: "departamento",
    cv_folds: 5,
    use_optuna: true,
    n_trials: 15,
    timeout_seconds: 300,
    use_nested_cv: false,
    imbalance_strategy: "class_weight",
    calibration_method: "isotonic",
    threshold_criterion: "f2",
    seed: 42,
  });

  const [dsInfo, setDsInfo] = useState<{
    n_rows: number;
    is_synthetic: boolean;
    primary_prevalence_pct: number | null;
    dataset_sha256_short: string;
    valid_features: string[];
    excluded_leakage_features: string[];
  } | null>(null);

  const [job, setJob] = useState<TrainingJobStatus | null>(null);
  const [experiments, setExperiments] = useState<Array<Record<string, unknown>>>([]);
  const [promoteMsg, setPromoteMsg] = useState<string | null>(null);

  const loadExperiments = () => {
    api.getExperiments().then((r) => setExperiments(r.experiments)).catch(console.error);
  };

  useEffect(() => {
    api.getTrainingDatasetInfo(cfg.target_col).then(setDsInfo).catch(console.error);
  }, [cfg.target_col]);

  useEffect(() => {
    loadExperiments();
  }, []);

  useEffect(() => {
    if (!job || (job.status !== "queued" && job.status !== "running")) return;
    const id = window.setInterval(() => {
      api.getTrainingJob(job.job_id).then((updated) => {
        setJob(updated);
        if (updated.status === "completed" || updated.status === "cancelled" || updated.status === "failed") {
          loadExperiments();
        }
      }).catch(console.error);
    }, 1200);
    return () => window.clearInterval(id);
  }, [job]);

  const toggleModel = (m: string) => {
    setCfg((prev) => ({
      ...prev,
      selected_models: prev.selected_models.includes(m)
        ? prev.selected_models.filter((x) => x !== m)
        : [...prev.selected_models, m],
    }));
  };

  const handleStart = async () => {
    setPromoteMsg(null);
    const created = await api.startTraining(cfg);
    setJob(created);
  };

  const handleCancel = async () => {
    if (job) await api.cancelTrainingJob(job.job_id);
  };

  const handlePromote = async (expId: string) => {
    const res = await api.promoteExperiment(expId);
    setPromoteMsg(`Experimento ${res.experiment_id} promovido: ${res.promoted_artifacts.join(", ")}`);
  };

  const isRunning = job?.status === "queued" || job?.status === "running";

  const expRows = experiments.map((exp) => {
    const expId = String(exp.experiment_id ?? "");
    const results = (exp.results as Array<{ codigo: string }>) ?? [];
    return [
      expId,
      String(exp.status ?? ""),
      String(exp.target_col ?? ""),
      String(exp.champion_code ?? "—"),
      String(exp.seed ?? ""),
      results.map((r) => r.codigo).join(", "),
      expId,
    ];
  });

  return (
    <div>
      <div className="page-header">
        <h2>Entrenamiento Modular, Optuna TPE y Nested CV</h2>
        <p>Orquestación asíncrona libre de fuga de información con trazabilidad TRIPOD+AI.</p>
      </div>

      {dsInfo && (
        <div className="grid grid-4" style={{ marginBottom: 16 }}>
          <div className="card"><div className="stat-label">Registros</div><div className="stat-value">{dsInfo.n_rows.toLocaleString()}</div></div>
          <div className="card"><div className="stat-label">Cohorte</div><div className="stat-value" style={{ fontSize: "1.15rem" }}>{dsInfo.is_synthetic ? "SINTÉTICO" : "ENDES OFICIAL"}</div></div>
          <div className="card"><div className="stat-label">Prevalencia ({cfg.target_col})</div><div className="stat-value">{dsInfo.primary_prevalence_pct ?? "—"}%</div></div>
          <div className="card"><div className="stat-label">SHA-256</div><div className="stat-value" style={{ fontSize: "1.1rem" }}>{dsInfo.dataset_sha256_short}</div></div>
        </div>
      )}

      <div className="card" style={{ marginBottom: 18 }}>
        <h3>Configuración del Experimento</h3>
        <div style={{ marginBottom: 12 }}>
          <strong style={{ fontSize: "0.82rem", marginRight: 10 }}>Modelos:</strong>
          {ALL_MODELS.map((m) => (
            <button
              key={m}
              type="button"
              className={`tab-btn ${cfg.selected_models.includes(m) ? "active" : ""}`}
              style={{ marginRight: 6, padding: "5px 11px" }}
              onClick={() => toggleModel(m)}
            >
              {m}
            </button>
          ))}
        </div>

        <div className="form-grid" style={{ marginBottom: 14 }}>
          <div className="field">
            <label>Variable Objetivo</label>
            <select value={cfg.target_col} onChange={(e) => setCfg({ ...cfg, target_col: e.target.value })}>
              <option value="riesgo_compuesto">riesgo_compuesto</option>
              <option value="bajo_peso_nacer">bajo_peso_nacer</option>
              <option value="parto_pretermino">parto_pretermino</option>
              <option value="control_inadecuado">control_inadecuado</option>
            </select>
          </div>
          <div className="field">
            <label>Agrupación CV</label>
            <select value={cfg.group_col ?? "Ninguna"} onChange={(e) => setCfg({ ...cfg, group_col: e.target.value === "Ninguna" ? null : e.target.value })}>
              <option value="departamento">departamento</option>
              <option value="region_natural">region_natural</option>
              <option value="Ninguna">Ninguna</option>
            </select>
          </div>
          <div className="field">
            <label>Pliegues CV (K)</label>
            <input type="number" min={3} max={10} value={cfg.cv_folds} onChange={(e) => setCfg({ ...cfg, cv_folds: Number(e.target.value) })} />
          </div>
          <div className="field">
            <label>Trials Optuna</label>
            <input type="number" min={3} max={80} value={cfg.n_trials} disabled={!cfg.use_optuna} onChange={(e) => setCfg({ ...cfg, n_trials: Number(e.target.value) })} />
          </div>
          <div className="field">
            <label>Desbalance</label>
            <select value={cfg.imbalance_strategy} onChange={(e) => setCfg({ ...cfg, imbalance_strategy: e.target.value })}>
              <option value="class_weight">class_weight</option>
              <option value="none">none</option>
              <option value="smotenc">smotenc</option>
            </select>
          </div>
          <div className="field">
            <label>Calibración</label>
            <select value={cfg.calibration_method} onChange={(e) => setCfg({ ...cfg, calibration_method: e.target.value })}>
              <option value="isotonic">isotonic</option>
              <option value="sigmoid">sigmoid</option>
              <option value="none">none</option>
            </select>
          </div>
          <div className="field">
            <label>Criterio Umbral</label>
            <select value={cfg.threshold_criterion} onChange={(e) => setCfg({ ...cfg, threshold_criterion: e.target.value })}>
              <option value="f2">f2</option>
              <option value="youden">youden</option>
              <option value="min_recall">min_recall</option>
            </select>
          </div>
          <div className="field">
            <label>Semilla</label>
            <input type="number" min={1} max={99999} value={cfg.seed} onChange={(e) => setCfg({ ...cfg, seed: Number(e.target.value) })} />
          </div>
        </div>

        <div style={{ display: "flex", gap: 18, marginBottom: 14, fontSize: "0.86rem" }}>
          <label><input type="checkbox" checked={cfg.use_optuna} onChange={(e) => setCfg({ ...cfg, use_optuna: e.target.checked })} /> Optimización Optuna TPE</label>
          <label><input type="checkbox" checked={cfg.use_nested_cv} onChange={(e) => setCfg({ ...cfg, use_nested_cv: e.target.checked })} /> Validación Cruzada Anidada (Nested CV)</label>
        </div>

        <div style={{ display: "flex", gap: 10 }}>
          <button className="btn btn-primary" onClick={handleStart} disabled={isRunning || !cfg.selected_models.length}>
            Iniciar Entrenamiento
          </button>
          <button className="btn btn-danger" onClick={handleCancel} disabled={!isRunning}>
            Detener Entrenamiento
          </button>
        </div>
      </div>

      {job && (
        <div className="card" style={{ marginBottom: 18 }}>
          <h3>Progreso del Trabajo: {job.job_id} ({job.status.toUpperCase()})</h3>
          <p style={{ fontSize: "0.88rem", marginBottom: 8 }}>{job.message}</p>
          <div className="progress-track" style={{ marginBottom: 10 }}>
            <div className="progress-fill" style={{ width: `${Math.round(job.progress * 100)}%` }} />
          </div>
          {job.error && <div className="alert alert-warn">{job.error}</div>}
          {job.result && (
            <div>
              <div className="alert">
                Experimento <strong>{job.result.experiment_id}</strong> finalizado. Campeón sugerido: <strong>{job.result.champion_code}</strong>
              </div>
              {job.result.metrics.length > 0 && (
                <div style={{ marginBottom: 12 }}>
                  <DataTableCard
                    title={`Resultados en Test — ${job.result.experiment_id}`}
                    filename={`resultados_${job.result.experiment_id}`}
                    columns={["Código", "Tipo", "ROC-AUC", "PR-AUC", "Sensib.", "Especif.", "F1", "Brier"]}
                    rows={job.result.metrics.map((m) => [
                      String(m.codigo ?? ""),
                      String(m.tipo ?? ""),
                      Number(m.roc_auc ?? 0).toFixed(4),
                      Number(m.pr_auc ?? 0).toFixed(4),
                      Number(m.sensibilidad ?? 0).toFixed(4),
                      Number(m.especificidad ?? 0).toFixed(4),
                      Number(m.f1_score ?? 0).toFixed(4),
                      Number(m.brier_score ?? 0).toFixed(4),
                    ])}
                  />
                </div>
              )}
              <button className="btn btn-primary" onClick={() => handlePromote(job.result!.experiment_id)}>
                Promover artefactos a Producción
              </button>
            </div>
          )}
        </div>
      )}

      {promoteMsg && <div className="alert">{promoteMsg}</div>}

      <DataTableCard
        title="Registro Histórico de Experimentos"
        filename="tabla_historial_experimentos"
        columns={["Experiment ID", "Estado", "Objetivo", "Campeón", "Seed", "Modelos", "Acción"]}
        rows={expRows}
        renderCell={(val, _ri, ci) =>
          ci === 6 ? (
            <button
              className="btn btn-outline btn-xs"
              onClick={() => handlePromote(String(val))}
            >
              Promover
            </button>
          ) : ci === 0 ? (
            <strong>{String(val)}</strong>
          ) : (
            String(val)
          )
        }
      />
    </div>
  );
}
