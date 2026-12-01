import type {
  CpnData,
  DashboardData,
  ModelsComparisonData,
  OverviewData,
  TerritorialData,
  TrainingJobStatus,
  TrainingStartPayload,
  TripodData,
  VulnerabilityPayload,
  VulnerabilityResult,
  XaiGlobalData,
  XaiLocalResult,
} from "../types";

const BASE = import.meta.env.VITE_API_URL ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`HTTP ${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getOverview: () => request<OverviewData>("/api/v1/overview"),

  getDashboard: (regions: string[], areas: string[]) => {
    const q = new URLSearchParams();
    regions.forEach((r) => q.append("regions", r));
    areas.forEach((a) => q.append("areas", a));
    return request<DashboardData>(`/api/v1/dashboard?${q.toString()}`);
  },

  getCpn: () => request<CpnData>("/api/v1/cpn"),

  getAvailablePredictModels: () =>
    request<{ available_models: string[]; default_model: string }>("/api/v1/predict/models"),

  predictVulnerability: (payload: VulnerabilityPayload) =>
    request<VulnerabilityResult>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getModelsComparison: () => request<ModelsComparisonData>("/api/v1/models/comparison"),

  getXaiGlobal: (modelCode: string) =>
    request<XaiGlobalData>(`/api/v1/xai/global?model_code=${encodeURIComponent(modelCode)}`),

  postXaiLocal: (payload: {
    model_code: string;
    numero_controles_total: number;
    area_residencia: string;
    anemia_gestacional: number;
    semana_primer_control: number;
    distancia_minutos: number;
    quintil_riqueza: number;
    edad_materna: number;
  }) =>
    request<XaiLocalResult>("/api/v1/xai/local", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getTerritorial: (modelCode: string) =>
    request<TerritorialData>(`/api/v1/territorial?model_code=${encodeURIComponent(modelCode)}`),

  getTrainingDatasetInfo: (targetCol: string) =>
    request<{
      n_rows: number;
      is_synthetic: boolean;
      primary_prevalence_pct: number | null;
      dataset_sha256_short: string;
      valid_features: string[];
      excluded_leakage_features: string[];
    }>(`/api/v1/training/dataset-info?target_col=${encodeURIComponent(targetCol)}`),

  startTraining: (payload: TrainingStartPayload) =>
    request<TrainingJobStatus>("/api/v1/training/start", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  getTrainingJob: (jobId: string) =>
    request<TrainingJobStatus>(`/api/v1/training/jobs/${encodeURIComponent(jobId)}`),

  cancelTrainingJob: (jobId: string) =>
    request<{ job_id: string; cancel_requested: boolean }>(
      `/api/v1/training/jobs/${encodeURIComponent(jobId)}/cancel`,
      { method: "POST" }
    ),

  getExperiments: () =>
    request<{ experiments: Array<Record<string, unknown>> }>("/api/v1/training/experiments"),

  promoteExperiment: (expId: string) =>
    request<{ experiment_id: string; promoted_artifacts: string[] }>(
      `/api/v1/training/experiments/${encodeURIComponent(expId)}/promote`,
      { method: "POST" }
    ),

  getTripod: () => request<TripodData>("/api/v1/reports/tripod"),

  exportUrls: {
    tripodMd: `${BASE}/api/v1/reports/export/tripod.md`,
    excel: `${BASE}/api/v1/reports/export/excel`,
    pdf: `${BASE}/api/v1/reports/export/pdf`,
    csv: `${BASE}/api/v1/reports/export/csv`,
  },
};
