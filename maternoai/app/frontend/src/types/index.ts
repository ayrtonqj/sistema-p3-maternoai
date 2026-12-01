export interface OverviewData {
  db_connected: boolean;
  total_mothers: number;
  total_models: number;
  total_experiments: number;
  available_models: string[];
  dataset_rows: number;
  is_synthetic: boolean;
}

export interface DashboardData {
  kpis: {
    total_records: number;
    composite_risk_pct: number;
    low_birth_weight_pct: number;
    preterm_pct: number;
    inadequate_cpn_pct: number;
  };
  age_histogram: Array<{ bin: string; bin_mid: number; Urbana: number; Rural: number; total: number }>;
  wealth_risk: Array<{ quintile: string; risk_pct: number }>;
  birth_weight_by_region: Array<{
    region: string;
    area: string;
    mean_g: number;
    median_g: number;
    q1_g: number;
    q3_g: number;
  }>;
  anemia_preterm: Array<{ anemia: string; preterm_pct: number }>;
  who_trends: Array<{ year: number; mmr_per_100k: number; institutional_birth_pct: number }>;
}

export interface CpnData {
  avg_checks: number;
  pct_inadequate: number;
  pct_late_start: number;
  avg_distance_min: number;
  cpn_histogram: Array<{ bin: string; bin_mid: number; Urbana: number; Rural: number; total: number }>;
  start_week_histogram: Array<{ bin: string; bin_mid: number; Urbana: number; Rural: number; total: number }>;
  departmental_barriers: Array<{
    departamento: string;
    region_natural: string;
    distancia_media: number;
    pct_inadecuado: number;
    pct_rural: number;
    total: number;
  }>;
}

export interface VulnerabilityPayload {
  model_code: string;
  edad_materna: number;
  area_residencia: "Urbana" | "Rural";
  region_natural: "Costa" | "Sierra" | "Selva" | "Lima";
  altitud_msnm: number;
  quintil_riqueza: number;
  educacion_num: number;
  lengua_originaria: number;
  tipo_seguro: "SIS" | "EsSalud" | "Privado" | "Ninguno";
  paridad_previa: number;
  periodo_intergenesico_meses: number;
  antecedente_cesarea: number;
  anemia_gestacional: number;
  numero_controles_total: number;
  semana_primer_control: number;
  distancia_minutos: number;
  vivienda_servicios_basicos: number;
}

export interface VulnerabilityResult {
  model_code: string;
  probability: number;
  probability_pct: number;
  risk_level: "low" | "moderate" | "high";
  threshold_used: number;
  predicted_class: number;
  identified_factors: Array<{ severity: string; label: string }>;
  features: Record<string, number>;
}

export interface ModelsComparisonData {
  metrics: Array<Record<string, string | number>>;
  roc_curves: Record<string, Array<{ x: number; y: number }>>;
  pr_curves: Record<string, Array<{ x: number; y: number }>>;
  dca_curves: {
    thresholds: number[];
    treat_all: number[];
    models: Record<string, number[]>;
  };
  calibration_curves: Record<string, Array<{ pred: number; obs: number }>>;
}

export interface XaiGlobalData {
  model_code: string;
  features: Array<{ feature: string; mean_abs_shap: number }>;
}

export interface XaiLocalResult {
  model_code: string;
  base_value: number;
  predicted_risk: number;
  contributions: Array<{
    feature: string;
    value: number;
    shap_value: number;
    direction: string;
  }>;
}

export interface TerritorialData {
  departmental_summary: Array<{
    departamento: string;
    region_natural: string;
    n_mujeres: number;
    pct_riesgo: number;
    pct_bajo_peso: number;
    pct_pretermino: number;
    pct_cpn_inadecuado: number;
    pct_rural: number;
    altitud_media: number;
  }>;
  fairness_model_code: string;
  fairness_rural_urban: {
    tpr_rural: number;
    tpr_urban: number;
    disparity_ratio_tpr: number;
    statistical_parity_diff: number;
    auc_rural: number;
    auc_urban: number;
    fairness_compliant: boolean;
  } | null;
  fairness_regional: Array<{
    region: string;
    n_muestras: number;
    prevalencia: number;
    roc_auc: number;
    brier_score: number;
    sensibilidad: number;
  }>;
}

export interface TrainingStartPayload {
  selected_models: string[];
  target_col: string;
  group_col: string | null;
  cv_folds: number;
  use_optuna: boolean;
  n_trials: number;
  timeout_seconds: number;
  use_nested_cv: boolean;
  imbalance_strategy: string;
  calibration_method: string;
  threshold_criterion: string;
  seed: number;
}

export interface TrainingJobStatus {
  job_id: string;
  status: "queued" | "running" | "completed" | "cancelled" | "failed";
  progress: number;
  message: string;
  live_trials: Array<{ model: string; trial: number; pr_auc_mean: number; roc_auc_mean: number }>;
  result: {
    experiment_id: string;
    cancelled: boolean;
    champion_code: string | null;
    metrics: Array<Record<string, unknown>>;
    histories: Record<string, Array<Record<string, unknown>>>;
    manifest: Record<string, unknown>;
  } | null;
  error: string | null;
}

export interface TripodData {
  checklist: Array<{ item: string; section: string; criterion: string; status: string }>;
  markdown: string;
  references: string[];
}
