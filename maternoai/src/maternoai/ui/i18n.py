"""
Sistema de Internacionalización (i18n) para MaternoAI.
Soporte completo y dinámico para traducción bilingüe Español (ES) / Inglés (EN).
"""

from __future__ import annotations

import streamlit as st

MESSAGES = {
    "es": {
        # Controles globales
        "app_title": "MaternoAI | Plataforma de Vigilancia y Predicción Materno-Neonatal",
        "lang_selector_label": "🌐 Idioma / Language",
        "theme_selector_label": "🌓 Tema de Interfaz / Theme",
        "theme_light": "☀️ Claro (Light)",
        "theme_dark": "🌙 Oscuro (Dark)",
        "db_status_connected": "🟢 Operativo (Conectado)",
        "db_status_offline": "🟡 Offline / Local",
        "records_label": "Díadas Madre-Hijo en Base de Datos",
        "models_evaluated_label": "Modelos Entrenados y Evaluados",
        "hybrid_models_label": "Arquitecturas Híbridas (M4 y M5)",
        "repo_status_label": "Estado del Repositorio de Datos",
        "active_status": "2 Activas",
        "warning_who_ethical": "⚠️ **Regla Ética:** Los datos de la OMS sólo contextualizan tendencias macroestructurales; nunca se mezclan con registros individuales.",
        "sidebar_settings_header": "⚙️ Preferencias y Ajustes",

        # Home
        "home_main_header": "🤰 MaternoAI — Inteligencia Artificial Explicable",
        "home_sub_header": "Plataforma de Estratificación de Riesgo y Vigilancia Materno-Neonatal basada en Datos Poblacionales y Determinantes Sociales (INV-03)",
        "home_mission_title": "🎯 Misión Científica y Metodológica (INV-03)",
        "home_mission_desc": "La salud materna y neonatal constituye una prioridad crítica de salud pública en el Perú y América Latina. MaternoAI integra información poblacional armonizada (ENDES/DHS) y determinantes sociales de la salud para superar los sesgos de los modelos tradicionales y ofrecer estratificación oportuna y equitativa.",
        "home_tripod_alert": "Directriz TRIPOD+AI: El protocolo y sistema se adhieren rigurosamente a las recomendaciones de reporte transparente de modelos de predicción basados en IA (Collins et al., BMJ 2024).",
        "home_arch_title": "🔬 Arquitecturas Implementadas",
        "home_m1_desc": "**M1 (Regresión Logística):** Referencia lineal calibrada con ponderación de clases e interpretabilidad clínica.",
        "home_m2_desc": "**M2 (Random Forest):** Captura de interacciones no lineales de alto orden y particionamiento de variables.",
        "home_m3_desc": "**M3 (XGBoost):** Gradient boosting regularizado con optimización para datos tabulares y matrices dispersas.",
        "home_m4_desc": "**M4 (Stacking Ensemble Híbrido):** Meta-clasificador logístico que combina las predicciones fuera de muestra (OOF) de M1, M2 y M3.",
        "home_m5_desc": "**M5 (Bayesian Network + Gradient Boosting Híbrido):** Grafo causal acíclico dirigido (pgmpy) que incorpora priors de determinantes sociales acoplado con boosting residual.",
        "home_nav_title": "🧭 Navegación de Módulos",
        "home_nav_01": "**01 Dashboard:** Vigilancia epidemiológica, pirámides demográficas y prevalencias.",
        "home_nav_02": "**02 Controles Prenatales:** Análisis de cobertura, inicio tardío y barreras de acceso.",
        "home_nav_03": "**03 Vulnerabilidad:** Formulario clínico interactivo para predecir riesgo individual con M1-M5.",
        "home_nav_04": "**04 Comparación de Modelos:** Curvas ROC, PR, DCA, calibración y pruebas de hipótesis (DeLong/McNemar).",
        "home_nav_05": "**05 XAI Explicabilidad:** Importancia global de variables y análisis local individual vía SHAP.",
        "home_nav_06": "**06 Análisis Territorial:** Disparidad urbana/rural y equidad algorítmica por regiones.",
        "home_nav_07": "**07 Reportes Científicos:** Checklist y reporte formal TRIPOD+AI descargable.",
        "home_nav_08": "**08 Exportación:** Descarga de conjuntos analíticos en Excel (.xlsx) e informes en PDF.",
        "home_nav_09": "**09 Entrenamiento IA:** Configuración, optimización Optuna, validación cruzada sin fuga y registro de experimentos.",

        # 09 Entrenamiento
        "train_title": "⚙️ Módulo 09: Entrenamiento, Validación y Optimización de Modelos",
        "train_desc": "Configuración reproducible, prevención de fuga de información, validación por grupos, Optuna TPE, calibración probabilística y trazabilidad TRIPOD+AI.",

        # 01 Dashboard
        "dash_title": "📊 Módulo 01: Dashboard Materno-Neonatal y Vigilancia Epidemiológica",
        "dash_desc": "Monitorización continua de perfiles poblacionales, desenlaces neonatales observables y determinantes sociales.",
        "dash_filters": "Filtros de Exploración",
        "dash_filter_region": "Región Natural",
        "dash_filter_area": "Área de Residencia",
        "dash_total_records": "Total Registros",
        "dash_comp_risk": "Riesgo Compuesto",
        "dash_lbw": "Bajo Peso al Nacer",
        "dash_preterm": "Parto Pretérmino",
        "dash_inad_cpn": "CPN Inadecuado (<6)",
        "dash_tab_demog": "Demografía y Riqueza",
        "dash_tab_outcomes": "Desenlaces Clínicos",
        "dash_tab_who": "Contexto Macro (OMS GHO)",
        "dash_age_dist": "Distribución de Edad Materna por Área de Residencia",
        "dash_wealth_risk": "Prevalencia de Riesgo según Quintil de Riqueza",
        "dash_weight_dist": "Distribución de Peso al Nacer (g)",
        "dash_anemia_preterm": "Anemia Gestacional vs. Parto Pretérmino",
        "dash_who_title": "Contextualización Macroestructural Externa (OMS Global Health Observatory)",
        "dash_who_info": "ℹ️ **Aviso Metodológico:** Los indicadores de la OMS se incorporan exclusivamente para contextualizar las tendencias seculares nacionales del Perú. Nunca se fusionan a nivel de fila individual.",
        "dash_who_chart1": "Tendencia Nacional RMM (Estimaciones OMS / MINSA)",
        "dash_who_chart2": "Evolución de Cobertura de Parto Institucional (%)",

        # 02 Controles prenatales
        "cpn_title": "🩺 Módulo 02: Análisis de Controles Prenatales y Acceso a Servicios",
        "cpn_desc": "Evaluación del cumplimiento de la norma técnica MINSA/OMS (>= 6 CPN), inicio oportuno y brechas de traslado.",
        "cpn_avg_checks": "Promedio de Controles por Gestante",
        "cpn_pct_inadequate": "Control Prenatal Inadecuado (<6)",
        "cpn_pct_late": "Inicio Tardío (>14 semanas)",
        "cpn_avg_dist": "Tiempo Medio al Centro de Salud",
        "cpn_distrib_title": "Distribución del Número de Controles Prenatales",
        "cpn_start_title": "Semana del Primer Control Prenatal (Oportunidad)",
        "cpn_geo_barriers": "Barreras Geográficas: Tiempo de Traslado vs. Cobertura Inadecuada",
        "cpn_geo_scatter_title": "Correlación entre Lejanía Geográfica y Déficit de Controles Prenatales por Departamento",

        # 03 Vulnerabilidad
        "vuln_title": "📝 Módulo 03: Identificación y Predicción de Vulnerabilidad Individual",
        "vuln_desc": "Herramienta de apoyo a la decisión clínica para evaluar el riesgo de complicaciones materno-neonatales.",
        "vuln_sidebar_model": "Modelo Predictivo Seleccionado",
        "vuln_sec1": "1. Características Maternas y Sociodemográficas",
        "vuln_sec2": "2. Antecedentes Obstétricos y Clínicos",
        "vuln_sec3": "3. Atención Prenatal y Acceso",
        "vuln_age": "Edad Materna (años)",
        "vuln_area": "Área de Residencia",
        "vuln_region": "Región Natural",
        "vuln_alt": "Altitud (msnm)",
        "vuln_quintile": "Quintil de Riqueza",
        "vuln_edu": "Nivel Educativo",
        "vuln_lang": "Lengua Materna",
        "vuln_ins": "Tipo de Seguro",
        "vuln_parity": "Paridad Previa (N° Partos)",
        "vuln_inter": "Periodo Intergenésico (meses)",
        "vuln_cesarean": "Antecedente de Cesárea",
        "vuln_anemia": "Anemia Gestacional",
        "vuln_cpn": "Número de Controles Prenatales",
        "vuln_week_start": "Semana del Primer Control",
        "vuln_dist": "Tiempo al Establecimiento FONP/FONE (min)",
        "vuln_services": "Agua y Saneamiento en Vivienda",
        "vuln_btn_eval": "⚡ Evaluar Vulnerabilidad Materno-Neonatal",
        "vuln_res_header": "📋 Resultado de la Estratificación",
        "vuln_prob_label": "Probabilidad de Riesgo",
        "vuln_strat_low": "🟢 **Estratificación: BAJO RIESGO**\n\nContinuar seguimiento prenatal regular en centro de salud.",
        "vuln_strat_mod": "🟡 **Estratificación: RIESGO MODERADO**\n\nRequiere priorización de visitas domiciliarias y monitoreo de hemoglobina.",
        "vuln_strat_high": "🔴 **Estratificación: ALTO RIESGO DE VULNERABILIDAD**\n\nSe sugiere referencia oportuna a establecimiento con capacidad resolutiva (FONP/FONE).",
        "vuln_factors_identified": "Factores Determinantes Clave Identificados en esta Gestante:",
        "vuln_no_factors": "✅ No se detectaron factores de alarma críticos en los determinantes evaluados.",

        # 04 Comparación de modelos
        "comp_title": "📈 Módulo 04: Comparación Exhaustiva de Arquitecturas (M1 a M5)",
        "comp_desc": "Evaluación comparativa de discriminación clínica, calibración probabilística, utilidad neta (DCA) y contraste de hipótesis.",
        "comp_tbl_title": "1. Tabla Comparativa Oficial de Rendimiento (Test Set)",
        "comp_tab_roc": "Curvas ROC",
        "comp_tab_pr": "Curvas PR",
        "comp_tab_dca": "Curvas de Decisión (DCA)",
        "comp_tab_cal": "Calibración",
        "comp_tab_stats": "Pruebas de Hipótesis",
        "comp_roc_title": "Curvas Características Operativas del Receptor (ROC)",
        "comp_pr_title": "Curvas Precision-Recall (PR-AUC en Prevalencia Real)",
        "comp_dca_title": "Análisis de Curvas de Decisión Clínica (DCA - Decision Curve Analysis)",
        "comp_dca_desc": "El Beneficio Neto Clínico cuantifica la utilidad de intervenir a gestantes de riesgo según umbrales de decisión pt.",
        "comp_cal_title": "Curvas de Calibración Probabilística (Reliability Curves)",
        "comp_stats_title": "Pruebas de Hipótesis y Significación Estadística",

        # 05 XAI
        "xai_title": "🔍 Módulo 05: Inteligencia Artificial Explicable (XAI con SHAP)",
        "xai_desc": "Auditoría de transparencia algorítmica mediante valores Shapley aditivos (Lundberg & Lee, 2017).",
        "xai_sidebar_model": "Arquitectura",
        "xai_tab_global": "Explicabilidad Global (Determinantes Clave)",
        "xai_tab_local": "Explicabilidad Local (Caso Clínico)",
        "xai_global_desc": "Mide la magnitud promedio del impacto de cada variable sobre la probabilidad pronóstica de complicación neonatal.",
        "xai_local_desc": "Inspección de las fuerzas que empujan la predicción de una gestante específica hacia mayor o menor riesgo.",
        "xai_predicted_risk": "Riesgo Predicho en este Caso",
        "xai_base_risk": "Riesgo Base Poblacional",
        "xai_waterfall_title": "Factores que Empujan la Predicción (Rojo: Mayor Vulnerabilidad | Verde: Protección)",

        # 06 Análisis territorial
        "geo_title": "🗺️ Módulo 06: Análisis Territorial y Equidad Algorítmica",
        "geo_desc": "Vigilancia de brechas geográficas y certificación de equidad (Fairness) en los 25 departamentos del Perú.",
        "geo_tab_map": "Panorama Regional",
        "geo_tab_ranking": "Ranking Departamental",
        "geo_tab_fairness": "Auditoría de Equidad (Fairness)",
        "geo_chart1_title": "Prevalencia de Riesgo Compuesto por Departamento (Orden Descendente)",
        "geo_chart2_title": "Relación entre Proporción Rural y Bajo Peso por Departamento",
        "geo_fairness_desc": "Para certificar que el modelo de IA no amplifica desigualdades estructurales, se evalúa: 1. Equal Opportunity (Igualdad de Oportunidad) y 2. Ratio de Disparidad.",
        "geo_tpr_rural": "Sensibilidad en Área Rural (TPR)",
        "geo_tpr_urban": "Sensibilidad en Área Urbana (TPR)",
        "geo_disparity": "Ratio de Disparidad TPR",
        "geo_fairness_status": "Cumplimiento de Equidad (80%-125%)",
        "geo_regional_perf": "Desempeño Diagnóstico por Macro-Región",

        # 07 Reportes científicos
        "rep_title": "📜 Módulo 07: Reportes Científicos y Cumplimiento TRIPOD+AI",
        "rep_desc": "Auditoría metodológica conforme a la guía internacional TRIPOD+AI (Collins et al., BMJ 2024).",
        "rep_tab_chk": "TRIPOD+AI Checklist (27 Ítems)",
        "rep_tab_doc": "Reporte Oficial Estructurado",
        "rep_tab_vanc": "Referencias Estilo Vancouver",
        "rep_download_md": "📥 Descargar Reporte TRIPOD+AI (Markdown)",

        # 08 Exportación
        "exp_title": "📥 Módulo 08: Exportación Científica a Excel y PDF",
        "exp_desc": "Generación automatizada de entregables tabulares y reportes clínicos para investigadores y comités éticos.",
        "exp_excel_title": "📊 Exportación a Microsoft Excel (.xlsx)",
        "exp_excel_desc": "El libro de cálculo incluye 3 pestañas: Métricas_Modelos, Muestra_Cohorte y Equidad_Territorial.",
        "exp_btn_gen_excel": "Generar Archivo Excel",
        "exp_btn_dl_excel": "⬇️ Descargar Archivo Excel (.xlsx)",
        "exp_pdf_title": "📄 Exportación a Documento PDF (.pdf)",
        "exp_pdf_desc": "Informe formal maquetado con ReportLab: resumen, tabla de modelos y consideraciones éticas.",
        "exp_btn_gen_pdf": "Generar Informe PDF",
        "exp_btn_dl_pdf": "⬇️ Descargar Informe PDF (.pdf)",
        "exp_csv_title": "💾 Exportación Directa de Cohorte Procesada (CSV)",
        "exp_btn_dl_csv": "⬇️ Descargar Muestra de Datos en CSV (.csv)"
    },

    "en": {
        # Global controls
        "app_title": "MaternoAI | Maternal-Neonatal Surveillance & Prediction Platform",
        "lang_selector_label": "🌐 Language / Idioma",
        "theme_selector_label": "🌓 UI Theme / Tema",
        "theme_light": "☀️ Light (Claro)",
        "theme_dark": "🌙 Dark (Oscuro)",
        "db_status_connected": "🟢 Operational (Connected)",
        "db_status_offline": "🟡 Offline / Local",
        "records_label": "Mother-Infant Dyads in Database",
        "models_evaluated_label": "Trained & Evaluated Models",
        "hybrid_models_label": "Hybrid Architectures (M4 & M5)",
        "repo_status_label": "Data Repository Status",
        "active_status": "2 Active",
        "warning_who_ethical": "⚠️ **Ethical Rule:** WHO aggregate data only contextualize macro trends; they are never merged into individual records.",
        "sidebar_settings_header": "⚙️ Settings & Preferences",

        # Home
        "home_main_header": "🤰 MaternoAI — Explainable Artificial Intelligence",
        "home_sub_header": "Maternal-Neonatal Risk Stratification and Surveillance Platform Based on Population Data and Social Determinants (INV-03)",
        "home_mission_title": "🎯 Scientific & Methodological Mission (INV-03)",
        "home_mission_desc": "Maternal and neonatal health is a critical public health priority in Peru and Latin America. MaternoAI integrates harmonized population microdata (ENDES/DHS) and social determinants of health to overcome traditional model biases and deliver timely, equitable stratification.",
        "home_tripod_alert": "TRIPOD+AI Guideline: The protocol and system strictly adhere to international recommendations for transparent reporting of AI prediction models (Collins et al., BMJ 2024).",
        "home_arch_title": "🔬 Implemented Architectures",
        "home_m1_desc": "**M1 (Logistic Regression):** Calibrated linear baseline with class weighting and direct clinical interpretability.",
        "home_m2_desc": "**M2 (Random Forest):** Bagging ensemble capturing high-order non-linear feature interactions.",
        "home_m3_desc": "**M3 (XGBoost):** Regularized gradient boosting optimized for tabular and sparse demographic matrices.",
        "home_m4_desc": "**M4 (Hybrid Stacking Ensemble):** Meta-logistic classifier synthesizing out-of-fold probability predictions from M1, M2, and M3.",
        "home_m5_desc": "**M5 (Hybrid Bayesian Network + Gradient Boosting):** Directed acyclic graph (pgmpy) causal structure embedding social determinant priors coupled with residual boosting.",
        "home_nav_title": "🧭 Module Navigation",
        "home_nav_01": "**01 Dashboard:** Epidemiological surveillance, demographic distributions, and event prevalences.",
        "home_nav_02": "**02 Prenatal Care:** Coverage analysis, delayed onset, and geographical access barriers.",
        "home_nav_03": "**03 Vulnerability:** Interactive clinical form for individual maternal-neonatal risk stratification with M1-M5.",
        "home_nav_04": "**04 Model Comparison:** ROC, PR, DCA curves, calibration reliability, and hypothesis testing (DeLong/McNemar).",
        "home_nav_05": "**05 XAI Explainability:** Global feature attribution and individual patient local waterfalls via SHAP.",
        "home_nav_06": "**06 Territorial Analysis:** Rural/urban disparity ratios and regional algorithmic fairness certification.",
        "home_nav_07": "**07 Scientific Reports:** Official 27-item TRIPOD+AI checklist and downloadable compliance report.",
        "home_nav_08": "**08 Export:** Download analytic matrices in Excel (.xlsx) and publication-ready PDF reports.",
        "home_nav_09": "**09 AI Training:** Reproducible configuration, Optuna TPE optimization, leakage-free CV, and experiment registry.",

        # 09 Training
        "train_title": "⚙️ Module 09: Model Training, Validation & Hyperparameter Optimization",
        "train_desc": "Reproducible setup, data leakage prevention, group-aware CV, Optuna TPE, probability calibration, and TRIPOD+AI traceability.",

        # 01 Dashboard
        "dash_title": "📊 Module 01: Maternal-Neonatal Dashboard & Epidemiological Surveillance",
        "dash_desc": "Continuous monitoring of population profiles, observable neonatal outcomes, and social determinants.",
        "dash_filters": "Exploration Filters",
        "dash_filter_region": "Natural Region",
        "dash_filter_area": "Area of Residence",
        "dash_total_records": "Total Records",
        "dash_comp_risk": "Composite Risk",
        "dash_lbw": "Low Birth Weight",
        "dash_preterm": "Preterm Birth",
        "dash_inad_cpn": "Inadequate Care (<6 CPN)",
        "dash_tab_demog": "Demographics & Wealth",
        "dash_tab_outcomes": "Clinical Outcomes",
        "dash_tab_who": "Macro Context (WHO GHO)",
        "dash_age_dist": "Maternal Age Distribution by Area of Residence",
        "dash_wealth_risk": "Composite Risk Prevalence by Wealth Quintile",
        "dash_weight_dist": "Birth Weight Distribution (g)",
        "dash_anemia_preterm": "Gestational Anemia vs. Preterm Birth",
        "dash_who_title": "External Macrostructural Context (WHO Global Health Observatory)",
        "dash_who_info": "ℹ️ **Methodological Notice:** WHO aggregate indicators are incorporated strictly for national trend context in Peru. They are never merged at the individual level.",
        "dash_who_chart1": "National MMR Trend (WHO / Ministry of Health Estimates)",
        "dash_who_chart2": "Institutional Birth Coverage Evolution (%)",

        # 02 Controles prenatales
        "cpn_title": "🩺 Module 02: Prenatal Care & Service Access Analysis",
        "cpn_desc": "Assessment of technical guideline compliance (>= 6 visits), early initiation, and travel time barriers.",
        "cpn_avg_checks": "Average Visits per Mother",
        "cpn_pct_inadequate": "Inadequate Prenatal Visits (<6)",
        "cpn_pct_late": "Delayed Initiation (>14 weeks)",
        "cpn_avg_dist": "Average Travel Time to Health Center",
        "cpn_distrib_title": "Distribution of Total Prenatal Care Visits",
        "cpn_start_title": "Week of First Prenatal Check (Timeliness)",
        "cpn_geo_barriers": "Geographic Barriers: Travel Time vs. Inadequate Care",
        "cpn_geo_scatter_title": "Correlation between Distance and Prenatal Care Deficits by Department",

        # 03 Vulnerabilidad
        "vuln_title": "📝 Module 03: Individual Vulnerability Identification & Prediction",
        "vuln_desc": "Clinical decision support tool to evaluate individual maternal and neonatal complication risk.",
        "vuln_sidebar_model": "Selected Prediction Model",
        "vuln_sec1": "1. Maternal & Sociodemographic Characteristics",
        "vuln_sec2": "2. Obstetric History & Clinical Factors",
        "vuln_sec3": "3. Prenatal Care & Facility Access",
        "vuln_age": "Maternal Age (years)",
        "vuln_area": "Area of Residence",
        "vuln_region": "Natural Region",
        "vuln_alt": "Altitude (meters above sea level)",
        "vuln_quintile": "Wealth Quintile",
        "vuln_edu": "Education Level",
        "vuln_lang": "Native Language",
        "vuln_ins": "Health Insurance",
        "vuln_parity": "Previous Parity (N° Deliveries)",
        "vuln_inter": "Intergenic Interval (months)",
        "vuln_cesarean": "Previous Cesarean Section",
        "vuln_anemia": "Gestational Anemia",
        "vuln_cpn": "Number of Prenatal Visits",
        "vuln_week_start": "Week of First Visit",
        "vuln_dist": "Time to Comprehensive Center (min)",
        "vuln_services": "Basic Water & Sanitation at Home",
        "vuln_btn_eval": "⚡ Evaluate Maternal-Neonatal Vulnerability",
        "vuln_res_header": "📋 Stratification Results",
        "vuln_prob_label": "Risk Probability",
        "vuln_strat_low": "🟢 **Stratification: LOW RISK**\n\nContinue standard prenatal monitoring at local health facility.",
        "vuln_strat_mod": "🟡 **Stratification: MODERATE RISK**\n\nRequires prioritized home visits and periodic hemoglobin surveillance.",
        "vuln_strat_high": "🔴 **Stratification: HIGH VULNERABILITY RISK**\n\nTimely referral to higher-acuity obstetric facility (FONP/FONE) is recommended.",
        "vuln_factors_identified": "Key Determinant Factors Identified for this Patient:",
        "vuln_no_factors": "✅ No critical alarm factors detected among evaluated determinants.",

        # 04 Comparación de modelos
        "comp_title": "📈 Module 04: Comprehensive Architecture Comparison (M1 to M5)",
        "comp_desc": "Comparative benchmark of clinical discrimination, probabilistic calibration, decision curve net benefit (DCA), and hypothesis testing.",
        "comp_tbl_title": "1. Official Performance Benchmark Table (Independent Test Set)",
        "comp_tab_roc": "ROC Curves",
        "comp_tab_pr": "PR Curves",
        "comp_tab_dca": "Decision Curves (DCA)",
        "comp_tab_cal": "Calibration",
        "comp_tab_stats": "Hypothesis Tests",
        "comp_roc_title": "Receiver Operating Characteristic (ROC) Curves",
        "comp_pr_title": "Precision-Recall (PR-AUC) Curves",
        "comp_dca_title": "Decision Curve Analysis (Clinical Net Benefit DCA)",
        "comp_dca_desc": "Clinical Net Benefit quantifies the clinical utility of intervention across decision thresholds pt.",
        "comp_cal_title": "Probabilistic Calibration Curves (Reliability)",
        "comp_stats_title": "Hypothesis Tests & Statistical Significance",

        # 05 XAI
        "xai_title": "🔍 Module 05: Explainable Artificial Intelligence (XAI with SHAP)",
        "xai_desc": "Algorithmic audit via Shapley Additive Explanations (Lundberg & Lee, 2017).",
        "xai_sidebar_model": "Architecture",
        "xai_tab_global": "Global Explainability (Key Determinants)",
        "xai_tab_local": "Local Explainability (Clinical Case)",
        "xai_global_desc": "Measures mean absolute impact of each determinant on neonatal vulnerability risk.",
        "xai_local_desc": "Inspects forces driving an individual mother's risk prediction up or down.",
        "xai_predicted_risk": "Predicted Risk for this Case",
        "xai_base_risk": "Population Base Risk",
        "xai_waterfall_title": "Prediction Drivers (Red: Increases Risk | Green: Protective)",

        # 06 Análisis territorial
        "geo_title": "🗺️ Module 06: Territorial Analysis & Algorithmic Fairness",
        "geo_desc": "Spatial surveillance across Peru's 25 departments and fairness certification.",
        "geo_tab_map": "Regional Overview",
        "geo_tab_ranking": "Department Ranking",
        "geo_tab_fairness": "Fairness Audit",
        "geo_chart1_title": "Composite Risk Prevalence by Department (Descending)",
        "geo_chart2_title": "Rural Proportion vs. Low Birth Weight by Department",
        "geo_fairness_desc": "To certify that the AI model does not amplify structural inequities, we audit: 1. Equal Opportunity and 2. Disparity Ratio.",
        "geo_tpr_rural": "Sensitivity in Rural Areas (TPR)",
        "geo_tpr_urban": "Sensitivity in Urban Areas (TPR)",
        "geo_disparity": "TPR Disparity Ratio",
        "geo_fairness_status": "Fairness Compliance (80%-125%)",
        "geo_regional_perf": "Diagnostic Performance by Macro-Region",

        # 07 Reportes científicos
        "rep_title": "📜 Module 07: Scientific Reports & TRIPOD+AI Compliance",
        "rep_desc": "Methodological audit following the international TRIPOD+AI statement (Collins et al., BMJ 2024).",
        "rep_tab_chk": "TRIPOD+AI Checklist (27 Items)",
        "rep_tab_doc": "Official Structured Report",
        "rep_tab_vanc": "Vancouver Style References",
        "rep_download_md": "📥 Download TRIPOD+AI Report (Markdown)",

        # 08 Exportación
        "exp_title": "📥 Module 08: Scientific Export to Excel and PDF",
        "exp_desc": "Automated delivery of tabular workbooks and clinical reports for researchers and ethics boards.",
        "exp_excel_title": "📊 Microsoft Excel Export (.xlsx)",
        "exp_excel_desc": "Workbook includes 3 sheets: Model_Metrics, Cohort_Sample, and Territorial_Fairness.",
        "exp_btn_gen_excel": "Generate Excel Workbook",
        "exp_btn_dl_excel": "⬇️ Download Excel File (.xlsx)",
        "exp_pdf_title": "📄 Formal PDF Document Export (.pdf)",
        "exp_pdf_desc": "Typeset with ReportLab: executive summary, model table, and ethical considerations.",
        "exp_btn_gen_pdf": "Generate PDF Report",
        "exp_btn_dl_pdf": "⬇️ Download PDF File (.pdf)",
        "exp_csv_title": "💾 Direct Clean Cohort Export (CSV)",
        "exp_btn_dl_csv": "⬇️ Download Sample Data in CSV (.csv)"
    }
}


def get_current_lang() -> str:
    """Retorna el idioma actual de la sesión ('es' o 'en')."""
    if "lang" not in st.session_state:
        st.session_state["lang"] = "es"
    return st.session_state["lang"]


def set_lang(lang_code: str):
    """Establece el idioma activo ('es' o 'en')."""
    if lang_code in ["es", "en"]:
        st.session_state["lang"] = lang_code


def t(key: str) -> str:
    """Traduce una clave al idioma activo con fallback seguro en español."""
    lang = get_current_lang()
    lang_dict = MESSAGES.get(lang, MESSAGES["es"])
    return lang_dict.get(key, MESSAGES["es"].get(key, key))
