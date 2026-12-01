# TRIPOD+AI CHECKLIST DE EVALUACIÓN Y TRANSPARENCIA (INV-03)
## Guía de Reporte de Modelos de Predicción Clínica basados en Inteligencia Artificial

Este documento verifica el cumplimiento de las recomendaciones internacionales **TRIPOD+AI (Collins et al., BMJ 2024)** para el sistema **MaternoAI**.

| Ítem | Sección TRIPOD+AI | Descripción del Estándar | Cumplimiento en MaternoAI | Evidencia en el Código / Documentación |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Título** | Identificar el estudio como desarrollo/validación de modelo de predicción clínica con IA/ML. | **CUMPLIDO** | `protocolo.md` Sección 1; Título oficial INV-03 |
| **2** | **Resumen** | Resumen estructurado: objetivos, diseño, participantes, métodos de IA, métricas, resultados y conclusiones. | **CUMPLIDO** | `protocolo.md` Sección 1 y Sección 3 |
| **3a** | **Antecedentes** | Explicar el contexto clínico y justificación de la necesidad del modelo de IA frente a métodos tradicionales. | **CUMPLIDO** | `protocolo.md` Sección 2; Justificación de determinantes sociales |
| **3b** | **Objetivos** | Especificar claramente la población objetivo y la intención clínica (estratificación de riesgo poblacional). | **CUMPLIDO** | `protocolo.md` Sección 3 y 5; Hipótesis H0/H1 detalladas |
| **4** | **Diseño del estudio** | Describir el diseño del estudio (retrospectivo, poblacional, cohorte analítica). | **CUMPLIDO** | `protocolo.md` Sección 4; Diagrama de flujo metodológico |
| **5a** | **Participantes** | Especificar fuentes de datos y criterios explícitos de inclusión y exclusión. | **CUMPLIDO** | `protocolo.md` Sección 5 y 7; Criterios ENDES/DHS |
| **5b** | **Fechas y ámbito** | Reportar marco temporal de recolección de datos y ámbito geográfico (Perú y regiones). | **CUMPLIDO** | `protocolo.md` Sección 5 y 7 |
| **6a** | **Desenlace (Outcome)** | Definir con precisión el desenlace clínico/poblacional primario y su método de medición. | **CUMPLIDO** | `protocolo.md` Sección 9; `diccionario_datos.md` |
| **6b** | **Ceguera de desenlace** | Describir si la medición del desenlace fue independiente de los predictores. | **CUMPLIDO** | Separación metodológica formal entre features maternos y desenlace neonatal |
| **7a** | **Predictores** | Definir claramente todos los predictores candidatos y su momento de medición. | **CUMPLIDO** | `diccionario_datos.md` Sección 1 |
| **7b** | **Ceguera de predictores** | Evaluación de predictores sin conocimiento del desenlace final. | **CUMPLIDO** | Pipeline automatizado en `src/maternoai/etl/features.py` |
| **8** | **Tamaño de muestra** | Justificar el tamaño muestral formalmente con método analítico reconocido (p. ej. Riley et al.). | **CUMPLIDO** | `protocolo.md` Sección 6; Cálculo con 3 criterios de Riley |
| **9** | **Datos faltantes** | Describir patrones de datos faltantes y método formal de manejo (KNN / Imputación estratificada). | **CUMPLIDO** | `protocolo.md` Sección 10; `cleaner.py` con registro de missingness |
| **10a**| **Preparación de datos** | Describir preprocesamiento, escalamiento, codificación de variables categóricas. | **CUMPLIDO** | `cleaner.py` y `features.py` con transformaciones reproducibles |
| **10b**| **Selección de modelo** | Detallar todas las arquitecturas evaluadas y la justificación de su inclusión (M1 a M5). | **CUMPLIDO** | `protocolo.md` Sección 11; M1 LR, M2 RF, M3 XGB, M4 Stacking, M5 Bayes+GB |
| **10c**| **Optimización e Hiperparámetros** | Protocolo de búsqueda de hiperparámetros y validación cruzada para evitar sobreajuste. | **CUMPLIDO** | `trainer.py` con 5-fold cross validation estratificada |
| **10d**| **Modelos Híbridos** | Documentar integración específica de ensambles y modelos probabilísticos causales. | **CUMPLIDO** | Capa probabilística pgmpy + Gradient Boosting en `m5_bayes_boost.py` |
| **11** | **Estrategia de validación**| Describir si la validación es por conglomerados geográficos o temporal independiente. | **CUMPLIDO** | `protocolo.md` Sección 12; Stratified Grouping por conglomerado |
| **12** | **Métricas de rendimiento**| Reportar discriminación (ROC-AUC, PR-AUC), calibración (Brier), y utilidad clínica (DCA). | **CUMPLIDO** | `metrics.py`; Curvas de decisión clínica implementadas |
| **13** | **Explicabilidad (XAI)** | Incorporar métodos interpretables globales y locales (SHAP) con justificación biomédica. | **CUMPLIDO** | `shap_explainer.py` y página Streamlit 05_xai.py |
| **14** | **Equidad y Sesgo (Fairness)**| Evaluar paridad predictiva y tasas de error por subgrupos vulnerables (rural vs urbano, etnia). | **CUMPLIDO** | `fairness.py` y página Streamlit 06_territorial.py |
| **15** | **Resultados numéricos**| Tablas completas de métricas con intervalos de confianza al 95% e índices estadísticos. | **CUMPLIDO** | `train_all.py` genera tabla comparativa persistida en BD |
| **16** | **Discusión y Limitaciones**| Discutir la no generalizabilidad a contextos sin atención primaria y advertencia de datos OMS. | **CUMPLIDO** | `protocolo.md` Sección 9 y 17 |
| **17** | **Implementación y Software**| Publicación de código fuente reproducible, dependencias fijadas y base de datos relacional. | **CUMPLIDO** | Monorepo completo con Docker, Streamlit y suite de pruebas |
