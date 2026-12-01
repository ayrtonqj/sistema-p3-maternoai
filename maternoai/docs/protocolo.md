# PROTOCOLO DE INVESTIGACIÓN CLÍNICA Y CIENCIA DE DATOS (INV-03)
## MaternoAI: Modelo Híbrido Explicable para Identificar Factores Asociados al Riesgo Materno-Neonatal Mediante Datos Poblacionales y Determinantes Sociales

---

### SECCIÓN 1: RESUMEN EJECUTIVO

La morbimortalidad materna y neonatal sigue representando un desafío prioritario en salud pública en el Perú y América Latina, caracterizado por marcadas inequidades territoriales entre zonas urbanas y rurales y brechas de acceso a controles prenatales oportunos y de calidad. El proyecto **MaternoAI (INV-03)** diseña, implementa y valida un sistema integral de inteligencia artificial híbrida y explicable orientado a la estratificación de vulnerabilidad materno-neonatal a partir de datos poblacionales y determinantes sociales de la salud.

Integrando encuestas poblacionales oficiales (ENDES - Encuesta Demográfica y de Salud Familiar, DHS Program) y contextualización epidemiológica macroestructural (WHO Global Health Observatory), el estudio compara sistemáticamente cinco arquitecturas algorítmicas:
1. **M1 (Regresión Logística):** Modelo basal interpretable de referencia clínica.
2. **M2 (Random Forest):** Modelo de ensamble bagging para captura de interacciones no lineales complejas.
3. **M3 (XGBoost):** Potenciación de gradiente optimizada para datos tabulares heterogéneos.
4. **M4 (Stacking Ensemble Híbrido):** Combinación de meta-aprendizaje que sintetiza predicciones de RF, XGB y LR con meta-clasificador logístico regularizado.
5. **M5 (Bayesian Network + Gradient Boosting Híbrido):** Arquitectura híbrida probabilística que modela la estructura causal previa mediante grafos probabilísticos acíclicos dirigidos (DAG) combinados con boosting residual.

El protocolo se rige por las directrices internacionales **TRIPOD+AI** (*Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis - Artificial Intelligence*), incorporando análisis de curvas de decisión clínica (DCA), calibración probabilística, equidad algorítmica territorial (fairness rural/urbano) y explicabilidad local/global mediante valores SHAP (*SHapley Additive exPlanations*).

---

### SECCIÓN 2: ANTECEDENTES Y JUSTIFICACIÓN CLÍNICO-EPIDEMIOLÓGICA

En América Latina, y particularmente en las regiones andinas y amazónicas del Perú, los determinantes sociales —tales como la ruralidad extrema, la pobreza multidimensional, la baja escolaridad materna, las barreras idiomáticas y la lejanía física a establecimientos de salud con capacidad quirúrgica obstétrica (FONP/FONE)— condicionan de forma crítica el pronóstico materno-perinatal.

Históricamente, los sistemas de vigilancia epidemiológica se han sustentado en indicadores agregados o en modelos lineales retrospectivos que no capturan adecuadamente las complejas sinergias e interacciones de segundo y tercer orden entre determinantes sociales y condiciones biológicas (p. ej., anemia gestacional moderada/severa combinada con multiparidad y déficit de controles prenatales). Asimismo, las encuestas poblacionales como ENDES proporcionan un volumen rico de información materna y neonatal, pero presentan desafíos metodológicos: naturaleza transversal, patrones de datos faltantes no aleatorios y ausencia de variables clínicas intrahospitalarias de alta resolución. 

Por ende, existe una necesidad imperiosa de herramientas computacionales que permitan:
- Discriminar con rigor entre **resultados neonatales observables a nivel poblacional** (bajo peso al nacer, prematurez reportada, controles prenatales insuficientes) y **complicaciones clínicas específicas hospitalarias**.
- Contextualizar el riesgo sin incurrir en falacias ecológicas, manteniendo los indicadores de la OMS como capas de contextualización macro y no como registros a nivel de individuo.
- Ofrecer explicabilidad auditable a profesionales de la salud y tomadores de decisiones sanitarias.

---

### SECCIÓN 3: PREGUNTA CIENTÍFICA, HIPÓTESIS Y OBJETIVOS

#### 3.1. Pregunta de Investigación
¿En qué medida los modelos híbridos de machine learning que integran determinantes sociales y características maternas superan a los modelos estadísticos convencionales e individuales en la estratificación de perfiles de vulnerabilidad materno-neonatal en datos poblacionales de Perú?

#### 3.2. Hipótesis General
La combinación de variables maternas, obstétricas y determinantes sociales de la salud mediante arquitecturas de ensamble híbrido (Stacking) y modelos híbridos probabilísticos-gradientes mejora significativamente la discriminación (ROC-AUC > 0.82), la calibración (Brier Score < 0.12) y la equidad territorial en la identificación de vulnerabilidad materno-neonatal observable frente a modelos tradicionales individuales.

#### 3.3. Objetivos Específicos e Hipótesis Estadísticas (H0 / H1)

* **Objetivo 1 (Caracterización epidemiológica):** Caracterizar los determinantes sociales, factores maternos y antecedentes obstétricos asociados a la vulnerabilidad materno-neonatal.
  * **$H_0^{(1)}$:** No existen diferencias estadísticamente significativas en la distribución de controles prenatales y resultados neonatales adversos según área de residencia (rural vs. urbana) ni quintil de riqueza.
  * **$H_1^{(1)}$:** Existen disparidades significativas ($p < 0.001$, prueba Chi-cuadrado / Mann-Whitney) en el acceso a controles prenatales y desenlaces neonatales adversos asociadas al gradiente socioeconómico y territorial.

* **Objetivo 2 (Desarrollo y Entrenamiento):** Implementar y entrenar cinco arquitecturas predictivas (M1 Regresión Logística, M2 Random Forest, M3 XGBoost, M4 Stacking Híbrido, M5 Red Bayesiana + Gradient Boosting) bajo validación por conglomerados geográficos.
  * **$H_0^{(2)}$:** Las arquitecturas híbridas (M4 y M5) presentan un área bajo la curva ROC idéntica a la del modelo de referencia logístico M1 ($\text{AUC}_{M4/M5} = \text{AUC}_{M1}$).
  * **$H_1^{(2)}$:** Al menos uno de los modelos híbridos supera con significancia estadística al modelo M1 en discriminación evaluado por prueba de DeLong ($p < 0.05$).

* **Objetivo 3 (Evaluación de Rendimiento Clínico y Calibración):** Evaluar el desempeño de los modelos mediante ROC-AUC, PR-AUC, Sensibilidad, Especificidad, F1-score, Brier Score y Curvas de Decisión Clínica (DCA).
  * **$H_0^{(3)}$:** El beneficio neto clínico evaluado por Decision Curve Analysis no difiere entre los modelos predictivos en el rango de umbrales clínicos de decisión de 10% a 40%.
  * **$H_1^{(3)}$:** El modelo híbrido proporciona un beneficio neto clínico superior y menor error de calibración (Brier score inferior) en dicho rango terapéutico.

* **Objetivo 4 (Explicabilidad Algorítmica - XAI):** Cuantificar la contribución local y global de las características mediante valores Shapley (TreeSHAP / KernelSHAP).
  * **$H_0^{(4)}$:** La importancia de características de determinantes sociales es nula o marginal comparada con las variables biológicas maternas (peso Shapley promedio $< 5\%$).
  * **$H_1^{(4)}$:** Los determinantes sociales (acceso vial/sanitario, quintil de riqueza, educación materna) explican más del 25% de la varianza del riesgo en las atribuciones SHAP globales.

* **Objetivo 5 (Equidad Algorítmica y Generalización Territorial):** Evaluar la generalización de los modelos entre macro-regiones (Costa, Sierra, Selva) y ámbitos rural vs. urbano para certificar ausencia de sesgo algorítmico sistemático.
  * **$H_0^{(5)}$:** El modelo presenta paridad predictiva estricta ($\Delta \text{TPR} < 0.05$) entre poblaciones rurales y urbanas.
  * **$H_1^{(5)}$:** Existe una brecha de desempeño diagnóstica significativa entre regiones que requiere calibración estratificada o umbrales específicos por ámbito geográfico.

---

### SECCIÓN 4: DISEÑO METODOLÓGICO DEL ESTUDIO

Estudio analítico observacional, retrospectivo, basado en datos poblacionales de base secundaria (encuestas de demografía y salud materna y registros de microdatos ENDES/DHS) acoplado a un marco de modelado predictivo multivariado y simulación de escenarios conforme a las guías internacionales TRIPOD+AI.

```mermaid
flowchart TD
    A["Datos Poblacionales (ENDES / DHS)"] --> B["Limpieza y Control de Calidad"]
    B --> C["Definición de Desenlaces y Determinantes Sociales"]
    C --> D["Partición Conglomerada Geográfica (Train / Validation / Test)"]
    D --> E["Ingeniería de Características y Estandarización"]
    E --> F1["M1: Regresión Logística"]
    E --> F2["M2: Random Forest"]
    E --> F3["M3: XGBoost"]
    F1 & F2 & F3 --> F4["M4: Stacking Ensemble (Meta-LR)"]
    E --> F5["M5: Bayesian Network + Gradient Boosting"]
    F4 & F5 --> G["Evaluación Comparativa (DeLong, DCA, Brier, Fairness)"]
    G --> H["Explicabilidad XAI (SHAP Global y Local)"]
    H --> I["Despliegue MaternoAI (Streamlit + PostgreSQL)"]
```

---

### SECCIÓN 5: POBLACIÓN, ÁMBITO Y CRITERIOS DE INCLUSIÓN/EXCLUSIÓN

#### 5.1. Población Objetivo
Mujeres en edad fértil (15–49 años) con registro de embarazos o partos en los últimos 5 años en el territorio peruano, y sus respectivos recién nacidos vivos reportados.

#### 5.2. Criterios de Inclusión
1. Registros con información completa sobre residencia geográfica (departamento, estrato rural/urbano).
2. Registro de edad materna al momento de la gestación.
3. Información reportada sobre controles prenatales (número y momento de inicio).
4. Desenlace perinatal o neonatal reportado en el módulo de salud materno-infantil.

#### 5.3. Criterios de Exclusión
1. Registros duplicados o con incongruencias biológicas severas (edad materna < 10 o > 55 años, controles prenatales > 40).
2. Registros con ausencia de más del 50% de variables predictoras clave.

---

### SECCIÓN 6: CÁLCULO DEL TAMAÑO MUESTRAL (MÉTODO RILEY ET AL.)

Para evitar el sobreajuste (*overfitting*) y garantizar la precisión de estimación de parámetros en modelos de predicción clínica multivariable con desenlace binario, se aplicó la metodología formal de **Riley et al. (2019, 2020)** implementada a través de los tres criterios fundamentales:

1. **Criterio 1: Estimación precisa de la tasa o proporción global del evento ($S_{overall}$):**
   $$n_1 = \left(\frac{1.96}{0.05}\right)^2 \cdot \phi \cdot (1 - \phi)$$
   Para una prevalencia esperada del evento compuesto de vulnerabilidad $\phi \approx 0.18$ y un margen de error $\le 0.01$:
   $$n_1 \approx \frac{1.96^2 \cdot 0.18 \cdot 0.82}{0.01^2} \approx 5,671 \text{ registros}$$

2. **Criterio 2: Minimización del encogimiento medio (*mean shrinkage*) para garantizar $\text{Shrinkage} \ge 0.90$ con $p = 25$ parámetros predictores:**
   $$n_2 = \frac{p}{(S - 1) \cdot \ln(1 - R^2_{CS\_adj})}$$
   Con un $R^2$ de Cox-Snell anticipado conservador de 0.15 y factor de contracción $S = 0.90$, se requieren al menos $14,200$ sujetos.

3. **Criterio 3: Precisión en la estimación del riesgo absoluto esperado individual:**
   Asegurando un error absoluto medio $< 0.02$ entre el riesgo predicho y observado.

**Tamaño muestral seleccionado:** Se establece una cohorte analítica de **$N \ge 50,000$ registros** de díadas madre-hijo (lo que supera holgadamente el mínimo de Riley et al. de 14,200 y asegura $> 8,000$ eventos positivos, superando con creces la regla clásica de 10-20 eventos por variable - EPV).

---

### SECCIÓN 7: FUENTES DE INFORMACIÓN Y DATASETS

| Dataset | Cobertura | Tipo de Acceso | Rol en el Estudio |
| :--- | :--- | :--- | :--- |
| **ENDES (INEI Perú)** | Nacional, departamental, urbano/rural | Datos Abiertos Perú / INEI | Fuente primaria de microdatos individuales (madre, controles, recién nacido) |
| **DHS Program** | Encuestas demográficas estandarizadas | Plataforma DHS | Validación cruzada y armonización de codificación internacional |
| **WHO Global Health Observatory** | Indicadores agregados país | API / Portal OMS | **Contextualización macroestructural externa** (tasas nacionales de mortalidad materna, cobertura médica agregada). *Regla ética y metodológica: nunca se fusiona directamente a nivel de fila individual.* |

---

### SECCIÓN 8: DICCIONARIO DE VARIABLES Y DETERMINANTES SOCIALES

El conjunto analítico comprende cuatro dominios fundamentales:

#### Dominio A: Características Maternas y Biológicas
- `edad_materna`: Edad en años cumplidos (15-49).
- `anemia_gestacional`: Estado de hemoglobina ajustada por altitud (0: Normal, 1: Leve, 2: Moderada/Severa).
- `paridad`: Número total de partos previos (0: Primípara, 1: 1-2, 2: Multípara $\ge 3$).
- `antecedente_cesarea`: Presencia de cesárea previa (0/1).
- `periodo_intergenesico_corto`: < 24 meses desde el parto anterior (0/1).

#### Dominio B: Atención Prenatal y Servicios de Salud
- `controles_prenatales`: Conteo total de consultas de control prenatal.
- `control_prenatal_inadecuado`: Binaria (1 si $< 6$ controles según norma técnica MINSA/OMS, 0 si $\ge 6$).
- `inicio_prenatal_tardio`: Inicio posterior a la semana 14 de gestación (0/1).
- `distancia_establecimiento_min`: Tiempo estimado de traslado en minutos al establecimiento FONP/FONE más próximo.
- `tipo_seguro`: Cobertura (SIS, EsSalud, Privado, Sin seguro).

#### Dominio C: Determinantes Sociales y Estructurales
- `area_residencia`: 0 = Urbana, 1 = Rural.
- `quintil_riqueza`: 1 (Más pobre) a 5 (Más rico) calculado por índice de activos.
- `nivel_educativo`: 0 (Sin educación / Primaria incompleta), 1 (Primaria completa), 2 (Secundaria), 3 (Superior).
- `lengua_materna`: 0 = Castellano, 1 = Quechua / Aimara / Lengua originaria amazónica.
- `vivienda_servicios_basicos`: Indicador compuesto de agua potable y saneamiento dentro de la vivienda (0/1).

#### Dominio D: Contexto Territorial y Geográfico
- `region_natural`: Costa, Sierra, Selva, Lima Metropolitana.
- `altitud_msnm`: Altitud geográfica en metros sobre el nivel del mar.
- `departamento`: 25 regiones políticas del Perú.

---

### SECCIÓN 9: DESENLACES ENDES DISPONIBLES VS. NO DISPONIBLES

> [!IMPORTANT]
> Rigor epistemológico y ontológico: En encuestas transversales poblacionales como ENDES **no es lícito asumir falsos desenlaces clínicos intrahospitalarios de alta resolución** (tales como ruptura uterina en quirófano o hemorragia postparto en mililitros exactos) que no existen en el cuestionario oficial.

| Desenlace | Estado en ENDES | Justificación Metodológica en MaternoAI |
| :--- | :---: | :--- |
| **Bajo peso al nacer (< 2,500g)** | **Disponible** | Reportado en tarjeta de vacunación/parto o testimonio materno validado. Variable objetivo observable directa. |
| **Prematurez / Parto pretérmino (< 37 sem)** | **Disponible** | Reportado por duración de gestación en meses/semanas. Variable de desenlace observable. |
| **Controles prenatales insuficientes (< 6 CPN)** | **Disponible** | Medido cuantitativamente en módulo de salud materna. Marcador clave de brecha en atención. |
| **Riesgo Materno-Neonatal Compuesto (Vulnerabilidad)** | **Disponible** | Criterio compuesto validado: presencia de al menos uno de: bajo peso al nacer, prematurez reportada, o morbilidad neonatal temprana con atención prenatal crítica (<4 CPN). |
| *Complicaciones quirúrgicas obstétricas agudas* | *No disponible* | No medido directamente en encuestas comunitarias; etiquetado explícitamente en el sistema como indicador no inferible a partir de datos poblacionales puros. |
| *Diagnóstico gasométrico de asfixia intraparto (pH de cordón)* | *No disponible* | Requiere monitorización hospitalaria invasiva; ausente en ENDES. |

---

### SECCIÓN 10: PREPARACIÓN DE DATOS Y TRATAMIENTO DE FALTANTES

1. **Codificación:** Normalización con codificación ordinal para variables jerárquicas (educación, quintil) y *One-Hot Encoding* para variables nominales no ordenadas (región natural, seguro).
2. **Valores Faltantes:** 
   - MCAR/MAR: Imputación mediante k-Nearest Neighbors (`KNNImputer`, $k=5$) y Mediana/Moda condicionada por estrato geográfico.
   - Preservación de banderas de valores imputados para auditoría algorítmica.
3. **Escalamiento:** Transformación robusta (`RobustScaler`) para variables numéricas continuas con asimetría (tiempo de traslado, altitud).

---

### SECCIÓN 11: ARQUITECTURA DE MODELOS (M1 A M5)

```mermaid
graph TD
    subgraph Modelos Individuales
        M1["M1: Logistic Regression<br/>(L2 Regularizada, C calibrado)"]
        M2["M2: Random Forest<br/>(300 árboles, max_depth ajustado)"]
        M3["M3: XGBoost<br/>(Tasa de aprendizaje 0.05, early stopping)"]
    end
    subgraph Modelos Híbridos
        M4["M4: Stacking Ensemble<br/>(Base: M1+M2+M3, Meta-Learner: LogReg)"]
        M5["M5: Bayesian Net + GradBoost<br/>(Prior Causal DAG + Residual Boosting)"]
    end
    Input["Características Preprocesadas"] --> M1 & M2 & M3 & M5
    M1 & M2 & M3 --> M4
```

1. **M1 (Logistic Regression):** Regularización Ridge/Lasso calibrada, base de comparación e interpretabilidad mediante Odds Ratios ajustados.
2. **M2 (Random Forest Classifier):** Ensamble de 300 árboles de decisión con subsampleo y criterio de entropía para detectar interacciones no lineales.
3. **M3 (XGBoost Classifier):** Algoritmo de gradient boosting con optimización de regularizaciones $\alpha$ (L1) y $\lambda$ (L2) para mitigar sobreajuste en datos desbalanceados.
4. **M4 (Stacking Ensemble Híbrido):** Arquitectura multinivel en la que M1, M2 y M3 generan probabilidades fuera de muestra (*out-of-fold predictions*) que alimentan un meta-clasificador logístico regularizado con restricciones no negativas en pesos.
5. **M5 (Bayesian Network + Gradient Boosting Híbrido):** Modelo probabilístico híbrido:
   - Capa A: Red Bayesiana (DAG estructurado sobre determinantes sociales: ruralidad $\to$ quintil $\to$ acceso a CPN $\to$ riesgo).
   - Capa B: Gradient Boosting que toma las probabilidades a posteriori del DAG bayesiano como feature generativo suplementario para capturar residuales no explicados por el grafo probabilístico.

---

### SECCIÓN 12: ESTRATEGIA DE VALIDACIÓN

- **Partición estratificada por conglomerados:** Para evitar fugas de información geográfica, la partición (70% entrenamiento, 15% validación interna, 15% prueba independiente) se realiza agrupando por conglomerados de muestreo o estratificación regional.
- **Validación cruzada:** 5-Fold Stratified Group K-Fold sobre el subconjunto de entrenamiento para el ajuste de hiperparámetros.

---

### SECCIÓN 13: MÉTRICAS DE RENDIMIENTO CLÍNICO Y EVALUACIÓN

- **Discriminación:** Área bajo la curva ROC (ROC-AUC) y Área bajo la curva Precision-Recall (PR-AUC) fundamental en escenarios con prevalencia desbalanceada ($\le 20\%$).
- **Precisión diagnóstica:** Sensibilidad (Recall), Especificidad, F1-Score y Balanced Accuracy en umbral óptimo de Youden.
- **Calibración:** Brier Score (cuantificación del error cuadrático medio de las probabilidades) y gráfico de calibración (*calibration curves* en deciles de riesgo predicho).
- **Curva de Decisión Clínica (DCA - Decision Curve Analysis):**
  $$\text{Net Benefit} = \frac{\text{Verdaderos Positivos}}{N} - \frac{\text{Falsos Positivos}}{N} \cdot \left(\frac{p_t}{1 - p_t}\right)$$
  Evaluando el beneficio neto clínico en comparación con las estrategias de "tratar a todas" o "no tratar a ninguna".

---

### SECCIÓN 14: PRUEBAS DE HIPÓTESIS Y COMPARACIÓN ESTADÍSTICA

- **Prueba de DeLong:** Para comparar diferencias pareadas no paramétricas entre las curvas ROC de M1-M5 sobre el conjunto de test.
- **Prueba de McNemar:** Para comparar concordancia de errores de clasificación entre pares de modelos en matrices de confusión $2\times2$.
- **Prueba de Wilcoxon:** Para contrastar distribuciones de errores cuadráticos de probabilidad.
- **Bootstrap no paramétrico:** 1,000 réplicas bootstrap para computar intervalos de confianza al 95% de todas las métricas evaluadas.

---

### SECCIÓN 15: EQUIDAD ALGORÍTMICA (FAIRNESS) Y ANÁLISIS TERRITORIAL

Evaluación formal de paridad estadística (*Statistical Parity*) e igualdad de oportunidades (*Equal Opportunity*):
- Ratio de tasa de verdaderos positivos (TPR) entre área rural y urbana:
  $$\text{Disparity Ratio} = \frac{\text{TPR}_{\text{Rural}}}{\text{TPR}_{\text{Urbana}}}$$
- Desglose de error de calibración y F1 por macro-región (Costa, Sierra, Selva) y quintil socioeconómico.

---

### SECCIÓN 16: INTELIGENCIA ARTIFICIAL EXPLICABLE (XAI)

- **SHAP Global:** Importancia media de características absolutas ($|\text{SHAP}|$) y *beeswarm plots* que revelan la direccionalidad del impacto de cada variable.
- **SHAP Local:** Explicación individualizada para cada caso clínico (*waterfall plot* / *force plot*) indicando qué determinantes aumentan o disminuyen el riesgo específico de la gestante.

---

### SECCIÓN 17: CONSIDERACIONES ÉTICAS, GOBERNANZA Y TRIPOD+AI

- **Anonimización completa:** Los identificadores personales son irreversiblemente eliminados mediante hashes SHA-256 según normativas de protección de datos personales (Ley N° 29733 de Perú y RGPD).
- **No discriminación algorítmica:** El modelo no debe utilizarse como filtro excluyente de atención médica, sino como herramienta de priorización positiva de recursos y visitas domiciliarias.
- **Cumplimiento de la lista de verificación TRIPOD+AI:** Se implementa el checklist de 27 ítems en el módulo de reportes del sistema.

---

### SECCIÓN 18: CRONOGRAMA DE EJECUCIÓN Y REFERENCIAS (VANCOUVER)

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    title Cronograma de Implementación MaternoAI
    section Fase 0: Protocolo
    Alineamiento metodológico TRIPOD+AI       :done, p0, 2026-11-01, 3d
    section Fase 1: Datos y ETL
    Carga ENDES y Generación Sintética        :done, p1, 2026-11-04, 2d
    section Fase 2: Modelado ML
    Entrenamiento y Benchmarking M1-M5       :active, p2, 2026-11-06, 2d
    section Fase 3: Persistencia DB
    Esquema PostgreSQL y Migraciones         :p3, 2026-11-08, 1d
    section Fase 4: Despliegue Streamlit
    Interfaz Clínica de 8 Módulos             :p4, 2026-11-09, 1d
    section Fase 5: QA y Testing
    Pruebas Unitarias y Smoke Testing         :p5, 2026-11-10, 1d
```

#### Referencias Bibliográficas (Estilo Vancouver)
1. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use machine learning or artificial intelligence. *BMJ*. 2024;385:e078378.
2. Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for developing a clinical prediction model. *BMJ*. 2020;368:m441.
3. Instituto Nacional de Estadística e Informática (INEI). Encuesta Demográfica y de Salud Familiar - ENDES 2022-2023. Lima: INEI; 2023.
4. World Health Organization. Trends in maternal mortality 2000 to 2020: estimates by WHO, UNICEF, UNFPA, World Bank Group and UNDESA/Population Division. Geneva: WHO; 2023.
5. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. *Adv Neural Inf Process Syst*. 2017;30:4765-4774.
6. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. *Med Decis Making*. 2006;26(6):565-574.
7. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves: a nonparametric approach. *Biometrics*. 1988;44(3):837-845.
