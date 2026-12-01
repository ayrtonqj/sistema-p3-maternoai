# DICCIONARIO DE VARIABLES Y METADATOS — MATERNOAI (INV-03)

Este documento describe la totalidad de variables procesadas en la plataforma MaternoAI, detallando su código, tipo de dato, dominio, rango admisible, fuente oficial (ENDES / DHS / Contexto OMS) y condición de disponibilidad real vs. simulación sintética protocolizada.

---

## 1. TABLA MAESTRA DE VARIABLES

| Variable | Nombre Técnico | Tipo | Rango / Valores | Origen / Módulo ENDES | Disponibilidad Real | Descripción |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `id_madre` | ID Madre | String / UUID | Hash alfanumérico | REC0111 / Anonimizado | Real | Identificador único seudoanonimizado de la mujer gestante |
| `edad_materna` | Edad Materna | Entero | 15 a 49 años | V012 (REC0111) | Real | Edad cronológica cumplida en años al momento de la entrevista/parto |
| `area_residencia` | Área de Residencia | Categórica (0/1) | 0: Urbana, 1: Rural | V025 (REC0111) | Real | Clasificación censal geográfica según INEI |
| `departamento` | Departamento | Texto | 25 departamentos | UBIGEO (REC0111) | Real | Departamento de residencia habitual |
| `region_natural` | Región Natural | Categórica | Costa, Sierra, Selva, Lima | V024 / Cartografía INEI | Real | Macro-región geográfica y climática |
| `altitud_msnm` | Altitud | Numérico | 0 a 4,800 msnm | V040 / Cartografía | Real | Altitud sobre el nivel del mar de la comunidad/centro poblado |
| `quintil_riqueza` | Quintil de Riqueza | Ordinal (1-5) | 1: Muy Pobre .. 5: Muy Rico | V190 (RECH1) | Real | Índice de bienestar económico basado en activos del hogar |
| `nivel_educativo` | Nivel Educativo | Ordinal (0-3) | 0: Ninguno, 1: Primaria, 2: Secundaria, 3: Superior | V106 (REC0111) | Real | Máximo nivel educativo formal alcanzado |
| `lengua_materna` | Lengua Materna | Categórica (0/1) | 0: Castellano, 1: Originaria (Quechua/Aymara/Amazónica) | V131 (REC0111) | Real | Lengua materna aprendida en la infancia |
| `tipo_seguro` | Tipo de Seguro | Categórica | SIS, EsSalud, Privado, Ninguno | V481 (REC41) | Real | Cobertura de aseguramiento en salud |
| `paridad` | Paridad Previa | Entero | 0 a 12 partos | V201 (REC21) | Real | Número total de hijos nacidos vivos previos |
| `periodo_intergenesico` | Periodo Intergenésico | Numérico | Meses (o 0 si primípara) | B11 (REC21) | Real | Intervalo en meses desde el nacimiento previo |
| `periodo_intergenesico_corto` | P. Intergenésico Corto | Binario (0/1) | 0: No, 1: Sí (< 24 meses) | Derivada de B11 | Real | Factor de riesgo biológico materno |
| `antecedente_cesarea` | Antecedente Cesárea | Binario (0/1) | 0: No, 1: Sí | V228 (REC21) | Real | Antecedente quirúrgico obstétrico reportado |
| `anemia_gestacional` | Anemia Gestacional | Ordinal (0-2) | 0: Normal, 1: Leve, 2: Moderada/Grave | V457 / Ajustado altitud | Real | Concentración de hemoglobina ajustada por altitud |
| `controles_prenatales` | Conteo de Controles (CPN) | Entero | 0 a 25 | M14 (REC41) | Real | Número de controles prenatales realizados por personal calificado |
| `control_prenatal_inadecuado`| CPN Inadecuado | Binario (0/1) | 0: Adecuado ($\ge 6$), 1: Inadecuado ($< 6$) | Derivada de M14 | Real | Criterio técnico MINSA/OMS de atención prenatal mínima |
| `inicio_prenatal_tardio` | Inicio CPN Tardío | Binario (0/1) | 0: Oportuno ($\le 14$ sem), 1: Tardío ($> 14$ sem) | M13 (REC41) | Real | Inicio del primer control después del primer trimestre |
| `distancia_establecimiento_min`| Distancia al FONP/FONE | Numérico | 5 a 360 minutos | V467D / Censo Sanitario | Real/Sintética | Tiempo de traslado estimado al centro asistencial resolutivo |
| `vivienda_servicios_basicos` | Acceso a Servicios | Binario (0/1) | 0: Déficit, 1: Completo (Agua+Desagüe) | V113, V116 (RECH0) | Real | Disponibilidad de saneamiento básico en la vivienda |
| `bajo_peso_nacer` | Bajo Peso al Nacer | Binario (0/1) | 0: Normal ($\ge 2500$g), 1: Bajo ($< 2500$g) | M19 / Cartilla parto | Real | Peso neonatal reportado al nacimiento |
| `parto_pretermino` | Parto Pretérmino | Binario (0/1) | 0: A término, 1: Pretérmino ($< 37$ sem) | M15 / Estimación gestacional | Real | Duración gestacional inferior a 37 semanas |
| `riesgo_vulnerabilidad_compuesto`| Desenlace Compuesto | Binario (0/1) | 0: No vulnerable, 1: Vulnerable | Variable Objetivo Principal | Derivada | Condición compuesta: bajo peso O prematurez O déficit crítico de atención |

---

## 2. DISTINCIÓN ONTOLÓGICA DE VARIABLES NO DISPONIBLES EN ENDES

Para preservar la integridad ética y científica del estudio:
1. Las variables clínicas intrahospitalarias avanzadas (p. ej., valor numérico de gases en sangre de cordón umbilical, mililitros exactos de sangrado intraoperatorio, tiempo de pinzamiento de cordón) **NO forman parte del espacio de características del modelo de entrenamiento poblacional**, por no estar registradas en la encuesta ENDES.
2. Los datos de la **OMS Global Health Observatory** (tales como la Razón de Mortalidad Materna nacional o la densidad de médicos por 10,000 habitantes) se mantienen exclusivamente en la base analítica agregada para visualizaciones macroestructurales y paneles contextuales en el Dashboard, sin ser imputados falsamente a registros individuales.
