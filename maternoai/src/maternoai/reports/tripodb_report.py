"""
Generador de reporte de cumplimiento metodológico TRIPOD+AI para MaternoAI.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def generate_tripod_report(metrics_df: pd.DataFrame, experiment_info: dict[str, Any]) -> str:
    """
    Produce un reporte estructurado en Markdown con la síntesis de cumplimiento TRIPOD+AI.
    """
    report = []
    report.append("# REPORTE OFICIAL DE CUMPLIMIENTO TRIPOD+AI (INV-03)")
    report.append(f"**Experimento:** {experiment_info.get('codigo_exp', 'EXP-INV03-2026')}")
    report.append(f"**Nombre:** {experiment_info.get('nombre', 'Benchmarking Modelos MaternoAI')}")
    report.append(f"**Método de Validación:** {experiment_info.get('metodo_particion', 'Stratified Group K-Fold')}")
    report.append(f"**Semilla de Reproducibilidad:** {experiment_info.get('seed', 42)}\n")

    report.append("## 1. Resumen de Modelos Evaluados y Rendimiento")
    # Generar tabla Markdown nativa independiente de dependencias externas
    headers = list(metrics_df.columns)
    report.append("| " + " | ".join(str(h) for h in headers) + " |")
    report.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in metrics_df.iterrows():
        report.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    report.append("\n## 2. Declaración de Cumplimiento de Estándares")
    report.append("- **Población y Criterios:** Mujeres gestantes y recién nacidos en Perú (Cohorte calibrada con ENDES 2023).")
    report.append("- **Desenlaces Primarios:** Riesgo Materno-Neonatal Observable (Bajo peso al nacer, prematurez, déficit de controles).")
    report.append("- **Cálculo Muestral:** Método de Riley et al. (2020) con 3 criterios analíticos satisfechos.")
    report.append("- **Explicabilidad:** SHAP global y local integrado en arquitectura.")
    report.append("- **Equidad Algorítmica:** Evaluación de ratio de disparidad rural/urbano e igualdad de oportunidad.")

    return "\n".join(report)
