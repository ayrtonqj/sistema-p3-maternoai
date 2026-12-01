"""
Generador de reportes en PDF formal mediante ReportLab para MaternoAI.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from maternoai.config import REPORTS_DIR


def export_to_pdf(
    metrics_df: pd.DataFrame,
    summary_text: str = "Resumen de Rendimiento de Modelos Híbridos MaternoAI (INV-03)",
    output_path: Path | None = None
) -> Path:
    """
    Genera un informe clínico y epidemiológico en formato PDF.
    """
    if output_path is None:
        output_path = REPORTS_DIR / "informe_cientifico_maternoai.pdf"

    doc = SimpleDocTemplate(str(output_path), pagesize=letter, rightMargin=36, leftMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=18,
        leading=22,
        textColor=colors.HexColor("#1E3A8A"),
        spaceAfter=12
    )

    h2_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=colors.HexColor("#0F766E"),
        spaceBefore=14,
        spaceAfter=8
    )

    body_style = styles["Normal"]

    story = []

    # Título y encabezado
    story.append(Paragraph("INFORME CIENTÍFICO Y CLÍNICO — MATERNOAI (INV-03)", title_style))
    story.append(Paragraph("<b>Proyecto:</b> Modelo híbrido explicable para identificar factores asociados al riesgo materno-neonatal", body_style))
    story.append(Paragraph("<b>Directriz de Reporte:</b> TRIPOD+AI (Transparent Reporting of AI Prediction Models)", body_style))
    story.append(Spacer(1, 14))

    # Resumen
    story.append(Paragraph("1. Resumen Metodológico", h2_style))
    story.append(Paragraph(summary_text, body_style))
    story.append(Spacer(1, 10))

    # Tabla de métricas
    story.append(Paragraph("2. Tabla Comparativa de Modelos (M1 a M5)", h2_style))

    # Convertir métricas a lista para Table de ReportLab
    cols = ["Modelo", "Tipo", "ROC-AUC", "PR-AUC", "Sensib.", "Especif.", "F1", "Brier"]
    table_data = [cols]

    for _, row in metrics_df.iterrows():
        table_data.append([
            str(row.get("codigo", row.get("Modelo", ""))),
            str(row.get("tipo", row.get("Tipo", "")))[:10],
            f"{float(row.get('roc_auc', 0)):.4f}",
            f"{float(row.get('pr_auc', 0)):.4f}",
            f"{float(row.get('sensibilidad', 0)):.4f}",
            f"{float(row.get('especificidad', 0)):.4f}",
            f"{float(row.get('f1_score', 0)):.4f}",
            f"{float(row.get('brier_score', 0)):.4f}",
        ])

    pdf_table = Table(table_data, colWidths=[55, 65, 60, 60, 60, 60, 55, 55])
    pdf_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
    ]))
    story.append(pdf_table)
    story.append(Spacer(1, 14))

    # Notas éticas y conclusiones
    story.append(Paragraph("3. Consideraciones Éticas y Gobernanza", h2_style))
    story.append(Paragraph("• Todos los registros han sido anonimizados irreversibles conforme a la Ley N° 29733.<br/>"
                           "• Los indicadores agregados de la OMS se utilizan exclusivamente como marco de contexto macro y no como datos a nivel de paciente.<br/>"
                           "• El sistema prioriza la equidad en salud para comunidades rurales y andino-amazónicas.", body_style))

    doc.build(story)
    return output_path
