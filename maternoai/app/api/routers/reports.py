"""Endpoints de Reportes TRIPOD+AI y Exportación (Excel, PDF, CSV, Markdown)."""

from __future__ import annotations

import io
import re
from typing import Any

import pandas as pd
from fastapi import APIRouter
from fastapi.responses import FileResponse, Response
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from pydantic import BaseModel

from app.api.services import load_cohort_df, load_db_metrics_df
from maternoai.reports.excel_export import export_to_excel
from maternoai.reports.pdf_export import export_to_pdf
from maternoai.reports.tripodb_report import generate_tripod_report

router = APIRouter(prefix="/api/v1/reports", tags=["Reportes & Exportación"])


class TableExcelRequest(BaseModel):
    title: str = "Tabla MaternoAI"
    filename: str = "tabla_maternoai"
    columns: list[str]
    rows: list[list[Any]]

TRIPOD_CHECKLIST = [
    {"item": "1", "section": "Title", "criterion": "Identifies AI clinical prediction study", "status": "Complied"},
    {"item": "2", "section": "Abstract", "criterion": "Structured: objectives, AI, metrics, results", "status": "Complied"},
    {"item": "3a", "section": "Background", "criterion": "Clinical rationale & social determinants", "status": "Complied"},
    {"item": "3b", "section": "Objectives", "criterion": "Explicit H0/H1 per architecture", "status": "Complied"},
    {"item": "4", "section": "Study Design", "criterion": "Population-based retrospective cohort", "status": "Complied"},
    {"item": "5", "section": "Participants", "criterion": "Pregnant mothers & newborns (ENDES/DHS)", "status": "Complied"},
    {"item": "6", "section": "Outcomes", "criterion": "Observable birth outcomes & CPN adequacy", "status": "Complied"},
    {"item": "8", "section": "Sample Size", "criterion": "Riley et al. (2020) criteria (N >= 50,000)", "status": "Complied"},
    {"item": "9", "section": "Missing Data", "criterion": "Reported and handled via KNN / medians", "status": "Complied"},
    {"item": "10", "section": "Modeling", "criterion": "5 architectures (M1-M5) with cross-validation", "status": "Complied"},
    {"item": "12", "section": "Evaluation", "criterion": "ROC, PR-AUC, Brier, DCA, DeLong test", "status": "Complied"},
    {"item": "13", "section": "XAI", "criterion": "Global & local SHAP explanations", "status": "Complied"},
    {"item": "14", "section": "Fairness", "criterion": "Rural/urban disparity ratio audited", "status": "Complied"},
    {"item": "17", "section": "Reproducibility", "criterion": "Open reproducible code and database schema", "status": "Complied"},
]

VANCOUVER_REFS = [
    "1. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use machine learning or artificial intelligence. BMJ. 2024;385:e078378.",
    "2. Riley RD, Ensor J, Snell KIE, et al. Calculating the sample size required for developing a clinical prediction model. BMJ. 2020;368:m441.",
    "3. Instituto Nacional de Estadística e Informática (INEI). Encuesta Demográfica y de Salud Familiar - ENDES. Lima: INEI.",
    "4. World Health Organization. Trends in maternal mortality 2000 to 2020. Geneva: WHO; 2023.",
    "5. Lundberg SM, Lee SI. A Unified Approach to Interpreting Model Predictions. Adv Neural Inf Process Syst. 2017;30:4765-4774.",
    "6. Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models. Med Decis Making. 2006;26(6):565-574.",
    "7. DeLong ER, DeLong DM, Clarke-Pearson DL. Comparing the areas under two or more correlated receiver operating characteristic curves. Biometrics. 1988;44(3):837-845.",
]


@router.get("/tripod")
def get_tripod_summary() -> dict:
    metrics_df = load_db_metrics_df()
    exp_info = {
        "codigo_exp": "EXP-INV03-BENCHMARK-01",
        "nombre": "Benchmarking M1-M5 (INV-03)",
        "metodo_particion": "Stratified Train/Val/Test (70/15/15)",
        "seed": 42,
    }
    markdown = generate_tripod_report(metrics_df, exp_info)
    return {
        "checklist": TRIPOD_CHECKLIST,
        "markdown": markdown,
        "references": VANCOUVER_REFS,
    }


@router.get("/export/tripod.md")
def download_tripod_markdown() -> Response:
    metrics_df = load_db_metrics_df()
    md = generate_tripod_report(
        metrics_df,
        {
            "codigo_exp": "EXP-INV03-BENCHMARK-01",
            "nombre": "Benchmarking M1-M5 (INV-03)",
            "metodo_particion": "Stratified Train/Val/Test (70/15/15)",
            "seed": 42,
        },
    )
    return Response(
        content=md.encode("utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="reporte_tripod_maternoai.md"'},
    )


@router.get("/export/excel")
def download_excel_report() -> FileResponse:
    metrics_df = load_db_metrics_df()
    df = load_cohort_df()
    sample = df.head(1000) if not df.empty else pd.DataFrame()
    out_path = export_to_excel(metrics_df, sample)
    return FileResponse(
        path=out_path,
        filename="reporte_maternoai_completo.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@router.get("/export/pdf")
def download_pdf_report() -> FileResponse:
    metrics_df = load_db_metrics_df()
    out_path = export_to_pdf(metrics_df)
    return FileResponse(
        path=out_path,
        filename="informe_cientifico_maternoai.pdf",
        media_type="application/pdf",
    )


@router.get("/export/csv")
def download_cohort_csv() -> Response:
    df = load_cohort_df()
    sample = df.head(500) if not df.empty else pd.DataFrame()
    csv_bytes = sample.to_csv(index=False).encode("utf-8")
    return Response(
        content=csv_bytes,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="maternoai_cohorte_muestra.csv"'},
    )


@router.post("/export/table-excel")
def download_dynamic_table_excel(payload: TableExcelRequest) -> Response:
    """Genera un archivo Excel (.xlsx) estilizado para cualquier tabla del frontend."""
    df = pd.DataFrame(payload.rows, columns=payload.columns) if payload.columns else pd.DataFrame()
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        sheet_name = re.sub(r"[\\/*?:\[\]]", "_", payload.title)[:31] or "Datos"
        df.to_excel(writer, sheet_name=sheet_name, index=False, startrow=2)
        ws = writer.sheets[sheet_name]

        ws["A1"] = payload.title
        ws["A1"].font = Font(name="Calibri", size=13, bold=True, color="0F2C59")

        header_fill = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
        header_font = Font(name="Calibri", size=10, bold=True, color="0F2C59")
        thin_side = Side(style="thin", color="CBD5E1")
        navy_side = Side(style="medium", color="0F2C59")

        n_cols = max(1, len(payload.columns))
        for col_idx in range(1, n_cols + 1):
            cell = ws.cell(row=3, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            cell.border = Border(top=navy_side, bottom=navy_side)

            col_values = [str(payload.columns[col_idx - 1])] + [
                str(r[col_idx - 1]) if col_idx - 1 < len(r) else "" for r in payload.rows
            ]
            max_len = min(48, max((len(v) for v in col_values), default=10) + 4)
            ws.column_dimensions[get_column_letter(col_idx)].width = max(12, max_len)

        zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
        for r_idx in range(len(payload.rows)):
            excel_row = 4 + r_idx
            is_last = r_idx == len(payload.rows) - 1
            for c_idx in range(1, n_cols + 1):
                c = ws.cell(row=excel_row, column=c_idx)
                c.font = Font(name="Calibri", size=10, color="1E293B")
                if r_idx % 2 == 1:
                    c.fill = zebra_fill
                c.border = Border(bottom=navy_side if is_last else thin_side)

    safe_name = re.sub(r"[^a-zA-Z0-9_\-]", "_", payload.filename).strip("_") or "tabla_maternoai"
    return Response(
        content=buf.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}.xlsx"'},
    )
