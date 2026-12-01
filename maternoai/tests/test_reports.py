import pandas as pd

from maternoai.reports.excel_export import export_to_excel
from maternoai.reports.pdf_export import export_to_pdf
from maternoai.reports.tripodb_report import generate_tripod_report


def test_tripod_report_generation():
    metrics_df = pd.DataFrame({
        "codigo": ["M1", "M4"],
        "tipo": ["Individual", "Híbrido"],
        "roc_auc": [0.69, 0.70],
        "pr_auc": [0.38, 0.39]
    })
    exp_info = {"codigo_exp": "EXP-TEST-01", "nombre": "Prueba Unitaria"}
    md = generate_tripod_report(metrics_df, exp_info)
    assert "TRIPOD+AI" in md
    assert "EXP-TEST-01" in md


def test_excel_and_pdf_export(tmp_path):
    metrics_df = pd.DataFrame({
        "codigo": ["M1"],
        "tipo": ["Individual"],
        "roc_auc": [0.70],
        "pr_auc": [0.39],
        "sensibilidad": [0.65],
        "especificidad": [0.68],
        "f1_score": [0.43],
        "brier_score": [0.20],
    })
    cohort = pd.DataFrame({"id": [1, 2], "val": [10, 20]})

    excel_file = tmp_path / "test.xlsx"
    res_excel = export_to_excel(metrics_df, cohort, output_path=excel_file)
    assert res_excel.exists()

    pdf_file = tmp_path / "test.pdf"
    res_pdf = export_to_pdf(metrics_df, output_path=pdf_file)
    assert res_pdf.exists()
