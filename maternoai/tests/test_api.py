"""Pruebas de integración para el backend FastAPI de MaternoAI."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

MATERNOAI_ROOT = Path(__file__).resolve().parent.parent
if str(MATERNOAI_ROOT) not in sys.path:
    sys.path.insert(0, str(MATERNOAI_ROOT))
if str(MATERNOAI_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(MATERNOAI_ROOT / "src"))

from app.api.main import app  # noqa: E402

client = TestClient(app)


def test_health_and_overview() -> None:
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["service"] == "maternoai-fastapi"

    ov = client.get("/api/v1/overview")
    assert ov.status_code == 200
    assert "total_mothers" in ov.json()
    assert "available_models" in ov.json()


def test_dashboard_cpn_and_territorial() -> None:
    dash = client.get("/api/v1/dashboard?regions=Costa&regions=Sierra&areas=Urbana&areas=Rural")
    assert dash.status_code == 200
    data = dash.json()
    assert "kpis" in data
    assert "wealth_risk" in data
    assert len(data["who_trends"]) > 0

    cpn = client.get("/api/v1/cpn")
    assert cpn.status_code == 200
    assert "avg_checks" in cpn.json()

    terr = client.get("/api/v1/territorial?model_code=M4")
    assert terr.status_code == 200
    assert "departmental_summary" in terr.json()


def test_predict_and_models_comparison() -> None:
    avail = client.get("/api/v1/predict/models")
    assert avail.status_code == 200

    pred = client.post("/api/v1/predict", json={
        "model_code": "M4",
        "edad_materna": 22,
        "area_residencia": "Rural",
        "region_natural": "Sierra",
        "altitud_msnm": 3200,
        "quintil_riqueza": 1,
        "educacion_num": 1,
        "lengua_originaria": 1,
        "tipo_seguro": "SIS",
        "paridad_previa": 2,
        "periodo_intergenesico_meses": 14,
        "antecedente_cesarea": 0,
        "anemia_gestacional": 2,
        "numero_controles_total": 3,
        "semana_primer_control": 20,
        "distancia_minutos": 90,
        "vivienda_servicios_basicos": 0,
    })
    assert pred.status_code == 200
    pbody = pred.json()
    assert 0.0 <= pbody["probability"] <= 1.0
    assert pbody["risk_level"] in {"low", "moderate", "high"}
    assert len(pbody["identified_factors"]) >= 3

    comp = client.get("/api/v1/models/comparison")
    assert comp.status_code == 200
    assert "metrics" in comp.json()


def test_xai_and_training_metadata_and_reports() -> None:
    x_glob = client.get("/api/v1/xai/global?model_code=M3")
    assert x_glob.status_code in {200, 404}
    if x_glob.status_code == 200:
        assert len(x_glob.json()["features"]) > 0

        x_loc = client.post("/api/v1/xai/local", json={"model_code": "M3"})
        assert x_loc.status_code == 200
        assert len(x_loc.json()["contributions"]) > 0

    exps = client.get("/api/v1/training/experiments")
    assert exps.status_code == 200
    assert "experiments" in exps.json()

    not_found_job = client.get("/api/v1/training/jobs/JOB-NONEXISTENT")
    assert not_found_job.status_code == 404

    tripod = client.get("/api/v1/reports/tripod")
    assert tripod.status_code == 200
    assert len(tripod.json()["checklist"]) > 0

    md_dl = client.get("/api/v1/reports/export/tripod.md")
    assert md_dl.status_code == 200
    assert "TRIPOD+AI" in md_dl.text

    csv_dl = client.get("/api/v1/reports/export/csv")
    assert csv_dl.status_code == 200

    xlsx_dl = client.post(
        "/api/v1/reports/export/table-excel",
        json={
            "title": "Prueba Exportación",
            "filename": "prueba_tabla",
            "columns": ["Modelo", "ROC-AUC"],
            "rows": [["M4", 0.8512], ["M5", 0.8490]],
        },
    )
    assert xlsx_dl.status_code == 200
    assert xlsx_dl.content[:2] == b"PK"
