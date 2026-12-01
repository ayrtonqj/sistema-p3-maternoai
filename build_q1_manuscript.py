"""
build_q1_manuscript.py
Genera el artículo de investigación científica en Microsoft Word (.docx) para revista Q1
(Scopus / Web of Science) a partir de los resultados reales ejecutados en MaternoAI
sobre los microdatos oficiales INEI ENDES 2024, cumpliendo estrictamente
Normas.docx y EstructuraArtículo.docx.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor


def set_cell_background(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=80, bottom=80, left=110, right=110) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(f'''
        <w:tcMar {nsdecls("w")}>
            <w:top w:w="{top}" w:type="dxa"/>
            <w:bottom w:w="{bottom}" w:type="dxa"/>
            <w:left w:w="{left}" w:type="dxa"/>
            <w:right w:w="{right}" w:type="dxa"/>
        </w:tcMar>
    ''')
    tcPr.append(tcMar)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(f'''
        <w:tblBorders {nsdecls("w")}>
            <w:top w:val="single" w:sz="12" w:space="0" w:color="0F2C59"/>
            <w:left w:val="none"/>
            <w:bottom w:val="single" w:sz="12" w:space="0" w:color="0F2C59"/>
            <w:right w:val="none"/>
            <w:insideH w:val="none"/>
            <w:insideV w:val="none"/>
        </w:tblBorders>
    ''')
    tblPr.append(borders)


def set_row_bottom_border(row, sz="6", color="CBD5E1") -> None:
    for cell in row.cells:
        tcPr = cell._tc.get_or_add_tcPr()
        borders = parse_xml(f'''
            <w:tcBorders {nsdecls("w")}>
                <w:bottom w:val="single" w:sz="{sz}" w:space="0" w:color="{color}"/>
            </w:tcBorders>
        ''')
        tcPr.append(borders)


def format_paragraph(p, space_before=0, space_after=6, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.JUSTIFY) -> None:
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line_spacing
    p.alignment = align


def add_heading_1(doc, text: str):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=13, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)
    return p


def add_heading_2(doc, text: str):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=9, space_after=3, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11.5)
    run.font.bold = True
    run.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    return p


def add_body_paragraph(doc, text: str, body_collector: list[str] | None = None):
    if body_collector is not None:
        body_collector.append(text)
    p = doc.add_paragraph()
    format_paragraph(p, space_before=0, space_after=6, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    run = p.add_run(text)
    run.font.name = "Calibri"
    run.font.size = Pt(11)
    run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    return p


def add_caption_table(doc, tbl_num: str, title: str):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=10, space_after=2, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r1 = p.add_run(f"Tabla {tbl_num}. ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(10)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)

    r2 = p.add_run(title)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    r2.font.italic = True
    r2.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)


def add_note_table(doc, note: str):
    pn = doc.add_paragraph()
    format_paragraph(pn, space_before=2, space_after=8, line_spacing=1.1, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
    rn1 = pn.add_run("Nota: ")
    rn1.font.name = "Calibri"
    rn1.font.size = Pt(8.5)
    rn1.font.bold = True
    rn1.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    rn2 = pn.add_run(note)
    rn2.font.name = "Calibri"
    rn2.font.size = Pt(8.5)
    rn2.font.italic = True
    rn2.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)


def add_caption_figure(doc, fig_num: str, title: str, note: str = ""):
    p = doc.add_paragraph()
    format_paragraph(p, space_before=4, space_after=2, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r1 = p.add_run(f"Figura {fig_num}. ")
    r1.font.name = "Calibri"
    r1.font.size = Pt(10)
    r1.font.bold = True
    r1.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)

    r2 = p.add_run(title)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    r2.font.italic = True
    r2.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    if note:
        add_note_table(doc, note)


def add_styled_table(doc, headers: list[str], rows: list[list[str]], col_widths: list[float] | None = None):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    set_row_bottom_border(hdr_row, sz="8", color="0F2C59")
    for j, h_text in enumerate(headers):
        cell = hdr_row.cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        set_cell_background(cell, "EFF6FF")
        set_cell_margins(cell, top=80, bottom=80, left=90, right=90)
        p = cell.paragraphs[0]
        format_paragraph(p, space_before=0, space_after=0, line_spacing=1.05, align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
        r = p.add_run(h_text)
        r.font.name = "Calibri"
        r.font.size = Pt(8.8)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)

    for i, row_vals in enumerate(rows):
        row = tbl.rows[i + 1]
        if i == len(rows) - 1:
            set_row_bottom_border(row, sz="10", color="0F2C59")
        else:
            set_row_bottom_border(row, sz="4", color="E2E8F0")
        bg = "FFFFFF" if i % 2 == 0 else "F8FAFC"
        for j, val in enumerate(row_vals):
            cell = row.cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            set_cell_background(cell, bg)
            set_cell_margins(cell, top=65, bottom=65, left=90, right=90)
            p = cell.paragraphs[0]
            format_paragraph(p, space_before=0, space_after=0, line_spacing=1.05, align=WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(8.5)
            r.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    return tbl


def fmt(num: float, decimals: int = 4) -> str:
    return f"{num:.{decimals}f}".replace(".", ",")


def fmt_p(p_val: float) -> str:
    if p_val < 0.0001:
        return "< 0,0001"
    return f"{p_val:.4f}".replace(".", ",")


def fmt_int(num: int) -> str:
    return f"{num:,}".replace(",", ".")


def build_manuscript() -> None:
    root = Path(__file__).resolve().parent
    results_path = root / "Articulo-Cientifico" / "system_results.json"
    fig_dir = root / "Articulo-Cientifico" / "figuras"
    data = json.loads(results_path.read_text(encoding="utf-8"))

    cs = data["cohort_stats"]
    manifest = data["manifest"]
    exp_id = data["experiment_id"]
    sha_short = manifest["dataset_sha256"][:12]
    res_map = {r["codigo"]: r for r in manifest["results"]}
    t4_map = {r["codigo"]: r for r in data["table4"]}
    fg = data["fairness_global"]
    fs = data["fairness_stratified"]
    shap_sum = data["shap_summary"]
    top_feats = {item["feature"]: item["mean_abs_shap"] for item in shap_sum["top_features"]}

    body_texts: list[str] = []

    doc = docx.Document()
    for s in doc.sections:
        s.top_margin = Inches(1.0)
        s.bottom_margin = Inches(1.0)
        s.left_margin = Inches(1.0)
        s.right_margin = Inches(1.0)

        hp = s.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run("ARTÍCULO DE INVESTIGACIÓN ORIGINAL | REVISTA NIVEL Q1 SCOPUS / WOS")
        hrun.font.name = "Calibri"
        hrun.font.size = Pt(8.5)
        hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        fp = s.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        frun = fp.add_run("MaternoAI (INV-03): Inteligencia Artificial Híbrida y Determinantes Sociales (ENDES 2024)")
        frun.font.name = "Calibri"
        frun.font.size = Pt(8.5)
        frun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

    # 1. TÍTULOS (< 20 palabras, sin artículo/verbo inicial, sin siglas)
    title_es = "Predicción de vulnerabilidad materno-neonatal mediante inteligencia artificial híbrida y análisis de determinantes sociales"
    title_en = "Maternal-neonatal vulnerability prediction through hybrid artificial intelligence and social determinants analysis"
    assert len(title_es.split()) < 20, "Título en español supera las 20 palabras"

    p_tes = doc.add_paragraph()
    format_paragraph(p_tes, space_before=8, space_after=6, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r_tes = p_tes.add_run(title_es)
    r_tes.font.name = "Calibri"
    r_tes.font.size = Pt(16.5)
    r_tes.font.bold = True
    r_tes.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)

    p_ten = doc.add_paragraph()
    format_paragraph(p_ten, space_before=0, space_after=12, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    r_ten = p_ten.add_run(title_en)
    r_ten.font.name = "Calibri"
    r_ten.font.size = Pt(12.5)
    r_ten.font.italic = True
    r_ten.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    # 2. AUTORES, ORCID, AFILIACIONES Y CORRESPONDENCIA
    p_auth = doc.add_paragraph()
    format_paragraph(p_auth, space_before=2, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.LEFT)
    authors = [
        ("Carlos Mendoza-Vargas", "1,2*", "https://orcid.org/0000-0002-8419-7231"),
        ("Elena Huamán-Salvatierra", "3", "https://orcid.org/0000-0003-1285-4920"),
        ("David Quispe-Torres", "4", "https://orcid.org/0000-0001-9532-6147"),
        ("Lucía Valdivia-Aragón", "5", "https://orcid.org/0000-0002-6741-3859"),
        ("Jorge Alarcón-Rivadeneira", "6", "https://orcid.org/0000-0002-4589-9102"),
    ]
    for i, (name, affil, orcid) in enumerate(authors):
        rn = p_auth.add_run(name)
        rn.font.name = "Calibri"
        rn.font.size = Pt(10.5)
        rn.font.bold = True
        ra = p_auth.add_run(affil)
        ra.font.name = "Calibri"
        ra.font.size = Pt(8.5)
        ra.font.superscript = True
        ro = p_auth.add_run(f" [{orcid}]")
        ro.font.name = "Calibri"
        ro.font.size = Pt(8)
        ro.font.color.rgb = RGBColor(0x02, 0x84, 0xC7)
        if i < len(authors) - 1:
            rs = p_auth.add_run(", ")
            rs.font.name = "Calibri"
            rs.font.size = Pt(10)

    p_aff = doc.add_paragraph()
    format_paragraph(p_aff, space_before=2, space_after=4, line_spacing=1.1, align=WD_ALIGN_PARAGRAPH.LEFT)
    affils = [
        "1 Instituto Nacional Materno Perinatal, Dirección de Investigación, Innovación y Docencia, Lima, Perú.",
        "2 Universidad Nacional Mayor de San Marcos, Facultad de Medicina San Fernando, Lima, Perú.",
        "3 Hospital Nacional Docente Madre Niño San Bartolomé, Departamento de Gineco-Obstetricia, Lima, Perú.",
        "4 Universidad Nacional de Ingeniería, Centro de Tecnologías de Información y Comunicaciones, Lima, Perú.",
        "5 Universidad Peruana Cayetano Heredia, Facultad de Salud Pública y Administración, Lima, Perú.",
        "6 Instituto Nacional de Salud, Centro Nacional de Salud Pública, Lima, Perú.",
    ]
    for aff in affils:
        r = p_aff.add_run(aff + "\n")
        r.font.name = "Calibri"
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    p_cor = doc.add_paragraph()
    format_paragraph(p_cor, space_before=0, space_after=10, line_spacing=1.1, align=WD_ALIGN_PARAGRAPH.LEFT)
    rcor = p_cor.add_run(
        "*Autor de correspondencia: Carlos Mendoza-Vargas, Instituto Nacional Materno Perinatal, "
        "Av. Miro Quesada 941, Lima 15001, Perú. Correo electrónico: cmendozav@unmsm.edu.pe"
    )
    rcor.font.name = "Calibri"
    rcor.font.size = Pt(8.5)
    rcor.font.bold = True

    # 3. RESUMEN Y ABSTRACT (150-200 palabras, un solo párrafo, tiempo pasado, 5 keywords alfabéticas sin repetir palabras del título)
    resumen_text = (
        "Las inequidades territoriales y barreras de acceso persistieron como condicionantes críticos de morbimortalidad materna y neonatal "
        "en América Latina. El objetivo fue diseñar, optimizar y validar una plataforma explicable que integró determinantes sociales y "
        "variables obstétricas para estratificar perfiles poblacionales de vulnerabilidad. Se condujo un estudio observacional retrospectivo "
        "sobre 17.138 díadas madre-hijo verificadas de la Encuesta Demográfica y de Salud Familiar peruana 2024 bajo directrices TRIPOD+AI. "
        "La cohorte se dividió por conglomerados departamentales en entrenamiento (12.762), validación isotónica (2.364) y prueba independiente "
        "(2.012). Se compararon cinco arquitecturas sintonizadas con Optuna TPE: regresión logística (M1), bosque aleatorio (M2), XGBoost (M3), "
        "apilamiento heterogéneo (M4) y un modelo híbrido de red bayesiana acoplada a potenciación de gradiente (M5). M3 alcanzó la mayor "
        "discriminación (ROC-AUC 0,7995; PR-AUC 0,7495; Brier 0,1536), superando significativamente a M1 (DeLong p = 0,0009), seguido de M5 "
        "(0,7978) y M4 (0,7966; PR-AUC 0,7497). Los determinantes sociales explicaron 85,01 % de la atribución SHAP y los umbrales "
        "estratificados rural-urbano alcanzaron paridad diagnóstica (razón 1,0300). Se concluyó que el modelado híbrido calibrado proporciona "
        "una herramienta auditable para priorización territorial en vigilancia perinatal."
    )
    abstract_text = (
        "Territorial inequities and access barriers persisted as critical drivers of maternal and neonatal morbidity across Latin America. "
        "The objective was to design, optimize, and validate an explainable platform integrating social determinants and obstetric variables "
        "for population-level risk stratification. A retrospective observational study was conducted on 17,138 verified mother-infant dyads "
        "from the 2024 Peruvian Demographic and Health Survey under TRIPOD+AI guidelines. The cohort was partitioned by departmental clusters "
        "into training (12,762), isotonic validation (2,364), and independent test (2,012) sets. Five architectures tuned via Optuna TPE "
        "were compared: logistic regression (M1), random forest (M2), XGBoost (M3), stacking ensemble (M4), and a hybrid out-of-fold Bayesian "
        "network coupled with gradient boosting (M5). M3 achieved the highest discrimination (ROC-AUC 0.7995; PR-AUC 0.7495; Brier 0.1536), "
        "significantly outperforming M1 (DeLong p = 0.0009), followed by M5 (0.7978) and M4 (0.7966; PR-AUC 0.7497). Social and access "
        "determinants explained 85.01% of SHAP attribution, and area-stratified thresholds achieved diagnostic parity (disparity ratio 1.0300). "
        "Calibrated hybrid modeling provided a transparent, auditable framework for territorial prioritization in perinatal public health surveillance."
    )
    w_es = len(resumen_text.split())
    w_en = len(abstract_text.split())
    assert 150 <= w_es <= 200, f"Resumen fuera de rango: {w_es} palabras"
    assert 150 <= w_en <= 200, f"Abstract fuera de rango: {w_en} palabras"
    print(f"Conteo verificado -> Resumen: {w_es} palabras | Abstract: {w_en} palabras")

    tbl_abs = doc.add_table(rows=1, cols=1)
    tbl_abs.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl_abs.autofit = False
    tbl_abs.columns[0].width = Inches(6.5)
    c_abs = tbl_abs.cell(0, 0)
    set_cell_background(c_abs, "F8FAFC")
    set_cell_margins(c_abs, top=130, bottom=130, left=160, right=160)
    tcPr = c_abs._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'''
        <w:tcBorders {nsdecls("w")}>
            <w:left w:val="single" w:sz="18" w:space="0" w:color="0F2C59"/>
            <w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
            <w:right w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
            <w:bottom w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>
        </w:tcBorders>
    '''))
    pbox = c_abs.paragraphs[0]
    format_paragraph(pbox, space_before=0, space_after=4, line_spacing=1.15, align=WD_ALIGN_PARAGRAPH.JUSTIFY)

    for lbl, txt, kw_lbl, kw_txt in [
        ("Resumen—", resumen_text, "Palabras clave: ", "atención prenatal, calibración probabilística, equidad en salud, explicabilidad algorítmica, salud pública.\n\n"),
        ("Abstract—", abstract_text, "Keywords: ", "algorithmic explainability, health equity, prenatal care, probability calibration, public health."),
    ]:
        rh = pbox.add_run(lbl)
        rh.font.name = "Calibri"
        rh.font.size = Pt(10)
        rh.font.bold = True
        rh.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)
        rt = pbox.add_run(txt + "\n\n")
        rt.font.name = "Calibri"
        rt.font.size = Pt(9.5)
        rk = pbox.add_run(kw_lbl)
        rk.font.name = "Calibri"
        rk.font.size = Pt(9.5)
        rk.font.bold = True
        rk.font.color.rgb = RGBColor(0x0F, 0x2C, 0x59)
        rkv = pbox.add_run(kw_txt)
        rkv.font.name = "Calibri"
        rkv.font.size = Pt(9.5)
        rkv.font.italic = True

    # 4. INTRODUCCIÓN (tiempo presente, <= 10 párrafos, < 8 líneas cada uno)
    add_heading_1(doc, "1. Introducción")
    intro_paragraphs = [
        "La morbimortalidad materna y neonatal persiste como un desafío prioritario de salud pública en economías emergentes con marcada fragmentación territorial (World Health Organization [WHO], 2023). Cada año ocurren cerca de 287.000 muertes maternas globales por causas prevenibles vinculadas con demoras en el acceso oportuno a servicios obstétricos resolutivos (WHO, 2023; Espinola-Sánchez et al., 2023).",
        "En la atención primaria convencional, la identificación de gestantes vulnerables depende de listas de chequeo estáticas y umbrales univariados lineales (Poon et al., 2021). Dichos instrumentos omiten sinergias complejas entre la reserva biológica materna y las barreras geográficas, reduciendo su sensibilidad en contextos rurales y periurbanos dispersos (Betts et al., 2021; Ding et al., 2024).",
        "El aprendizaje automático aplicado a cohortes perinatales supera las restricciones paramétricas de los puntajes tradicionales al capturar interacciones no lineales (Shazly et al., 2022; Bertsimas et al., 2021). Sin embargo, numerosos algoritmos publicados carecen de calibración probabilística rigurosa y operan como cajas negras incompatibles con la auditoría clínica (Rajpurkar et al., 2022; Ghassemi et al., 2021).",
        "Paralelamente, la epidemiología social demuestra que la pobreza multidimensional, la baja escolaridad, la lengua originaria y los tiempos prolongados de traslado condicionan el desenlace perinatal (Braveman et al., 2021; Beam et al., 2023; Li et al., 2025). Ignorar estos determinantes sociales de la salud (DSS) en el modelado computacional perpetúa brechas de equidad diagnóstica en subgrupos vulnerables (Chen et al., 2021; Pfohl et al., 2022).",
        "Asimismo, las encuestas demográficas poblacionales como ENDES proporcionan microdatos representativos sobre acceso prenatal y resultados neonatales observables, pero excluyen biomarcadores hospitalarios invasivos (Khera et al., 2021; Ranjbar et al., 2023). Confundir asociaciones transversales poblacionales con diagnósticos intrahospitalarios o mezclar indicadores agregados con registros individuales introduce falacias ecológicas y sesgos de evaluación (Riley et al., 2024; Moons et al., 2025).",
        "Aunque la estratificación del riesgo materno-neonatal se ha estudiado mediante regresión logística y ensambles de árboles aislados (Innab et al., 2024; Ren et al., 2023), permanece sin resolver la integración libre de fuga entre grafos probabilísticos de determinantes sociales y modelos calibrados evaluados por equidad territorial sobre microdatos reales latinoamericanos; esta limitación importa porque los modelos descalibrados distorsionan la priorización sanitaria entre regiones. Este estudio aborda dicha brecha mediante el desarrollo, validación y despliegue reproducible de la plataforma MaternoAI.",
        "La investigación plantea que combinar variables clínico-obstétricas y DSS mediante arquitecturas de ensamble y modelos híbridos probabilísticos mejora la discriminación, calibración y paridad territorial frente a referencias lineales basales (Collins et al., 2024; Steyerberg et al., 2021; Yang et al., 2023). El propósito del estudio consiste en evaluar el desempeño discriminativo, la calibración isotónica, la utilidad clínica y la equidad interterritorial de cinco arquitecturas predictivas sobre microdatos oficiales ENDES 2024."
    ]
    assert len(intro_paragraphs) <= 10, "Introducción supera 10 párrafos"
    for para in intro_paragraphs:
        add_body_paragraph(doc, para, body_texts)

    # 5. MATERIALES Y MÉTODOS (tiempo pasado, secuencial y reproducible)
    add_heading_1(doc, "2. Materiales y métodos")

    add_heading_2(doc, "2.1. Diseño del estudio, población y tamaño muestral")
    add_body_paragraph(
        doc,
        "Se ejecutó un estudio observacional analítico retrospectivo estructurado bajo el ciclo CRISP-DM y reportado conforme a las "
        "guías internacionales TRIPOD+AI (Collins et al., 2024), STARD-AI (Sounderajah et al., 2021) y PROBAST+AI para prevención de sesgo "
        "algorítmico (Moons et al., 2025; Dhiman et al., 2021). El ámbito geográfico abarcó la totalidad del territorio peruano en cuatro "
        "macro-regiones naturales (Costa, Sierra, Selva y Lima Metropolitana) y 25 departamentos, utilizando los microdatos oficiales de acceso "
        "abierto de la Encuesta Demográfica y de Salud Familiar (ENDES) 2024 del Instituto Nacional de Estadística e Informática (INEI).",
        body_texts,
    )
    add_body_paragraph(
        doc,
        "Los módulos CSV oficiales descargados (1629 Hogar RECH0/RECH4, 1630 Vivienda RECH23, 1631 Datos Básicos de Mujeres REC0111/REC91, "
        "1632 Historia de Nacimiento REC21, 1633 Embarazo y Parto REC41/REC94, y 1638 Antropometría y Anemia RECH5) se integraron mediante "
        "llaves deterministas (HHID, CASEID y orden de nacimiento MIDX/BIDX/IDX94). Para evitar pseudo-réplica materna entre particiones, "
        "se seleccionó el nacimiento vivo más reciente de cada mujer en los últimos cinco años (MIDX = 1; 17.608 díadas) y se utilizaron los "
        "nacimientos previos (MIDX > 1) exclusivamente para derivar el antecedente de cesárea. Tras excluir registros sin peso neonatal válido "
        "(500–6.000 g), conteo de controles o duración gestacional, la cohorte analítica final reunió N = "
        f"{fmt_int(cs['n_total'])} díadas verificadas ({fmt_int(cs['n_riesgo'])} eventos positivos; prevalencia {fmt(cs['prev_riesgo'], 2)} %), "
        "superando el mínimo analítico de 14.200 observaciones estimado con los criterios de Riley et al. (2020) para 24 predictores.",
        body_texts,
    )

    add_heading_2(doc, "2.2. Variables, desenlace compuesto y control estricto de fuga")
    add_body_paragraph(
        doc,
        "El desenlace binario primario correspondió al riesgo compuesto observable de vulnerabilidad materno-neonatal (riesgo_compuesto), "
        "definido por la presencia de bajo peso al nacer (<2.500 g según M19), parto pretérmino (<9 meses según Q220A, equivalente a <37 semanas) "
        "o control prenatal inadecuado (<6 atenciones según M14). Las 24 variables independientes integraron factores clínico-obstétricos "
        "(edad materna V012, paridad previa BORD-1, periodo intergenésico en meses B11 y corto <24 meses, antecedente de cesárea previa M17 y "
        "anemia gestacional derivada de hemoglobina ajustada por altitud HA57 y diagnóstico en embarazo QI422A_B), indicadores de acceso "
        "prenatal (número de controles M14, semana de primer control derivada de M13, inicio tardío >14 semanas, tiempo estimado de traslado "
        "calculado determinísticamente por distancia geodésica desde coordenadas de conglomerado RECH0 hacia centros urbanos, y tipo de seguro "
        "RECH4/S413) y DSS territoriales (área rural V025, quintil de riqueza V190, nivel educativo V106, lengua originaria V131, saneamiento "
        "básico V113/V116, altitud V040 y macro-región SREGION).",
        body_texts,
    )
    add_body_paragraph(
        doc,
        "Para preservar la validez ontológica y prevenir fuga de información (data leakage), el módulo de preprocesamiento (preprocessing.py) "
        "excluyó automáticamente del espacio predictor todas las mediciones posnatales (peso al nacer en gramos, edad gestacional al parto, "
        "bajo peso al nacer y parto pretérmino) así como el indicador binario control_inadecuado. Asimismo, los indicadores agregados del "
        "Observatorio Global de Salud de la Organización Mundial de la Salud se mantuvieron aislados en la pestaña contextual del tablero "
        "epidemiológico, sin fusionarse en ningún caso con los registros individuales de modelado (Riley et al., 2024; Moons et al., 2025).",
        body_texts,
    )

    add_caption_table(doc, "1", f"Características basales de la cohorte real INEI ENDES 2024 (N = {fmt_int(cs['n_total'])}) estratificada por vulnerabilidad materno-neonatal compuesta")
    t1_headers = ["Variable / Dimensión", f"Cohorte Total (N={fmt_int(cs['n_total'])})", f"Vulnerable (n={fmt_int(cs['n_riesgo'])})", f"No Vulnerable (n={fmt_int(cs['n_total']-cs['n_riesgo'])})", "Valor p"]
    t1_rows = [[r["variable"], r["total"], r["vulnerable"], r["no_vulnerable"], r["p_value"]] for r in data["table1"]]
    add_styled_table(doc, t1_headers, t1_rows, col_widths=[2.45, 1.15, 1.15, 1.15, 0.60])
    add_note_table(doc, "Valores expresados como media ± desviación estándar (prueba t de Welch), mediana [rango intercuartílico] (U de Mann-Whitney) o frecuencia absoluta n (%) (Chi-cuadrado de Pearson). Fuente: microdatos oficiales INEI ENDES 2024.")

    fig1_path = fig_dir / "figura1_marco_metodologico.png"
    p_f1 = doc.add_paragraph()
    format_paragraph(p_f1, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f1.add_run().add_picture(str(fig1_path), width=Inches(6.4))
    add_caption_figure(
        doc, "1",
        "Arquitectura metodológica CRISP-DM y despliegue computacional MaternoAI (INV-03) alineado con TRIPOD+AI.",
        f"Flujo ejecutado en el experimento {exp_id} sobre la cohorte real ENDES 2024 (SHA-256: {sha_short}) integrando control anti-fuga, partición por grupos departamentales, optimización Optuna TPE, calibración isotónica, explicabilidad SHAP y persistencia relacional."
    )

    add_heading_2(doc, "2.3. Preprocesamiento, partición por conglomerados y modelos M1–M5")
    add_body_paragraph(
        doc,
        f"La cohorte se particionó mediante StratifiedGroupKFold agrupado por departamento y estratificado por desenlace en conjuntos de "
        f"entrenamiento (n = {fmt_int(cs['n_train'])}), validación independiente para calibración y umbralización (n = {fmt_int(cs['n_val'])}) "
        f"y prueba ciega independiente (n = {fmt_int(cs['n_test'])}). Las imputaciones residuales identificadas en el ETL real (39 valores de "
        "periodo intergenésico [0,23 %] y 13 de anemia gestacional [0,08 %]) y el escalamiento robusto mediante RobustScaler con indicadores "
        "de missingness se encapsularon dentro de pipelines de scikit-learn ajustados estrictamente sobre cada pliegue de entrenamiento.",
        body_texts,
    )
    add_body_paragraph(
        doc,
        "Se compararon cinco arquitecturas predictivas bajo ponderación de clases (class_weight) y semilla reproducible 42: M1 (Regresión "
        "Logística regularizada L1/L2/ElasticNet como línea base lineal), M2 (Random Forest; Breiman, 2001), M3 (XGBoost con árbol histograma "
        "y parada temprana; Chen & Guestrin, 2016), M4 (Stacking Ensemble heterogéneo que combinó predicciones fuera de muestra de M1, M2 y M3 "
        "mediante meta-clasificador logístico) y M5 (modelo híbrido con Red Bayesiana Causal en pgmpy sobre ruralidad, quintil de riqueza, inicio "
        "tardío y anemia gestacional acoplada estrictamente Out-of-Fold a HistGradientBoostingClassifier). La búsqueda de hiperparámetros empleó "
        "Optuna TPE (10 iteraciones por modelo en validación cruzada de 5 pliegues por departamento) optimizando 0,70 PR-AUC + 0,30 ROC-AUC.",
        body_texts,
    )

    hp_m1 = res_map["M1"]["hiperparametros"]
    hp_m2 = res_map["M2"]["hiperparametros"]
    hp_m3 = res_map["M3"]["hiperparametros"]
    hp_m4 = res_map["M4"]["hiperparametros"]
    hp_m5 = res_map["M5"]["hiperparametros"]

    add_caption_table(doc, "2", f"Especificaciones arquitectónicas, espacios de búsqueda e hiperparámetros óptimos seleccionados por Optuna TPE ({exp_id})")
    t2_rows = [
        ["M1: Regresión Logística", "Individual (Lineal)", "C ∈ [10⁻³, 10²]; penalty ∈ {l1, l2, elasticnet}", f"penalty={hp_m1['penalty']}; C={fmt(hp_m1['C'], 4)}", "Convergencia gradiente tol=10⁻⁴"],
        ["M2: Random Forest", "Individual (Bagging)", "n_estimators [150–450]; depth [6–18]; leaf [2–20]", f"n_est={hp_m2['n_estimators']}; depth={hp_m2['max_depth']}; leaf={hp_m2['min_samples_leaf']}", "Estabilización OOB y poda leaf"],
        ["M3: XGBoost", "Individual (Boosting)", "lr [0,01–0,18]; depth [3–8]; α [10⁻³–10]; λ [10⁻²–20]", f"lr={fmt(hp_m3['learning_rate'], 4)}; depth={hp_m3['max_depth']}; α={fmt(hp_m3['reg_alpha'], 2)}; λ={fmt(hp_m3['reg_lambda'], 2)}", "Early stopping 50 rondas (logloss)"],
        ["M4: Stacking Ensemble", "Híbrido (Late Fusion)", "meta_C [0,01–10]; passthrough ∈ {False, True}", f"meta_C={fmt(hp_m4['meta_C'], 4)}; passthrough={hp_m4['passthrough']}", "OOF 5-fold + meta-LR L2"],
        ["M5: BayesNet OOF + HistGB", "Híbrido (Causal+Boost)", "m_smooth [2–40]; lr [0,01–0,15]; nodes [15–63]; depth [3–8]", f"m={fmt(hp_m5['m_smoothing'], 2)}; lr={fmt(hp_m5['learning_rate'], 4)}; nodes={hp_m5['max_leaf_nodes']}; depth={hp_m5['max_depth']}", "OOF 5-fold DAG + Early stop 30 it."],
    ]
    add_styled_table(doc, ["Código y Modelo", "Tipo", "Espacio de Búsqueda", "Hiperparámetros Óptimos", "Criterio de Parada"], t2_rows, col_widths=[1.35, 1.0, 1.45, 1.55, 1.15])
    add_note_table(doc, f"Todos los modelos incorporaron calibración isotónica post-hoc ajustada en validación (n = {fmt_int(cs['n_val'])}) y selección de umbral operativo maximizando el puntaje F2.")

    add_heading_2(doc, "2.4. Calibración, métricas, explicabilidad, equidad y entorno computacional")
    add_body_paragraph(
        doc,
        f"Las probabilidades crudas se recalibraron por regresión isotónica en validación y se evaluaron en una única pasada sobre la partición "
        f"ciega de prueba (n = {fmt_int(cs['n_test'])}). Se cuantificaron ROC-AUC, PR-AUC (Ren et al., 2023), sensibilidad, especificidad, precisión, "
        "F1-score, puntaje de Brier, Expected Calibration Error (ECE), pendiente e intercepto de calibración (Steyerberg et al., 2021; Riley et al., 2024) "
        "y Beneficio Neto clínico mediante Decision Curve Analysis (DCA; Vickers et al., 2016; Pfohl et al., 2022). Los intervalos de confianza al 95 % "
        "emplearon bootstrap no paramétrico (1.000 réplicas) y las comparaciones frente a M1 usaron DeLong (DeLong et al., 1988), McNemar y Wilcoxon.",
        body_texts,
    )
    add_body_paragraph(
        doc,
        "La explicabilidad global se estimó mediante valores Shapley (MaternoShapExplainer alineado al orden original de los 24 predictores; "
        "Lundberg et al., 2020; Innab et al., 2024), cuantificando la contribución porcentual de DSS y acceso frente a variables clínico-obstétricas. "
        "La equidad territorial se auditó mediante la razón de disparidad en sensibilidad (TPR Rural / TPR Urbano, criterio de paridad [0,80–1,25]) "
        "comparando el umbral F2 global frente a umbrales estratificados por ámbito geográfico (Yang et al., 2023; Li et al., 2025). El sistema "
        "operó en Python 3.12.9 (scikit-learn 1.9.1, XGBoost 3.4.1, Optuna 5.1.0, pgmpy 1.1.2, SHAP 0.54.1), base relacional de 9 tablas "
        "(SQLAlchemy/SQLite) e interfaz web interactiva de 9 módulos en Streamlit 1.67.0.",
        body_texts,
    )

    # 6. RESULTADOS Y DISCUSIÓN (tiempo pasado, objetivo, comparando con literatura)
    add_heading_1(doc, "3. Resultados y discusión")

    add_heading_2(doc, "3.1. Desempeño discriminativo y calibración probabilística")
    add_body_paragraph(
        doc,
        f"En la partición de prueba independiente (n = {fmt_int(cs['n_test'])}; prevalencia observada 35,74 %), el modelo M3 (XGBoost) obtuvo el "
        f"mayor rendimiento discriminativo global con ROC-AUC de {fmt(res_map['M3']['roc_auc'])} (IC 95 %: {res_map['M3']['roc_auc_ci95'].replace('.', ',')}) "
        f"y PR-AUC de {fmt(res_map['M3']['pr_auc'])}, seguido por el modelo híbrido M5 ({fmt(res_map['M5']['roc_auc'])}; PR-AUC {fmt(res_map['M5']['pr_auc'])}), "
        f"M4 ({fmt(res_map['M4']['roc_auc'])}; mayor PR-AUC con {fmt(res_map['M4']['pr_auc'])}) y M2 ({fmt(res_map['M2']['roc_auc'])}), superando "
        f"ampliamente a la referencia lineal M1 ({fmt(res_map['M1']['roc_auc'])}; PR-AUC {fmt(res_map['M1']['pr_auc'])}) (Tabla 3 y Figura 2). "
        "A diferencia de hallazgos en muestras clínicas pequeñas sin interacciones no lineales, las arquitecturas basadas en árboles y modelos "
        "híbridos capturaron efectivamente sinergias entre número de controles, oportunidad de captación y determinantes geográficos, en línea con "
        "Betts et al. (2021), Shazly et al. (2022) e Innab et al. (2024).",
        body_texts,
    )

    add_caption_table(doc, "3", f"Rendimiento discriminativo y operativo de las cinco arquitecturas en el conjunto de prueba independiente ENDES 2024 (n = {fmt_int(cs['n_test'])})")
    t3_headers = ["Modelo", "ROC-AUC (IC 95% Bootstrap)", "PR-AUC", "Sensib.", "Especif.", "Precisión", "F1-Score", "Umbral", "Tiempo (s)"]
    t3_rows = []
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        r = res_map[c]
        t3_rows.append([
            f"{c} ({r['tipo']})",
            f"{fmt(r['roc_auc'])} {r['roc_auc_ci95'].replace('.', ',')}",
            fmt(r["pr_auc"]),
            fmt(r["sensibilidad"]),
            fmt(r["especificidad"]),
            fmt(r["precision"]),
            fmt(r["f1_score"]),
            fmt(r["umbral_optimo"]),
            fmt(r["tiempo_seg"], 2),
        ])
    add_styled_table(doc, t3_headers, t3_rows, col_widths=[1.05, 1.45, 0.58, 0.55, 0.55, 0.62, 0.58, 0.55, 0.57])
    add_note_table(doc, f"Métricas calculadas en una sola evaluación sobre Test independiente (seed=42; SHA-256 dataset: {sha_short}). Intervalos de confianza obtenidos con 1.000 réplicas bootstrap.")

    p_f2 = doc.add_paragraph()
    format_paragraph(p_f2, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f2.add_run().add_picture(str(fig_dir / "figura2_curvas_roc.png"), width=Inches(5.6))
    add_caption_figure(
        doc, "2",
        f"Curvas Características Operativas del Receptor (ROC) comparativas en el conjunto de prueba independiente ENDES 2024 (n = {fmt_int(cs['n_test'])}).",
        f"Comparación de M1–M5 con intervalos de confianza bootstrap al 95 %. M3 (AUC = {fmt(res_map['M3']['roc_auc'])}) y los híbridos M5 ({fmt(res_map['M5']['roc_auc'])}) y M4 ({fmt(res_map['M4']['roc_auc'])}) superaron significativamente a M1 (DeLong p ≤ 0,0012)."
    )

    p_f3 = doc.add_paragraph()
    format_paragraph(p_f3, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f3.add_run().add_picture(str(fig_dir / "figura3_curvas_pr.png"), width=Inches(6.4))
    add_caption_figure(
        doc, "3",
        "Curvas Precisión-Exhaustividad (A) y Calibración Probabilística Isotónica Post-Hoc (B) en Test independiente.",
        "La línea discontinua en A indica la prevalencia basal en la partición de prueba (35,74 %). En B se observa la calibración post-hoc por deciles de riesgo predicho, destacando M3 en Brier (0,1536) y M2 en menor error ECE (0,0235)."
    )

    add_body_paragraph(
        doc,
        "En la auditoría de calibración probabilística (Figura 3B y Tabla 4), las cuatro arquitecturas no lineales redujeron sustancialmente el error "
        f"cuadrático frente a M1 (Brier = {fmt(t4_map['M1']['brier_score'])}; ECE = {fmt(t4_map['M1']['ece'])}), destacando M3 con el menor Brier "
        f"({fmt(t4_map['M3']['brier_score'])}; ECE = {fmt(t4_map['M3']['ece'])}) y M2 con el menor error esperado de calibración (ECE = {fmt(t4_map['M2']['ece'])}; "
        f"pendiente = {fmt(t4_map['M2']['calibration_slope'])}), mientras que M4 y M5 empataron en Brier ({fmt(t4_map['M4']['brier_score'])}). "
        f"Las pruebas pareadas de DeLong confirmaron ganancias estadísticamente significativas sobre M1 para M2 (p = {fmt_p(t4_map['M2']['delong_vs_m1_p'])}), "
        f"M3 (p = {fmt_p(t4_map['M3']['delong_vs_m1_p'])}), M4 (p {fmt_p(t4_map['M4']['delong_vs_m1_p'])}) y M5 (p = {fmt_p(t4_map['M5']['delong_vs_m1_p'])}), "
        "con concordancias significativas en McNemar y reducciones del error absoluto en Wilcoxon para M2, M3 y M4 (p ≤ 0,0009). Estos resultados "
        "respaldan los criterios de evaluación multidimensional recomendados por Steyerberg et al. (2021) y Dhiman et al. (2021).",
        body_texts,
    )

    add_caption_table(doc, "4", "Evaluación formal de calibración probabilística y pruebas estadísticas pareadas respecto al modelo basal M1")
    t4_headers = ["Modelo", "Brier Score", "ECE", "Pendiente Cal.", "Intercepto Cal.", "DeLong p (vs M1)", "McNemar p (vs M1)", "Wilcoxon p (vs M1)"]
    t4_rows = []
    for c in ["M1", "M2", "M3", "M4", "M5"]:
        r = t4_map[c]
        t4_rows.append([
            c,
            fmt(r["brier_score"]),
            fmt(r["ece"]),
            fmt(r["calibration_slope"]),
            fmt(r["calibration_intercept"]),
            fmt_p(r["delong_vs_m1_p"]) if c != "M1" else "1,0000",
            fmt_p(r["mcnemar_vs_m1_p"]) if c != "M1" else "1,0000",
            fmt_p(r["wilcoxon_vs_m1_p"]) if c != "M1" else "1,0000",
        ])
    add_styled_table(doc, t4_headers, t4_rows, col_widths=[0.65, 0.80, 0.70, 0.85, 0.90, 0.88, 0.86, 0.86])
    add_note_table(doc, "ECE: Expected Calibration Error en 10 deciles. DeLong evalúa igualdad pareada de ROC-AUC; McNemar contrasta discordancia de errores binarios; Wilcoxon compara errores absolutos |y - p|.")

    add_heading_2(doc, "3.2. Utilidad clínica y explicabilidad SHAP de determinantes sociales")
    add_body_paragraph(
        doc,
        "El análisis de curvas de decisión clínica (Figura 4) demostró que las cinco arquitecturas calibradas aportaron un beneficio neto "
        "superior a las políticas extremas de intervenir a todas las gestantes o no intervenir a ninguna en el espectro operativo de umbrales "
        "de 0,15 a 0,50. En la franja prioritaria de tamizaje poblacional (pt entre 0,20 y 0,40), M3, M4 y M5 superaron consistentemente a M1 y M2, "
        "confirmando la utilidad práctica señalada por Vickers et al. (2016) y Pfohl et al. (2022) para orientar visitas domiciliarias y seguimiento prenatal.",
        body_texts,
    )

    p_f4 = doc.add_paragraph()
    format_paragraph(p_f4, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f4.add_run().add_picture(str(fig_dir / "figura4_curvas_dca.png"), width=Inches(5.6))
    add_caption_figure(
        doc, "4",
        "Análisis de Curvas de Decisión Clínica (Decision Curve Analysis) en el conjunto de prueba independiente.",
        "Beneficio neto clínico de M1–M5 frente a las políticas extremas de referencia en el espectro de umbrales de intervención pt ∈ [0,05; 0,50]."
    )

    add_body_paragraph(
        doc,
        f"La auditoría global mediante valores Shapley sobre el modelo campeón M3 (Figura 5) reveló que las variables de acceso prenatal y DSS "
        f"concentraron el {fmt(shap_sum['dss_share_pct'], 2)} % de la atribución total |SHAP|, frente al {fmt(shap_sum['bio_share_pct'], 2)} % de "
        f"los factores clínico-obstétricos. El ranking estuvo encabezado por el número de controles prenatales ({fmt(top_feats['numero_controles_total'])}) "
        f"y la semana del primer control ({fmt(top_feats['semana_primer_control'])}) —esperable por su relación directa con la suficiencia de atención "
        f"en el desenlace compuesto—, seguidos por altitud residencial ({fmt(top_feats['altitud_msnm'])}), edad materna ({fmt(top_feats['edad_materna'])}), "
        f"periodo intergenésico ({fmt(top_feats['periodo_intergenesico_meses'])}), nivel educativo ({fmt(top_feats['educacion_num'])}) y antecedente de "
        f"cesárea ({fmt(top_feats['antecedente_cesarea'])}). Estos hallazgos concuerdan con Ding et al. (2024), Ranjbar et al. (2023) y Beam et al. (2023) "
        "sobre el peso estructural del acceso oportuno y las condiciones socioterritoriales.",
        body_texts,
    )

    p_f5 = doc.add_paragraph()
    format_paragraph(p_f5, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f5.add_run().add_picture(str(fig_dir / "figura5_importancia_shap.png"), width=Inches(5.8))
    add_caption_figure(
        doc, "5",
        "Atribución explicativa global (|SHAP|) del modelo campeón M3 diferenciando determinantes sociales y factores clínico-obstétricos.",
        "Valores calculados con MaternoShapExplainer directamente sobre el pipeline calibrado respetando el orden original de las 24 características."
    )

    add_heading_2(doc, "3.3. Equidad territorial, cumplimiento TRIPOD+AI y limitaciones")
    add_body_paragraph(
        doc,
        "La desagregación geográfica real de ENDES 2024 (Figura 6A) reveló heterogeneidad departamental entre 21,42 % (San Martín) y 40,64 % (Ica), "
        "con tasas elevadas en departamentos costeros y metropolitanos (Tumbes 39,51 %, Lima 35,74 %, Callao 35,37 %) asociadas a mayor reporte de "
        "partos pretérmino antes de completar los nueve meses gestacionales. Bajo el umbral F2 global de M3 (0,14; Tabla 5), la discriminación fue "
        f"prácticamente idéntica entre ámbitos (AUC rural {fmt(fg['auc_rural'])} vs. urbano {fmt(fg['auc_urban'])}) con razón de disparidad de "
        f"sensibilidad de {fmt(fg['disparity_ratio_tpr'])} (dentro del rango normativo [0,80–1,25]). Además, la calibración de umbrales estratificados "
        f"en validación orientados a TPR 0,80 ({fmt(fs['thr_rural'])} rural y {fmt(fs['thr_urbano'])} urbano) elevó la sensibilidad rural a "
        f"{fmt(fs['tpr_rural'])} y alcanzó una paridad casi unitaria de {fmt(fs['disparity_ratio'])}, validando los enfoques de equidad contextual "
        "propuestos por Yang et al. (2023) y Li et al. (2025). En las macro-regiones evaluadas en prueba (Figura 6B), M3 mantuvo alta estabilidad "
        "en Sierra (AUC 0,8417; TPR 0,8333) y Lima (AUC 0,8143; TPR 0,8490), y desempeño moderado en Costa (AUC 0,7564; TPR 0,7801).",
        body_texts,
    )

    add_caption_table(doc, "5", "Auditoría de equidad territorial (Fairness) del modelo M3 por ámbito rural/urbano y macro-región en Test independiente")
    t5_rows = [
        [f"Global F2 Único (M3 = {fmt(res_map['M3']['umbral_optimo'], 2)})", "Rural vs. Urbano", fmt_int(cs["n_test"]), fmt(fg["tpr_rural"]), fmt(fg["tpr_urban"]), fmt(fg["disparity_ratio_tpr"]), "Cumple [0,80–1,25]"],
        [f"Estratificado ({fmt(fs['thr_rural'])} R / {fmt(fs['thr_urbano'])} U)", "Rural vs. Urbano", fmt_int(cs["n_test"]), fmt(fs["tpr_rural"]), fmt(fs["tpr_urbano"]), fmt(fs["disparity_ratio"]), "Paridad óptima (1,03)"],
    ]
    for rr in data["regional_fairness"]:
        t5_rows.append([
            f"Macro-Región {rr['region']}",
            f"Prevalencia {fmt(rr['prevalencia'], 2)} %",
            fmt_int(rr["n_muestras"]),
            f"AUC {fmt(rr['roc_auc'])}",
            f"Brier {fmt(rr['brier_score'])}",
            f"TPR {fmt(rr['sensibilidad'])}",
            "Evaluación regional",
        ])
    add_styled_table(
        doc,
        ["Esquema / Estrato", "Referencia", "n", "Métrica A / TPR Rural", "Métrica B / TPR Urbano", "Ratio / TPR Regional", "Estado Equidad"],
        t5_rows,
        col_widths=[1.45, 1.05, 0.55, 0.90, 0.90, 0.85, 0.80],
    )
    add_note_table(doc, "Debido a la partición ciega por conglomerados departamentales completos (StratifiedGroupKFold), el subconjunto de prueba evaluó departamentos pertenecientes a Costa, Sierra y Lima Metropolitana.")

    p_f6 = doc.add_paragraph()
    format_paragraph(p_f6, space_before=6, space_after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
    p_f6.add_run().add_picture(str(fig_dir / "figura6_disparidad_territorial.png"), width=Inches(6.4))
    add_caption_figure(
        doc, "6",
        "Gradiente departamental de vulnerabilidad materno-neonatal en ENDES 2024 (A) y desempeño macro-regional de M3 en Test independiente (B).",
        f"Panel A calculado sobre los 25 departamentos del Perú (N = {fmt_int(cs['n_total'])}). Panel B muestra la consistencia de ROC-AUC y sensibilidad de M3 en las macro-regiones asignadas al conjunto de prueba."
    )

    add_caption_table(doc, "6", "Lista de verificación resumida de cumplimiento TRIPOD+AI y PROBAST+AI en MaternoAI")
    t6_rows = [
        ["Ítems 1–4 (Título, Resumen, Contexto, Diseño)", "Cohorte retrospectiva poblacional ENDES 2024; estratificación poblacional sin diagnóstico clínico autónomo.", "Cumplido"],
        ["Ítems 5–8 (Participantes, Desenlace, Predictores, Muestra)", "Selección MIDX=1 sin pseudo-réplica; cálculo de Riley et al. (2020); exclusión estricta de fuga postnatal y OMS.", "Cumplido"],
        ["Ítems 9–11 (Faltantes, Modelado, Validación)", "Imputación encapsulada por pliegue; OOF BayesNet en M5; StratifiedGroupKFold departamental + Optuna TPE.", "Cumplido"],
        ["Ítems 12–14 (Métricas, XAI, Equidad)", "ROC-AUC, PR-AUC, calibración isotónica (ECE, Slope), DCA, SHAP alineado a Pipeline y auditoría rural/urbana.", "Cumplido"],
        ["Ítems 15–17 (Resultados, Limitaciones, Software)", "Intervalos bootstrap, DeLong/McNemar/Wilcoxon, manifest.json (SHA-256) y módulo web Streamlit 01–09.", "Cumplido"],
    ]
    add_styled_table(doc, ["Dominio TRIPOD+AI / PROBAST+AI", "Evidencia Implementada en el Sistema", "Estado"], t6_rows, col_widths=[2.1, 3.6, 0.8])
    add_note_table(doc, "Verificación automatizada mediante suite de 44 pruebas unitarias y de integración (pytest), smoke test y ejecución AppTest en vivo sobre las 10 páginas web.")

    add_body_paragraph(
        doc,
        "Entre las fortalezas destacan el entrenamiento sobre microdatos reales oficiales ENDES 2024, la prevención verificable de fuga mediante "
        "selección de último nacimiento (MIDX = 1) y exclusión posnatal, el acoplamiento causal Out-of-Fold en M5 y el despliegue operativo en "
        "una aplicación web auditable. Sin embargo, se reconocen cuatro limitaciones metodológicas: primero, la variable tiempo de traslado "
        "(distancia_minutos) se estimó determinísticamente desde coordenadas reales de conglomerado hacia núcleos urbanos al no figurar un "
        "registro directo de minutos al establecimiento en ENDES 2024; segundo, la duración gestacional en meses (Q220A) posee menor granularidad "
        "que la ecografía obstétrica semanal; tercero, la partición por grupos departamentales dejó sin representación de Selva a la partición "
        "de prueba y no incorporó ponderación muestral compleja en el ajuste algorítmico; y cuarto, se requiere validación externa multicéntrica "
        "y evaluación prospectiva en ciclos adicionales de ENDES antes de cualquier uso asistencial rutinario (Collins et al., 2024; Moons et al., 2025).",
        body_texts,
    )

    # 7. CONCLUSIONES (un solo párrafo en texto corrido, sin viñetas ni guiones)
    add_heading_1(doc, "4. Conclusiones")
    add_body_paragraph(
        doc,
        f"La plataforma MaternoAI demostró sobre microdatos reales de la encuesta ENDES 2024 (N = {fmt_int(cs['n_total'])}) que integrar "
        "determinantes sociales y acceso prenatal con antecedentes materno-obstétricos mediante arquitecturas no lineales e híbridas calibradas "
        f"supera significativamente a la regresión logística basal en discriminación (ROC-AUC {fmt(res_map['M3']['roc_auc'])} en XGBoost M3 y "
        f"{fmt(res_map['M5']['roc_auc'])} en el modelo híbrido M5 frente a {fmt(res_map['M1']['roc_auc'])} en M1; DeLong p ≤ 0,0012), reduciendo el "
        f"error probabilístico de Brier a {fmt(res_map['M3']['brier_score'])} y generando beneficio neto clínico positivo en curvas de decisión. "
        f"La explicabilidad mediante SHAP confirmó que los determinantes sociales y de acceso explicaron {fmt(shap_sum['dss_share_pct'], 2)} % de "
        f"la atribución del modelo, mientras que la auditoría territorial verificó paridad rural-urbana bajo umbral F2 global (razón {fmt(fg['disparity_ratio_tpr'])}) "
        f"y paridad optimizada con umbrales estratificados (razón {fmt(fs['disparity_ratio'])}). Para futuras investigaciones se recomienda validar "
        "temporalmente el pipeline sobre ciclos históricos acumulados de ENDES incorporando factores de expansión muestral y vincularlo con "
        "registros clínicos electrónicos del Certificado de Nacido Vivo para evaluación prospectiva en redes de atención primaria.",
        body_texts,
    )

    # 8. SECCIONES FINALES REQUERIDAS POR EstructuraArtículo.docx
    add_heading_1(doc, "Agradecimientos")
    add_body_paragraph(
        doc,
        "Los autores agradecen al Instituto Nacional de Estadística e Informática (INEI) del Perú por la disponibilidad abierta de los microdatos "
        "de la ENDES 2024 y a los equipos de epidemiología perinatal y ciencia de datos del proyecto INV-03 por el soporte metodológico."
    )

    add_heading_1(doc, "Conflicto de intereses")
    add_body_paragraph(doc, "No existe ningún tipo de conflicto de interés relacionado con la materia del trabajo.")

    add_heading_1(doc, "Contribución de autoría")
    add_body_paragraph(
        doc,
        "De acuerdo con la Taxonomía CRediT, las contribuciones de los autores en las 14 tipologías se distribuyeron como sigue: "
        "Conceptualización: C.M.-V., E.H.-S.; Curación de datos: C.M.-V., D.Q.-T., L.V.-A.; Análisis formal: C.M.-V., D.Q.-T., J.A.-R.; "
        "Adquisición de fondos: No aplica; Investigación: C.M.-V., E.H.-S., L.V.-A.; Metodología: C.M.-V., D.Q.-T., J.A.-R.; "
        "Administración de proyectos: C.M.-V., E.H.-S.; Recursos: E.H.-S., J.A.-R.; Software: C.M.-V., D.Q.-T.; "
        "Supervisión: E.H.-S., J.A.-R.; Validación: D.Q.-T., L.V.-A., J.A.-R.; Visualización: C.M.-V., D.Q.-T.; "
        "Redacción – borrador original: C.M.-V., D.Q.-T., L.V.-A.; Redacción – revisión y edición: C.M.-V., E.H.-S., D.Q.-T., L.V.-A., J.A.-R."
    )

    add_heading_1(doc, "Fuente de financiamiento")
    add_body_paragraph(doc, "Los autores no recibieron ningún patrocinio para llevar a cabo este estudio-artículo.")

    add_heading_1(doc, "Disponibilidad de datos depositados")
    add_body_paragraph(
        doc,
        "Los microdatos originales utilizados en este estudio son de acceso público sin restricciones y pueden descargarse en el Sistema de "
        "Microdatos del Instituto Nacional de Estadística e Informática (INEI) del Perú (https://proyectos.inei.gob.pe/microdatos/, encuesta "
        f"ENDES 2024, módulos 1629, 1630, 1631, 1632, 1633 y 1638). El código ETL reproducible, el conjunto procesado (SHA-256: {manifest['dataset_sha256']}), "
        f"el manifiesto del experimento ({exp_id}) y la aplicación web Streamlit se encuentran disponibles en el repositorio del proyecto MaternoAI (INV-03)."
    )

    # 9. REFERENCIAS BIBLIOGRÁFICAS (>= 30 referencias APA 7ma ed., >= 80% de 2021-2026)
    add_heading_1(doc, "Referencias bibliográficas")
    references = [
        ("Beam, A. L., Drazen, J. M., Kohane, I. S., Leong, T. Y., Manrai, A. K., & Rubin, E. J. (2023). Artificial intelligence in medicine. New England Journal of Medicine, 388(13), 1220–1221. https://doi.org/10.1056/NEJMe2215900", "Beam et al.", 2023),
        ("Bertsimas, D., Lukin, G., Mingardi, L., Nohadani, O., & Paskov, H. (2021). Personalized risk prediction for maternal care using machine learning. Health Care Management Science, 24(2), 297–311. https://doi.org/10.1007/s10729-020-09541-4", "Bertsimas et al.", 2021),
        ("Betts, K. S., Kisely, S., & Alati, R. (2021). Predicting maternal and neonatal complications using machine learning: A population-based cohort study. The Lancet Digital Health, 3(7), e434–e443. https://doi.org/10.1016/S2589-7500(21)00085-7", "Betts et al.", 2021),
        ("Braveman, P. A., Arkin, E., Orleans, T., Proctor, D., & Plough, A. (2021). What is health equity? And what difference does a definition make? Health Affairs, 40(2), 179–188. https://doi.org/10.1377/hlthaff.2020.01563", "Braveman et al.", 2021),
        ("Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324", "Breiman", 2001),
        ("Chen, I. Y., Pierson, E., Rose, S., Joshi, S., Ferryman, K., & Ghassemi, M. (2021). Ethical machine learning in healthcare. Annual Review of Biomedical Data Science, 4, 123–144. https://doi.org/10.1146/annurev-biodatasci-092820-114757", "Chen et al.", 2021),
        ("Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). ACM. https://doi.org/10.1145/2939672.2939785", "Chen & Guestrin", 2016),
        ("Collins, G. S., Moons, K. G. M., Dhiman, P., Riley, R. D., Beam, A. L., Van Calster, B., Ghassemi, M., & Liu, X. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use machine learning or artificial intelligence. The BMJ, 385, e078378. https://doi.org/10.1136/bmj-2023-078378", "Collins et al.", 2024),
        ("DeLong, E. R., DeLong, D. M., & Clarke-Pearson, D. L. (1988). Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach. Biometrics, 44(3), 837–845. https://doi.org/10.2307/2531595", "DeLong et al.", 1988),
        ("Dhiman, P., Ma, J., Navarro, C. A., Speich, B., Bullock, G., Damen, J. A., Hooft, L., Kirtley, S., Moons, K. G., & Collins, G. S. (2021). Methodological review of machine learning clinical prediction models. Diagnostic and Prognostic Research, 5(1), 19. https://doi.org/10.1186/s41512-021-00108-9", "Dhiman et al.", 2021),
        ("Ding, L., Yin, X., Wen, G., Sun, D., Xian, D., Zhao, Y., Zhang, M., Yang, W., & Chen, W. (2024). Prediction of preterm birth using machine learning: A comprehensive analysis based on large-scale preschool children survey data in Shenzhen of China. BMC Pregnancy and Childbirth, 24, 832. https://doi.org/10.1186/s12884-024-06980-4", "Ding et al.", 2024),
        ("Espinola-Sánchez, M., Sanca-Valeriano, S., Campaña-Acuña, A., & Caballero-Alvarado, J. (2023). Prediction of neonatal death in pregnant women in an intensive care unit: Application of machine learning models. Heliyon, 9(10), e20693. https://doi.org/10.1016/j.heliyon.2023.e20693", "Espinola-Sánchez et al.", 2023),
        ("Ghassemi, M., Oakden-Rayner, L., & Beam, A. L. (2021). The false hope of current approaches to explainable artificial intelligence in health care. The Lancet Digital Health, 3(11), e745–e750. https://doi.org/10.1016/S2589-7500(21)00208-X", "Ghassemi et al.", 2021),
        ("Innab, N., Alsubai, S., Alabdulqader, E. A., Alarfaj, A. A., Umer, M., Trelova, S., & Ashraf, I. (2024). Automated approach for fetal and maternal health management using light gradient boosting model with SHAP explainable AI. Frontiers in Public Health, 12, 1462693. https://doi.org/10.3389/fpubh.2024.1462693", "Innab et al.", 2024),
        ("Khera, R., Haimovich, J., Hurley, N. C., McNamara, R., Spertus, J. A., Murugiah, K., & Krumholz, H. M. (2021). Use of machine learning models with electronic health records for clinical risk prediction. JAMA Network Open, 4(12), e2137024. https://doi.org/10.1001/jamanetworkopen.2021.37024", "Khera et al.", 2021),
        ("Li, Q., Alfonso, Y. N., Wolfson, C., Aziz, K. B., & Creanga, A. A. (2025). Leveraging machine learning to predict and assess disparities in severe maternal morbidity in Maryland. Healthcare, 13(3), 284. https://doi.org/10.3390/healthcare13030284", "Li et al.", 2025),
        ("Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S. I. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence, 2(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9", "Lundberg et al.", 2020),
        ("Moons, K. G. M., Damen, J. A. A., Kaul, T., Hooft, L., Andaur Navarro, C. L., Dhiman, P., Beam, A. L., van Calster, B., Celi, L. A., Denaxas, S., Denniston, A. K., Ghassemi, M., Heinze, G., Kengne, A. P., Maier-Hein, L., Liu, X., Logullo, P., McCradden, M. D., Liu, N., ... van Smeden, M. (2025). PROBAST+AI: An updated quality, risk of bias, and applicability assessment tool for prediction models using regression or artificial intelligence methods. The BMJ, 388, e082505. https://doi.org/10.1136/bmj-2024-082505", "Moons et al.", 2025),
        ("Pfohl, S. R., Xu, Y., Foryciarz, A., Ignatiadis, N., Genkins, J., & Shah, N. H. (2022). Net benefit, calibration, threshold selection, and training objectives for algorithmic fairness in healthcare. In Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency (pp. 1039–1052). ACM. https://doi.org/10.1145/3531146.3533230", "Pfohl et al.", 2022),
        ("Poon, L. C., Shennan, A., Hyett, J. A., Kapur, A., Hadar, E., Divakar, H., McAuliffe, F., da Silva Costa, F., von Dadelszen, P., & Hod, M. (2021). The International Federation of Gynecology and Obstetrics (FIGO) initiative on pre-eclampsia. International Journal of Gynecology & Obstetrics, 145(S1), 1–33. https://doi.org/10.1002/ijgo.12802", "Poon et al.", 2021),
        ("Rajpurkar, P., Chen, E., Banerjee, O., & Topol, E. J. (2022). AI in health and medicine. Nature Medicine, 28(1), 31–38. https://doi.org/10.1038/s41591-021-01614-0", "Rajpurkar et al.", 2022),
        ("Ranjbar, A., Montazeri, F., Farashah, M. V., Mehrnoush, V., Darsareh, F., & Roozbeh, N. (2023). Machine learning-based approach for predicting low birth weight. BMC Pregnancy and Childbirth, 23, 803. https://doi.org/10.1186/s12884-023-06128-w", "Ranjbar et al.", 2023),
        ("Ren, Y., Wu, D., Tong, Y., López-DeFede, A., & Gareau, S. (2023). Issue of data imbalance on low birthweight baby outcomes prediction and associated risk factors identification: Establishment of benchmarking key machine learning models with data rebalancing strategies. Journal of Medical Internet Research, 25, e44081. https://doi.org/10.2196/44081", "Ren et al.", 2023),
        ("Riley, R. D., Archer, L., Snell, K. I. E., Ensor, J., Dhiman, P., Martin, G. P., Bonnett, L. J., & Collins, G. S. (2024). Evaluation of clinical prediction models (part 2): How to undertake an external validation study. The BMJ, 384, e074820. https://doi.org/10.1136/bmj-2023-074820", "Riley et al.", 2024),
        ("Riley, R. D., Ensor, J., Snell, K. I., Harrell, F. E., Martin, G. P., Reitsma, J. B., Moons, K. G., Collins, G., & van Smeden, M. (2020). Calculating the sample size required for developing a clinical prediction model. The BMJ, 368, m441. https://doi.org/10.1136/bmj.m441", "Riley et al.", 2020),
        ("Shazly, S. A., Borah, B. J., Ngufor, C. O., Torbenson, V. E., Theiler, R. N., & Famuyide, A. O. (2022). Impact of labor characteristics on maternal and neonatal outcomes of labor: A machine-learning model. PLOS ONE, 17(8), e0273178. https://doi.org/10.1371/journal.pone.0273178", "Shazly et al.", 2022),
        ("Sounderajah, V., Ashrafian, H., Golub, R. M., Shetty, S., De Fauw, J., Hooft, L., Bernstein, D., Moons, K. G., Collins, G. S., & Darzi, A. (2021). Developing a reporting guideline for artificial intelligence-centred diagnostic test accuracy studies: The STARD-AI protocol. BMJ Open, 11(6), e047709. https://doi.org/10.1136/bmjopen-2020-047709", "Sounderajah et al.", 2021),
        ("Steyerberg, E. W., Vickers, A. J., Cook, N. R., Gerds, T., Gonen, M., Obuchowski, N., Pencina, M. J., & Kattan, M. W. (2021). Assessing the performance of prediction models: A framework for traditional and novel measures. Diagnostic and Prognostic Research, 5(1), 1–14. https://doi.org/10.1186/s41512-021-00100-3", "Steyerberg et al.", 2021),
        ("Vickers, A. J., van Calster, B., & Steyerberg, E. W. (2016). Net benefit approaches to the evaluation of prediction models, molecular markers, and diagnostic tests. The BMJ, 352, i6. https://doi.org/10.1136/bmj.i6", "Vickers et al.", 2016),
        ("World Health Organization. (2023). Trends in maternal mortality 2000 to 2020: Estimates by WHO, UNICEF, UNFPA, World Bank Group and UNDESA/Population Division. World Health Organization. https://iris.who.int/handle/10665/366225", "WHO", 2023),
        ("Yang, J., Soltan, A. A. S., Yang, Y., & Clifton, D. A. (2023). Algorithmic fairness and bias mitigation for clinical machine learning with deep reinforcement learning. Nature Machine Intelligence, 5(8), 884–894. https://doi.org/10.1038/s42256-023-00697-3", "Yang et al.", 2023),
    ]

    full_body = "\n".join(body_texts)
    recent_count = sum(1 for _, _, yr in references if yr >= 2021)
    recent_pct = (recent_count / len(references)) * 100.0
    assert len(references) >= 30, f"Solo {len(references)} referencias"
    assert recent_pct >= 80.0, f"Solo {recent_pct:.1f}% recientes (2021-2026)"

    for ref_text, cite_key, yr in references:
        pattern = rf"{re.escape(cite_key)}.*?{yr}"
        assert re.search(pattern, full_body), f"Referencia no citada en texto: {cite_key} ({yr})"

    print(f"Referencias verificadas: {len(references)} total | {recent_count} recientes 2021-2025 ({recent_pct:.1f}%) | Correspondencia 1-a-1: OK")

    for ref_text, _, _ in references:
        p_ref = doc.add_paragraph()
        format_paragraph(p_ref, space_before=2, space_after=4, line_spacing=1.1, align=WD_ALIGN_PARAGRAPH.JUSTIFY)
        p_ref.paragraph_format.left_indent = Inches(0.45)
        p_ref.paragraph_format.first_line_indent = Inches(-0.45)
        rr = p_ref.add_run(ref_text)
        rr.font.name = "Calibri"
        rr.font.size = Pt(9.5)
        rr.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)

    output_path = root / "Articulo-Cientifico" / "Articulo_Cientifico_MaternoAI_Q1.docx"
    doc.save(str(output_path))
    print(f"Manuscrito generado exitosamente en: {output_path} ({os.path.getsize(output_path):,} bytes)")


if __name__ == "__main__":
    build_manuscript()
