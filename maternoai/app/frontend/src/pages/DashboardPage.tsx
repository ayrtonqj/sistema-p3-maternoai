import { useEffect, useState } from "react";
import { api } from "../api/client";
import { BarChartSvg, GroupedHistogramSvg, MultiCurveSvg } from "../components/Charts";
import { ChartCard, DataTableCard } from "../components/ExportCards";
import type { DashboardData } from "../types";

const REGIONS = ["Costa", "Sierra", "Selva", "Lima"];
const AREAS = ["Urbana", "Rural"];

export function DashboardPage({ lang }: { lang: "es" | "en" }) {
  const [regions, setRegions] = useState<string[]>(REGIONS);
  const [areas, setAreas] = useState<string[]>(AREAS);
  const [tab, setTab] = useState<"demog" | "outcomes" | "who">("demog");
  const [data, setData] = useState<DashboardData | null>(null);

  useEffect(() => {
    api.getDashboard(regions, areas).then(setData).catch(console.error);
  }, [regions, areas]);

  const toggle = (list: string[], setList: (v: string[]) => void, item: string) => {
    if (list.includes(item)) {
      if (list.length > 1) setList(list.filter((x) => x !== item));
    } else {
      setList([...list, item]);
    }
  };

  return (
    <div>
      <div className="page-header">
        <h2>{lang === "es" ? "Dashboard Epidemiológico Materno-Neonatal" : "Maternal-Neonatal Epidemiological Dashboard"}</h2>
        <p>{lang === "es" ? "Vigilancia poblacional de desenlaces observables y gradientes socioeconómicos." : "Population surveillance of observable outcomes and socioeconomic gradients."}</p>
      </div>

      <div className="card" style={{ marginBottom: 16, display: "flex", flexWrap: "wrap", gap: 18, alignItems: "center" }}>
        <div>
          <strong style={{ fontSize: "0.82rem", marginRight: 8 }}>{lang === "es" ? "Regiones:" : "Regions:"}</strong>
          {REGIONS.map((r) => (
            <button
              key={r}
              className={`tab-btn ${regions.includes(r) ? "active" : ""}`}
              style={{ marginRight: 6, padding: "4px 10px" }}
              onClick={() => toggle(regions, setRegions, r)}
            >
              {r}
            </button>
          ))}
        </div>
        <div>
          <strong style={{ fontSize: "0.82rem", marginRight: 8 }}>{lang === "es" ? "Área:" : "Area:"}</strong>
          {AREAS.map((a) => (
            <button
              key={a}
              className={`tab-btn ${areas.includes(a) ? "active" : ""}`}
              style={{ marginRight: 6, padding: "4px 10px" }}
              onClick={() => toggle(areas, setAreas, a)}
            >
              {a}
            </button>
          ))}
        </div>
      </div>

      <div className="grid grid-5" style={{ marginBottom: 16 }}>
        <div className="card"><div className="stat-label">Registros</div><div className="stat-value">{data?.kpis.total_records.toLocaleString() ?? "—"}</div></div>
        <div className="card"><div className="stat-label">Riesgo Compuesto</div><div className="stat-value">{data ? `${data.kpis.composite_risk_pct}%` : "—"}</div></div>
        <div className="card"><div className="stat-label">Bajo Peso (&lt;2500g)</div><div className="stat-value">{data ? `${data.kpis.low_birth_weight_pct}%` : "—"}</div></div>
        <div className="card"><div className="stat-label">Pretérmino (&lt;37s)</div><div className="stat-value">{data ? `${data.kpis.preterm_pct}%` : "—"}</div></div>
        <div className="card"><div className="stat-label">CPN Inadecuado (&lt;6)</div><div className="stat-value">{data ? `${data.kpis.inadequate_cpn_pct}%` : "—"}</div></div>
      </div>

      <div className="tabs">
        <button className={`tab-btn ${tab === "demog" ? "active" : ""}`} onClick={() => setTab("demog")}>Demografía y Riqueza</button>
        <button className={`tab-btn ${tab === "outcomes" ? "active" : ""}`} onClick={() => setTab("outcomes")}>Desenlaces Neonatales</button>
        <button className={`tab-btn ${tab === "who" ? "active" : ""}`} onClick={() => setTab("who")}>Contexto Macro OMS</button>
      </div>

      {data && tab === "demog" && (
        <div className="grid grid-2">
          <ChartCard title="Distribución de Edad Materna (Urbana vs Rural)" filename="fig_edad_materna">
            <GroupedHistogramSvg data={data.age_histogram} xLabel="Edad materna (años)" />
          </ChartCard>
          <ChartCard title="Riesgo Compuesto por Quintil de Riqueza" filename="fig_riesgo_quintil">
            <BarChartSvg data={data.wealth_risk} labelKey="quintile" valueKey="risk_pct" color="#dc2626" unit="%" />
          </ChartCard>
        </div>
      )}

      {data && tab === "outcomes" && (
        <div className="grid grid-2">
          <DataTableCard
            title="Peso al Nacer por Región y Área (gramos)"
            filename="tabla_peso_nacer_region"
            columns={["Región", "Área", "Media (g)", "Mediana (g)", "Q1–Q3"]}
            rows={data.birth_weight_by_region.map((r) => [r.region, r.area, r.mean_g, r.median_g, `${r.q1_g}–${r.q3_g}`])}
          />
          <ChartCard title="Parto Pretérmino según Anemia Gestacional" filename="fig_anemia_pretermino">
            <BarChartSvg data={data.anemia_preterm} labelKey="anemia" valueKey="preterm_pct" color="#d97706" unit="%" />
          </ChartCard>
        </div>
      )}

      {data && tab === "who" && (
        <div className="grid grid-2">
          <ChartCard title="Razón de Mortalidad Materna (OMS x 100k nacidos vivos)" filename="fig_oms_rmm">
            <MultiCurveSvg
              series={{ "RMM Perú": data.who_trends.map((w) => ({ x: w.year, y: w.mmr_per_100k })) }}
              xLabel="Año"
              yLabel="RMM (x 100k)"
              xMin={2000}
              xMax={2023}
              yMin={50}
              yMax={150}
            />
          </ChartCard>
          <ChartCard title="Cobertura de Parto Institucional (%)" filename="fig_oms_parto_institucional">
            <MultiCurveSvg
              series={{ "Cobertura (%)": data.who_trends.map((w) => ({ x: w.year, y: w.institutional_birth_pct })) }}
              xLabel="Año"
              yLabel="%"
              xMin={2000}
              xMax={2023}
              yMin={50}
              yMax={100}
            />
          </ChartCard>
        </div>
      )}
    </div>
  );
}
