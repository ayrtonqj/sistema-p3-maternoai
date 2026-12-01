import { useEffect, useState } from "react";
import { CpnPage } from "./pages/CpnPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { DashboardPage } from "./pages/DashboardPage";
import { HomePage } from "./pages/HomePage";
import { ReportsPage } from "./pages/ReportsPage";
import { TerritorialPage } from "./pages/TerritorialPage";
import { TrainingPage } from "./pages/TrainingPage";
import { VulnerabilityPage } from "./pages/VulnerabilityPage";
import { XaiPage } from "./pages/XaiPage";

const NAV_ITEMS = [
  { id: "home", es: "Inicio / Resumen", en: "Home / Overview" },
  { id: "dashboard", es: "01 Dashboard Clínico", en: "01 Clinical Dashboard" },
  { id: "cpn", es: "02 Controles Prenatales", en: "02 Prenatal Visits" },
  { id: "vulnerabilidad", es: "03 Riesgo Individual", en: "03 Individual Risk" },
  { id: "comparacion", es: "04 Comparación M1–M5", en: "04 Model Comparison" },
  { id: "xai", es: "05 Explicabilidad SHAP", en: "05 SHAP Explainability" },
  { id: "territorial", es: "06 Equidad Territorial", en: "06 Territorial Fairness" },
  { id: "reportes", es: "07 Reportes & Export", en: "07 Reports & Export" },
  { id: "entrenamiento", es: "08 Entrenamiento Optuna", en: "08 Optuna Training" },
];

export function App() {
  const [active, setActive] = useState("home");
  const [lang, setLang] = useState<"es" | "en">("es");
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  return (
    <div className="layout">
      <aside className="sidebar">
        <div className="brand">
          <h1>MaternoAI (INV-03)</h1>
          <p>FastAPI + React | TRIPOD+AI</p>
        </div>

        <nav className="nav-list">
          {NAV_ITEMS.map((item) => (
            <button
              key={item.id}
              className={`nav-btn ${active === item.id ? "active" : ""}`}
              onClick={() => setActive(item.id)}
            >
              {lang === "es" ? item.es : item.en}
            </button>
          ))}
        </nav>

        <div className="sidebar-controls">
          <button className="pill-btn" onClick={() => setLang((l) => (l === "es" ? "en" : "es"))}>
            {lang === "es" ? "Idioma: ES" : "Lang: EN"}
          </button>
          <button className="pill-btn" onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}>
            {theme === "light" ? "Modo: Claro" : "Mode: Dark"}
          </button>
        </div>
      </aside>

      <main className="main-content">
        {active === "home" && <HomePage lang={lang} onNavigate={setActive} />}
        {active === "dashboard" && <DashboardPage lang={lang} />}
        {active === "cpn" && <CpnPage />}
        {active === "vulnerabilidad" && <VulnerabilityPage />}
        {active === "comparacion" && <ComparisonPage />}
        {active === "xai" && <XaiPage />}
        {active === "territorial" && <TerritorialPage />}
        {active === "reportes" && <ReportsPage />}
        {active === "entrenamiento" && <TrainingPage />}
      </main>
    </div>
  );
}

export default App;
