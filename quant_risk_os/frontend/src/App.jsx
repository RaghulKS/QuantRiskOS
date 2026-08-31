import React, { useEffect, useState } from "react";
import { Activity, Database, FileText, Network, ShieldAlert, LineChart } from "lucide-react";
import {
  fetchAlerts,
  fetchCatalog,
  fetchDrift,
  fetchExplanation,
  fetchHealth,
  fetchMarketState,
  fetchMetrics,
  fetchRegistry,
  fetchReport,
  fetchRiskAccounts
} from "./api";
import Dashboard from "./components/Dashboard";
import ExplainPanel from "./components/ExplainPanel";
import GraphPanel from "./components/GraphPanel";
import ModelMetrics from "./components/ModelMetrics";
import ReportPanel from "./components/ReportPanel";
import RiskTable from "./components/RiskTable";
import AlertsPanel from "./components/AlertsPanel";
import MarketPanel from "./components/MarketPanel";
import RegistryPanel from "./components/RegistryPanel";
import AccountHistory from "./components/AccountHistory";
import "./styles.css";

const TABS = [
  { id: "fraud", label: "Transaction risk" },
  { id: "market", label: "Market / liquidity" },
  { id: "alerts", label: "Ranked alerts" },
  { id: "governance", label: "Model governance" }
];

export default function App() {
  const [tab, setTab] = useState("fraud");
  const [health, setHealth] = useState(null);
  const [accounts, setAccounts] = useState([]);
  const [selectedAccount, setSelectedAccount] = useState("");
  const [metrics, setMetrics] = useState({});
  const [explanation, setExplanation] = useState(null);
  const [drift, setDrift] = useState(null);
  const [report, setReport] = useState(null);
  const [alerts, setAlerts] = useState([]);
  const [market, setMarket] = useState(null);
  const [registry, setRegistry] = useState({ models: [], datasets: [] });
  const [catalog, setCatalog] = useState([]);

  useEffect(() => {
    async function load() {
      const [healthRow, riskRows, metricRows, driftRows, alertRows, marketRow, registryRow, catalogRow] =
        await Promise.all([
          fetchHealth(),
          fetchRiskAccounts(),
          fetchMetrics(),
          fetchDrift(),
          fetchAlerts(),
          fetchMarketState(),
          fetchRegistry(),
          fetchCatalog()
        ]);
      setHealth(healthRow);
      setAccounts(riskRows || []);
      setMetrics(metricRows || {});
      setDrift(driftRows);
      setAlerts(alertRows || []);
      setMarket(marketRow);
      setRegistry(registryRow || { models: [], datasets: [] });
      setCatalog(catalogRow?.datasets || []);
      const initial = riskRows?.[0]?.account_id || "";
      setSelectedAccount(initial);
      if (initial) {
        setExplanation(await fetchExplanation(initial));
        setReport(await fetchReport(initial));
      }
    }
    load();
  }, []);

  async function handleSelect(accountId) {
    setSelectedAccount(accountId);
    setExplanation(await fetchExplanation(accountId));
    setReport(await fetchReport(accountId));
  }

  const fraudMetrics = metrics?.fraud?.advanced_model || {};
  const marketHoldout = metrics?.market?.holdout || {};
  const summary = [
    { label: "Flagged entities", value: (alerts.length || accounts.length).toString(), icon: ShieldAlert },
    {
      label: "Avg account score",
      value: accounts.length
        ? (accounts.reduce((sum, row) => sum + row.risk_score, 0) / accounts.length).toFixed(2)
        : "n/a",
      icon: Activity
    },
    { label: "Fraud PR-AUC", value: formatMetric(fraudMetrics.pr_auc), icon: Database },
    { label: "Vol-spike PR-AUC", value: formatMetric(marketHoldout.pr_auc), icon: LineChart }
  ];

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">QuantRiskOS</p>
          <h1>Financial risk & anomaly intelligence</h1>
          <p className="subtitle">
            Calibrated fraud and market-stress scores with evidence. This console does not execute trades.
          </p>
        </div>
        <div className="status-stack">
          <div className="status-pill">
            <FileText size={16} />
            {health?.status === "ok" ? `API ${health.model_version}` : "API offline — empty states only"}
          </div>
          <div className="status-pill">
            <Network size={16} />
            Drift: {drift?.status || "n/a"}
          </div>
        </div>
      </header>

      <Dashboard summary={summary} drift={drift} />

      <nav className="tab-row">
        {TABS.map((item) => (
          <button
            key={item.id}
            className={`tab ${tab === item.id ? "active" : ""}`}
            onClick={() => setTab(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {tab === "fraud" && (
        <section className="workspace-grid">
          <RiskTable accounts={accounts} selectedAccount={selectedAccount} onSelect={handleSelect} />
          <ModelMetrics metrics={metrics} />
          <GraphPanel evidence={explanation?.graph_evidence} />
          <ExplainPanel explanation={explanation} />
          <AccountHistory accountId={selectedAccount} />
          <ReportPanel report={report} accountId={selectedAccount} />
        </section>
      )}

      {tab === "market" && <MarketPanel market={market} metrics={metrics?.market} />}
      {tab === "alerts" && <AlertsPanel alerts={alerts} />}
      {tab === "governance" && (
        <RegistryPanel registry={registry} catalog={catalog} drift={drift} metrics={metrics} />
      )}
    </main>
  );
}

function formatMetric(value) {
  return typeof value === "number" ? value.toFixed(3) : "n/a";
}
