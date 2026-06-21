import React, { useEffect, useState } from "react";
import { Activity, Database, FileText, Network, ShieldAlert } from "lucide-react";
import { fetchDrift, fetchExplanation, fetchMetrics, fetchReport, fetchRiskAccounts } from "./api";
import Dashboard from "./components/Dashboard";
import ExplainPanel from "./components/ExplainPanel";
import GraphPanel from "./components/GraphPanel";
import ModelMetrics from "./components/ModelMetrics";
import ReportPanel from "./components/ReportPanel";
import RiskTable from "./components/RiskTable";
import "./styles.css";

export default function App() {
  const [accounts, setAccounts] = useState([]);
  const [selectedAccount, setSelectedAccount] = useState("A000421");
  const [metrics, setMetrics] = useState({});
  const [explanation, setExplanation] = useState(null);
  const [drift, setDrift] = useState(null);
  const [report, setReport] = useState(null);

  useEffect(() => {
    async function load() {
      const [riskRows, metricRows, driftRows] = await Promise.all([
        fetchRiskAccounts(),
        fetchMetrics(),
        fetchDrift()
      ]);
      setAccounts(riskRows);
      setMetrics(metricRows);
      setDrift(driftRows);
      const initial = riskRows[0]?.account_id || selectedAccount;
      setSelectedAccount(initial);
      setExplanation(await fetchExplanation(initial));
      setReport(await fetchReport(initial));
    }
    load();
  }, []);

  async function handleSelect(accountId) {
    setSelectedAccount(accountId);
    setExplanation(await fetchExplanation(accountId));
    setReport(await fetchReport(accountId));
  }

  const fraudMetrics = metrics?.fraud?.advanced_model || {};
  const summary = [
    { label: "Flagged Accounts", value: accounts.length, icon: ShieldAlert },
    {
      label: "Avg Risk Score",
      value: accounts.length
        ? (accounts.reduce((sum, row) => sum + row.risk_score, 0) / accounts.length).toFixed(2)
        : "0.00",
      icon: Activity
    },
    { label: "Fraud PR AUC", value: formatMetric(fraudMetrics.pr_auc), icon: Database },
    { label: "Drift Status", value: drift?.status || "unknown", icon: Network }
  ];

  return (
    <main className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">QuantRiskOS</p>
          <h1>Financial ML Risk Console</h1>
        </div>
        <div className="status-pill">
          <FileText size={16} />
          Model governance active
        </div>
      </header>

      <Dashboard summary={summary} drift={drift} />

      <section className="workspace-grid">
        <RiskTable accounts={accounts} selectedAccount={selectedAccount} onSelect={handleSelect} />
        <ModelMetrics metrics={metrics} />
        <GraphPanel evidence={explanation?.graph_evidence} />
        <ExplainPanel explanation={explanation} />
        <ReportPanel report={report} accountId={selectedAccount} />
      </section>
    </main>
  );
}

function formatMetric(value) {
  return typeof value === "number" ? value.toFixed(2) : "n/a";
}

