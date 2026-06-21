import React from "react";

export default function ModelMetrics({ metrics }) {
  const fraud = metrics?.fraud?.advanced_model || {};
  const baseline = metrics?.fraud?.baseline_model || {};
  const lob = metrics?.lob || {};
  const rows = [
    ["Fraud advanced", fraud.roc_auc, fraud.pr_auc, fraud.recall],
    ["Fraud baseline", baseline.roc_auc, baseline.pr_auc, baseline.recall],
    ["LOB next move", lob.accuracy, lob.f1_macro, lob?.backtest?.annualized_sharpe]
  ];

  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Model Metrics</h2>
        <span>{metrics?.fraud?.primary_model || "model comparison"}</span>
      </div>
      <div className="metric-table">
        <div className="metric-row metric-header">
          <span>Model</span>
          <span>Metric 1</span>
          <span>Metric 2</span>
          <span>Metric 3</span>
        </div>
        {rows.map((row) => (
          <div className="metric-row" key={row[0]}>
            <strong>{row[0]}</strong>
            <span>{format(row[1])}</span>
            <span>{format(row[2])}</span>
            <span>{format(row[3])}</span>
          </div>
        ))}
      </div>
      <p className="panel-note">
        Graph ablation PR AUC delta: {format(metrics?.fraud?.ablation?.pr_auc_delta)}
      </p>
    </section>
  );
}

function format(value) {
  return typeof value === "number" ? value.toFixed(3) : "n/a";
}

