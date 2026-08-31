import React from "react";

export default function ModelMetrics({ metrics }) {
  const fraud = metrics?.fraud?.advanced_model || {};
  const baseline = metrics?.fraud?.baseline_model || {};
  const market = metrics?.market || {};
  const lob = metrics?.lob || {};
  const rows = [
    ["Fraud advanced", fraud.roc_auc, fraud.pr_auc, fraud?.recall_at_5pct_fpr?.recall],
    ["Fraud baseline", baseline.roc_auc, baseline.pr_auc, baseline.f1],
    ["Market vol-spike", market.holdout?.roc_auc, market.holdout?.pr_auc, market.walk_forward?.pr_auc_mean],
    ["LOB skill", lob.accuracy, lob.f1_macro, lob?.risk_skill?.directional_hit_rate]
  ];

  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Model metrics</h2>
        <span>{metrics?.fraud?.primary_model || "comparison"}</span>
      </div>
      <div className="metric-table">
        <div className="metric-row metric-header">
          <span>Model</span>
          <span>ROC-AUC</span>
          <span>PR-AUC</span>
          <span>Op. point</span>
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
        Graph ablation PR-AUC delta: {format(metrics?.fraud?.ablation?.pr_auc_delta)}. Version{" "}
        {metrics?.fraud?.model_version || "n/a"}.
      </p>
    </section>
  );
}

function format(value) {
  return typeof value === "number" ? value.toFixed(3) : "n/a";
}
