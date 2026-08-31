import React from "react";

export default function RegistryPanel({ registry, catalog, drift, metrics }) {
  const models = registry?.models || [];
  const datasets = catalog?.length ? catalog : registry?.datasets || [];
  return (
    <section className="workspace-grid">
      <article className="panel wide-panel">
        <div className="panel-heading">
          <h2>Model registry</h2>
          <span>{models.length} versions</span>
        </div>
        <div className="metric-table">
          <div className="metric-row metric-header">
            <span>Model</span>
            <span>Domain</span>
            <span>Origin</span>
            <span>Status</span>
          </div>
          {models.map((row) => (
            <div className="metric-row" key={`${row.model_name}-${row.model_version}`}>
              <strong>
                {row.model_name} {row.model_version}
              </strong>
              <span>{row.domain || "n/a"}</span>
              <span>{row.data_origin || "n/a"}</span>
              <span>{row.approval_status}</span>
            </div>
          ))}
        </div>
        <p className="panel-note">Drift {drift?.status || "n/a"} · PSI alerts {(drift?.checks?.alerts || []).length}</p>
      </article>
      <article className="panel">
        <div className="panel-heading">
          <h2>Data provenance</h2>
          <span>real vs synthetic</span>
        </div>
        {(datasets || []).map((item) => (
          <div className="reason" key={item.dataset_id || item.name}>
            <strong>{item.name}</strong>
            <p>
              {item.origin} · graph {item.graph_supported ? "yes" : "no"}
            </p>
          </div>
        ))}
      </article>
      <article className="panel">
        <div className="panel-heading">
          <h2>Calibration / cost</h2>
          <span>fraud advanced</span>
        </div>
        <p className="panel-note">
          Brier {fmt(metrics?.fraud?.advanced_model?.calibration?.brier_score)} · cost net value{" "}
          {fmt(metrics?.fraud?.advanced_model?.cost_optimized?.net_value, 0)} · recall@5% FPR{" "}
          {fmt(metrics?.fraud?.advanced_model?.recall_at_5pct_fpr?.recall)}
        </p>
        <p className="panel-note">
          Transaction ULB PR-AUC {fmt(metrics?.transaction_fraud?.advanced_model?.pr_auc)} · market holdout PR-AUC{" "}
          {fmt(metrics?.market?.holdout?.pr_auc)}
        </p>
      </article>
    </section>
  );
}

function fmt(value, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}
