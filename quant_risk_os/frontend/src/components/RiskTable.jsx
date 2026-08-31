import React from "react";

export default function RiskTable({ accounts, selectedAccount, onSelect }) {
  return (
    <section className="panel table-panel">
      <div className="panel-heading">
        <h2>Top Risk Accounts</h2>
        <span>{accounts.length} accounts</span>
      </div>
      <div className="risk-table">
        <div className="risk-row risk-header">
          <span>Account</span>
          <span>Score</span>
          <span>Band</span>
        </div>
        {accounts.map((row) => (
          <button
            className={`risk-row ${row.account_id === selectedAccount ? "selected" : ""}`}
            key={row.account_id}
            onClick={() => onSelect(row.account_id)}
          >
            <span>
              <strong>{row.account_id}</strong>
              <small>
                {row.top_reason || "no reason"}
                {row.confidence != null ? ` · conf ${Number(row.confidence).toFixed(2)}` : ""}
              </small>
            </span>
            <span>{row.risk_score.toFixed(3)}</span>
            <span className={`band ${row.risk_band}`}>{row.risk_band}</span>
          </button>
        ))}
      </div>
    </section>
  );
}

