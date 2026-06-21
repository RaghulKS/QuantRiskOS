import React from "react";

export default function GraphPanel({ evidence }) {
  const neighbors = evidence?.neighbors || [];
  return (
    <section className="panel">
      <div className="panel-heading">
        <h2>Graph Evidence</h2>
        <span>component {evidence?.component_size || 0}</span>
      </div>
      <div className="graph-stats">
        <div>
          <small>Suspicious neighbors</small>
          <strong>{evidence?.suspicious_neighbor_count || 0}</strong>
        </div>
        <div>
          <small>Cycle evidence</small>
          <strong>{evidence?.has_cycle_evidence ? "yes" : "no"}</strong>
        </div>
      </div>
      <div className="neighbor-list">
        {neighbors.map((item) => (
          <div className="neighbor" key={item.account_id}>
            <span>{item.account_id}</span>
            <strong>${Math.round(item.edge_amount).toLocaleString()}</strong>
            <em>{item.is_known_fraud ? "known fraud" : `${item.edge_count} edges`}</em>
          </div>
        ))}
      </div>
    </section>
  );
}

