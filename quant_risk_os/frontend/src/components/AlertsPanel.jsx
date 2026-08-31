import React from "react";

export default function AlertsPanel({ alerts }) {
  return (
    <section className="workspace-grid">
      <article className="panel wide-panel">
        <div className="panel-heading">
          <h2>Ranked alerts</h2>
          <span>{alerts?.length || 0} open</span>
        </div>
        {!alerts?.length && <p className="panel-note">Train fraud and market models to populate alerts.</p>}
        <div className="alert-list">
          {(alerts || []).map((item) => (
            <div className="alert-row" key={item.alert_id}>
              <div>
                <strong>{item.entity_id}</strong>
                <small>
                  {item.domain} · {item.entity_type} · origin {item.data_origin}
                </small>
                <p>{item.reason}</p>
              </div>
              <div className="alert-meta">
                <span className={`band ${item.risk_band}`}>{item.risk_band}</span>
                <span>{Number(item.risk_score).toFixed(3)}</span>
                <small>conf {Number(item.confidence).toFixed(2)}</small>
                <small>{item.model_version}</small>
              </div>
            </div>
          ))}
        </div>
      </article>
    </section>
  );
}
