import React from "react";

export default function Dashboard({ summary, drift }) {
  const alerts = drift?.checks?.alerts || [];
  return (
    <section className="summary-band">
      <div className="summary-grid">
        {summary.map((item) => {
          const Icon = item.icon;
          return (
            <article className="metric-card" key={item.label}>
              <div className="metric-icon">
                <Icon size={18} />
              </div>
              <div>
                <p>{item.label}</p>
                <strong>{item.value}</strong>
              </div>
            </article>
          );
        })}
      </div>
      <div className="drift-strip">
        <span className={alerts.length ? "dot alert" : "dot"} />
        {alerts.length ? alerts[0] : "No active drift alerts from the latest feature reference check"}
      </div>
    </section>
  );
}

