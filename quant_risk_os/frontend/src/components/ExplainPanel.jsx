import React from "react";

export default function ExplainPanel({ explanation }) {
  return (
    <section className="panel wide-panel">
      <div className="panel-heading">
        <h2>Explanation</h2>
        <span>{explanation?.account_id || "account"}</span>
      </div>
      <p className="narrative">{explanation?.narrative || "No explanation loaded."}</p>
      <div className="reason-grid">
        {(explanation?.reason_codes || []).map((reason) => (
          <div className="reason" key={reason}>
            {reason}
          </div>
        ))}
      </div>
      <div className="feature-bars">
        {(explanation?.top_features || []).map((item) => (
          <div className="feature-bar" key={item.feature}>
            <span>{item.feature}</span>
            <div>
              <i style={{ width: `${Math.min(100, item.importance * 400)}%` }} />
            </div>
            <strong>{Number(item.value).toFixed(2)}</strong>
          </div>
        ))}
      </div>
    </section>
  );
}

