import React from "react";

export default function MarketPanel({ market, metrics }) {
  const state = market || {};
  const scenarios = state.stress_scenarios || [];
  const micro = state.microstructure || {};
  return (
    <section className="workspace-grid">
      <article className="panel">
        <div className="panel-heading">
          <h2>Market state</h2>
          <span>{state.symbol || "no symbol"}</span>
        </div>
        <p className="panel-note">Risk diagnostics only. QuantRiskOS does not execute trades or report PnL.</p>
        <div className="graph-stats">
          <div>
            <small>Close</small>
            <strong>{fmt(state.close, 2)}</strong>
          </div>
          <div>
            <small>Vol spike prob</small>
            <strong>{fmt(state.short_horizon_vol_spike_prob, 3)}</strong>
          </div>
          <div>
            <small>Vol state</small>
            <strong>{state.volatility_state ?? "n/a"}</strong>
          </div>
          <div>
            <small>Liquidity state</small>
            <strong>{state.liquidity_state ?? "n/a"}</strong>
          </div>
        </div>
        <p className="panel-note">As of {state.as_of || "untrained"} · origin {state.depth_provenance?.origin || "n/a"}</p>
      </article>
      <article className="panel">
        <div className="panel-heading">
          <h2>Spread / depth / imbalance</h2>
          <span>public book snapshot</span>
        </div>
        <div className="metric-table">
          {[
            ["Spread", micro.spread],
            ["Mid", micro.mid_price],
            ["Order imbalance", micro.order_imbalance],
            ["Depth imbalance", micro.depth_imbalance],
            ["Bid depth", micro.bid_depth],
            ["Ask depth", micro.ask_depth]
          ].map(([label, value]) => (
            <div className="metric-row" key={label}>
              <strong>{label}</strong>
              <span>{fmt(value, 4)}</span>
              <span />
              <span />
            </div>
          ))}
        </div>
      </article>
      <article className="panel wide-panel">
        <div className="panel-heading">
          <h2>Stress scenarios</h2>
          <span>counterfactual states</span>
        </div>
        <div className="metric-table">
          <div className="metric-row metric-header">
            <span>Scenario</span>
            <span>Risk index</span>
            <span>Vol</span>
            <span>Spread</span>
          </div>
          {scenarios.map((row) => (
            <div className="metric-row" key={row.scenario}>
              <strong>{row.scenario}</strong>
              <span>{fmt(row.risk_index, 3)}</span>
              <span>{fmt(row.stressed_realized_vol, 4)}</span>
              <span>{fmt(row.stressed_spread, 4)}</span>
            </div>
          ))}
        </div>
        <p className="panel-note">
          Walk-forward PR-AUC mean: {fmt(metrics?.walk_forward?.pr_auc_mean, 3)} · tail score lift{" "}
          {fmt(metrics?.tail_events?.score_lift_on_tail, 3)}
        </p>
      </article>
    </section>
  );
}

function fmt(value, digits = 3) {
  return typeof value === "number" && Number.isFinite(value) ? value.toFixed(digits) : "n/a";
}
