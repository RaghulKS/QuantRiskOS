const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

const mockAccounts = [
  { account_id: "A000421", risk_score: 0.94, risk_band: "high", top_reason: "shared device fraud-ring exposure" },
  { account_id: "A001338", risk_score: 0.88, risk_band: "high", top_reason: "circular transaction flow" },
  { account_id: "A000905", risk_score: 0.81, risk_band: "high", top_reason: "high transaction velocity" },
  { account_id: "A003112", risk_score: 0.72, risk_band: "high", top_reason: "abnormal amount pattern" }
];

const mockMetrics = {
  fraud: {
    primary_model: "fraud_random_forest",
    advanced_model: { roc_auc: 0.91, pr_auc: 0.78, precision: 0.62, recall: 0.74, f1: 0.68 },
    baseline_model: { roc_auc: 0.84, pr_auc: 0.62, precision: 0.48, recall: 0.68, f1: 0.56 },
    ablation: { pr_auc_delta: 0.11 }
  },
  lob: {
    model_type: "deep_lob_conv_lstm",
    accuracy: 0.57,
    f1_macro: 0.51,
    backtest: { total_return: 0.032, annualized_sharpe: 1.42, max_drawdown: -0.018 }
  }
};

const mockExplanation = {
  account_id: "A000421",
  risk_score: 0.94,
  reason_codes: [
    "transaction velocity reached 8.0 transfers in an hour",
    "shared device exposure linked 7 accounts",
    "recent transfer graph contains circular flow evidence"
  ],
  top_features: [
    { feature: "shared_device_count", value: 7, importance: 0.21 },
    { feature: "velocity_1h", value: 8, importance: 0.17 },
    { feature: "pagerank", value: 0.008, importance: 0.13 }
  ],
  graph_evidence: {
    component_size: 184,
    suspicious_neighbor_count: 3,
    has_cycle_evidence: true,
    neighbors: [
      { account_id: "A002102", edge_amount: 12044.2, edge_count: 4, is_known_fraud: true },
      { account_id: "A004410", edge_amount: 8391.1, edge_count: 2, is_known_fraud: false }
    ]
  },
  narrative:
    "Account A000421 received a risk score of 0.940. It was flagged because computed velocity, shared-device exposure, and circular graph evidence were elevated."
};

const mockDrift = {
  status: "stable",
  checks: {
    rows: 7142,
    prediction_score_distribution: { mean_score: 0.22, p95_score: 0.76, alert_volume_65pct: 381 },
    alerts: []
  }
};

async function getJson(path, fallback) {
  try {
    const response = await fetch(`${API_BASE}${path}`);
    if (!response.ok) throw new Error(`${response.status}`);
    return await response.json();
  } catch {
    return fallback;
  }
}

export async function fetchRiskAccounts() {
  return getJson("/risk/accounts?limit=12", mockAccounts);
}

export async function fetchMetrics() {
  return getJson("/metrics/models", mockMetrics);
}

export async function fetchExplanation(accountId) {
  return getJson(`/explain/account/${accountId}`, { ...mockExplanation, account_id: accountId });
}

export async function fetchDrift() {
  return getJson("/monitoring/drift", mockDrift);
}

export async function fetchReport(accountId) {
  return getJson(`/reports/account/${accountId}`, {
    account_id: accountId,
    report_path: `artifacts/reports/account_${accountId}.md`,
    format: "markdown"
  });
}

