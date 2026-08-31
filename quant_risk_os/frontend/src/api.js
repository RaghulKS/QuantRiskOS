const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

async function getJson(path, fallback = null) {
  try {
    const response = await fetch(`${API_BASE}${path}`);
    if (!response.ok) throw new Error(`${response.status}`);
    return await response.json();
  } catch {
    return fallback;
  }
}

export async function fetchHealth() {
  return getJson("/health", { status: "offline", transactions: 0, lob_events: 0, market_bars: 0, model_version: "n/a" });
}

export async function fetchRiskAccounts() {
  return getJson("/risk/accounts?limit=20", []);
}

export async function fetchAccountDetail(accountId) {
  return getJson(`/risk/account/${accountId}`, null);
}

export async function fetchMetrics() {
  return getJson("/metrics/models", {});
}

export async function fetchExplanation(accountId) {
  return getJson(`/explain/account/${accountId}`, null);
}

export async function fetchDrift() {
  return getJson("/monitoring/drift", { status: "unknown", checks: {} });
}

export async function fetchReport(accountId) {
  return getJson(`/reports/account/${accountId}`, null);
}

export async function fetchAlerts() {
  return getJson("/alerts?limit=30", []);
}

export async function fetchMarketState() {
  return getJson("/market/state", { status: "untrained", does_not_execute_trades: true });
}

export async function fetchRegistry() {
  return getJson("/registry", { models: [], datasets: [] });
}

export async function fetchCatalog() {
  return getJson("/data/catalog", { datasets: [] });
}
