from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from app.services.analyst_assistant import summarize_computed_evidence
from app.services.explainability import explain_account


def generate_account_report(
    account_id: str,
    features: pd.DataFrame,
    predictions: pd.DataFrame,
    transactions: pd.DataFrame,
    metrics: dict[str, Any],
    importance: list[dict[str, Any]],
    report_dir: Path,
) -> Path:
    report_dir.mkdir(parents=True, exist_ok=True)
    explanation = explain_account(account_id, features, predictions, transactions, importance)
    account_tx = transactions.loc[transactions["sender_account_id"] == account_id]
    pattern_counts = account_tx["pattern"].value_counts().head(5).to_dict() if not account_tx.empty else {}
    assistant_summary = summarize_computed_evidence(explanation, metrics.get("advanced_model", metrics))

    top_features = "\n".join(
        f"- {item['feature']}: value={item['value']:.4f}, importance={item['importance']:.4f}"
        for item in explanation["top_features"]
    )
    neighbors = "\n".join(
        f"- {item['account_id']}: amount={item['edge_amount']:.2f}, edge_count={item['edge_count']}, "
        f"known_fraud={item['is_known_fraud']}"
        for item in explanation["graph_evidence"].get("neighbors", [])[:8]
    )
    patterns = "\n".join(f"- {name}: {count}" for name, count in pattern_counts.items()) or "- None observed"

    content = f"""# QuantRiskOS Account Risk Report: {account_id}

## Case Summary

- Account: {account_id}
- Risk score: {explanation['risk_score']:.4f}
- Transaction count: {len(account_tx)}
- Observed fraud transactions: {int(account_tx['is_fraud'].sum()) if not account_tx.empty else 0}

## Risk Reason Codes

{chr(10).join(f"- {reason}" for reason in explanation['reason_codes'])}

## Top Features

{top_features or "- Feature attribution was unavailable."}

## Graph Evidence

- Component size: {explanation['graph_evidence'].get('component_size', 0)}
- Suspicious neighbors: {explanation['graph_evidence'].get('suspicious_neighbor_count', 0)}
- Circular flow evidence: {explanation['graph_evidence'].get('has_cycle_evidence', False)}

{neighbors or "- No graph neighbors found."}

## Similar Suspicious Patterns

{patterns}

## Model Metrics

- ROC AUC: {metrics.get('advanced_model', {}).get('roc_auc', metrics.get('roc_auc', 'n/a'))}
- PR AUC: {metrics.get('advanced_model', {}).get('pr_auc', metrics.get('pr_auc', 'n/a'))}
- Recall: {metrics.get('advanced_model', {}).get('recall', metrics.get('recall', 'n/a'))}
- Precision: {metrics.get('advanced_model', {}).get('precision', metrics.get('precision', 'n/a'))}

## Analyst Assistant Summary

{assistant_summary}

## Recommended Next Review Step

Review device reuse, high-risk merchant exposure, and graph paths to previously flagged accounts before account action.

## Limitations

- Data is synthetic and designed for portfolio demonstration, not production decisioning.
- Scores reflect model and feature behavior over generated data only.
- Graph evidence is descriptive and should be reviewed with transaction-level context.
"""
    path = report_dir / f"account_{account_id}.md"
    path.write_text(content, encoding="utf-8")
    return path

