from __future__ import annotations

from typing import Any


def summarize_computed_evidence(explanation: dict[str, Any], metrics: dict[str, Any] | None = None) -> str:
    metrics = metrics or {}
    recall = metrics.get("recall", metrics.get("advanced_model", {}).get("recall"))
    precision = metrics.get("precision", metrics.get("advanced_model", {}).get("precision"))
    metric_text = ""
    if recall is not None and precision is not None:
        metric_text = f" Current validation recall is {float(recall):.3f} and precision is {float(precision):.3f}."

    reasons = "; ".join(explanation.get("reason_codes", [])[:3])
    return (
        f"Analyst summary for {explanation['account_id']}: risk score "
        f"{explanation['risk_score']:.3f}. Primary computed evidence: {reasons}."
        f"{metric_text} The assistant is summarizing model outputs only and is not producing a prediction."
    )

