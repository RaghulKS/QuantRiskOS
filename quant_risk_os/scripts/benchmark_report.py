from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import ensure_runtime_dirs


def _load(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    settings = ensure_runtime_dirs()
    fraud = _load(settings.artifact_dir / "fraud_metrics.json")
    tx = _load(settings.artifact_dir / "transaction_fraud_metrics.json")
    market = _load(settings.artifact_dir / "market_metrics.json")
    lob = _load(settings.artifact_dir / "lob_metrics.json")
    lines = [
        "# QuantRiskOS benchmark report",
        "",
        "This report summarizes holdout metrics from the latest local training run.",
        "It is not a live trading track record and does not contain executed PnL.",
        "",
        "## A. Transaction / fraud risk",
        "",
        _section("Account-network (synthetic graph dataset)", fraud.get("advanced_model", fraud)),
        _section("ULB-style transaction scoring", tx.get("advanced_model", tx)),
        "",
        "## B. Market / liquidity risk",
        "",
        _section("Short-horizon vol-spike (walk-forward holdout)", market.get("holdout", market)),
        f"- Walk-forward PR-AUC mean: `{market.get('walk_forward', {}).get('pr_auc_mean', 'n/a')}`",
        f"- Tail-event score lift: `{market.get('tail_events', {}).get('score_lift_on_tail', 'n/a')}`",
        "",
        "## LOB sequence diagnostic (synthetic depth)",
        "",
        f"- Accuracy: `{lob.get('accuracy', 'n/a')}`",
        f"- Directional hit rate: `{((lob.get('risk_skill') or {}).get('directional_hit_rate', 'n/a'))}`",
        "",
        "## Data provenance",
        "",
        f"- Account network origin: `{((fraud.get('dataset') or {}).get('origin', 'synthetic'))}`",
        f"- Transaction origin: `{((tx.get('dataset') or {}).get('origin', 'unknown'))}`",
        f"- Market origin: `{((market.get('dataset') or {}).get('origin', 'unknown'))}`",
        "",
    ]
    out = settings.artifact_dir / "benchmark_report.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def _section(title: str, metrics: dict) -> str:
    if not isinstance(metrics, dict) or not metrics:
        return f"### {title}\n\nNo metrics yet. Train models first.\n"
    return "\n".join(
        [
            f"### {title}",
            "",
            f"- ROC-AUC: `{metrics.get('roc_auc', 'n/a')}`",
            f"- PR-AUC: `{metrics.get('pr_auc', 'n/a')}`",
            f"- Recall: `{metrics.get('recall', 'n/a')}`",
            f"- Brier: `{((metrics.get('calibration') or {}).get('brier_score', 'n/a'))}`",
            f"- Recall@5% FPR: `{((metrics.get('recall_at_5pct_fpr') or {}).get('recall', 'n/a'))}`",
            "",
        ]
    )


if __name__ == "__main__":
    main()
