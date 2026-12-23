"""Quality scorer - computes 0-100 quality scores per column and table."""
import logging
from typing import Any, Dict, List, Tuple

from app.config import settings

logger = logging.getLogger(__name__)


def compute_column_score(
    null_rate: float,
    repair_rate: float,
    quarantine_rate: float,
    drift_flag: bool,
) -> Tuple[int, Dict[str, Any]]:
    """Compute quality score for a single column (0-100).

    Returns (score, reasons_dict).
    """
    score = settings.MAX_QUALITY_SCORE
    reasons: Dict[str, Any] = {
        "null_rate_penalty": 0,
        "repair_penalty": 0,
        "quarantine_penalty": 0,
        "drift_penalty": 0,
        "drift_flag": drift_flag,
        "null_rate": null_rate,
        "repair_rate": repair_rate,
        "quarantine_rate": quarantine_rate,
    }

    # Null rate penalty (0-30 points)
    null_penalty = min(null_rate * 100, settings.NULL_RATE_PENALTY_WEIGHT)
    score -= int(null_penalty)
    reasons["null_rate_penalty"] = round(null_penalty, 2)

    # Repair penalty (0-20 points)
    repair_penalty = min(repair_rate * 100, settings.REPAIR_PENALTY_WEIGHT)
    score -= int(repair_penalty)
    reasons["repair_penalty"] = round(repair_penalty, 2)

    # Quarantine penalty (0-30 points)
    quarantine_penalty = min(quarantine_rate * 100, settings.QUARANTINE_PENALTY_WEIGHT)
    score -= int(quarantine_penalty)
    reasons["quarantine_penalty"] = round(quarantine_penalty, 2)

    # Drift penalty (0-20 points)
    if drift_flag:
        drift_penalty = settings.DRIFT_PENALTY_WEIGHT
        score -= int(drift_penalty)
        reasons["drift_penalty"] = drift_penalty

    # Clamp score
    score = max(0, min(settings.MAX_QUALITY_SCORE, score))
    reasons["final_score"] = score

    return score, reasons


def compute_table_score(column_scores: Dict[str, int]) -> int:
    """Compute table-level score as the average of column scores."""
    if not column_scores:
        return 0
    return int(sum(column_scores.values()) / len(column_scores))


def get_trust_level(score: int) -> str:
    """Map a trust score to a level label."""
    if score >= settings.TRUST_THRESHOLD_HIGH:
        return "high"
    if score >= settings.TRUST_THRESHOLD_MEDIUM:
        return "medium"
    return "low"