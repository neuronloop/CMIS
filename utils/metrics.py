"""
CMIS - Evaluation Metrics
==========================
Precision, Recall, F1, AUC-ROC, EER, min-tDCF, and DET curve utilities.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute comprehensive classification metrics.

    Args:
        y_true: Ground truth binary labels (0=genuine, 1=attack).
        y_pred: Predicted binary labels.
        y_scores: Predicted probabilities/scores for the positive class.

    Returns:
        Dictionary of metric name → value.
    """
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
    }

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics["true_positive_rate"] = tp / max(tp + fn, 1)
        metrics["false_positive_rate"] = fp / max(fp + tn, 1)
        metrics["false_negative_rate"] = fn / max(fn + tp, 1)
        metrics["true_negative_rate"] = tn / max(tn + fp, 1)

    if y_scores is not None:
        try:
            metrics["auc_roc"] = roc_auc_score(y_true, y_scores)
        except ValueError:
            metrics["auc_roc"] = 0.0
        metrics["eer"] = compute_eer(y_true, y_scores)

    return metrics


def compute_eer(
    y_true: np.ndarray, y_scores: np.ndarray
) -> float:
    """Compute Equal Error Rate (EER).

    The EER is the point where FAR == FRR on the DET curve.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    # Find the threshold where |FAR - FRR| is minimised
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    return float(eer)


def compute_det_curve(
    y_true: np.ndarray, y_scores: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the Detection Error Tradeoff (DET) curve.

    Returns:
        (fpr, fnr, thresholds)
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    fnr = 1 - tpr
    return fpr, fnr, thresholds


def compute_min_tdcf(
    y_true: np.ndarray,
    cm_scores: np.ndarray,
    asv_scores: Optional[np.ndarray] = None,
    p_target: float = 0.9405,
    c_miss: float = 1.0,
    c_fa: float = 10.0,
) -> float:
    """Compute minimum tandem detection cost function (min t-DCF).

    Simplified version for when ASV scores are not available:
    Uses only the CM (countermeasure) scores.

    Args:
        y_true: Ground truth (0=genuine, 1=spoof).
        cm_scores: Countermeasure scores (higher → more likely genuine).
        asv_scores: Optional ASV scores (not used in simplified version).
        p_target: Prior probability of target.
        c_miss: Cost of a miss.
        c_fa: Cost of a false alarm.
    """
    genuine_scores = cm_scores[y_true == 0]
    spoof_scores = cm_scores[y_true == 1]

    n_genuine = len(genuine_scores)
    n_spoof = len(spoof_scores)

    if n_genuine == 0 or n_spoof == 0:
        return float("inf")

    # All possible thresholds
    thresholds = np.sort(np.concatenate([genuine_scores, spoof_scores]))

    min_tdcf = float("inf")
    for t in thresholds:
        p_miss = np.sum(genuine_scores < t) / n_genuine
        p_fa = np.sum(spoof_scores >= t) / n_spoof
        tdcf = c_miss * p_miss * p_target + c_fa * p_fa * (1 - p_target)
        min_tdcf = min(min_tdcf, tdcf)

    return float(min_tdcf)


def print_metrics_table(
    results: Dict[str, Dict[str, float]], title: str = "Evaluation Results"
) -> str:
    """Format metrics as a nice table string.

    Args:
        results: {attack_type: {metric: value}}.

    Returns:
        Formatted table string.
    """
    lines = []
    lines.append(f"\n{'=' * 80}")
    lines.append(f"  {title}")
    lines.append(f"{'=' * 80}")

    # Header
    metric_names = list(next(iter(results.values())).keys())
    header = f"{'Attack Type':<35}" + "".join(
        f"{m:<12}" for m in metric_names
    )
    lines.append(header)
    lines.append("-" * 80)

    # Rows
    for attack_type, metrics in results.items():
        row = f"{attack_type:<35}" + "".join(
            f"{v:<12.4f}" if isinstance(v, float) else f"{v:<12}"
            for v in metrics.values()
        )
        lines.append(row)

    lines.append("=" * 80)
    return "\n".join(lines)
