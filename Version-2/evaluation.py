from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(slots=True)
class ModelResult:
    name: str
    y_true: np.ndarray
    y_score: np.ndarray
    latency_ms: float | None = None


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k_fraction: float = 0.01) -> float:
    k = max(1, int(len(y_true) * k_fraction))
    top_idx = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[top_idx]))


def false_positive_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    negatives = np.sum(y_true == 0)
    if negatives == 0:
        return 0.0
    false_positives = np.sum((y_true == 0) & (y_pred == 1))
    return float(false_positives / negatives)


def classification_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    latency_ms: float | None = None,
    threshold: float = 0.5,
) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    pr_auc = average_precision_score(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(pr_auc),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": false_positive_rate(y_true, y_pred),
        "precision_at_top_1pct": precision_at_k(y_true, y_score, 0.01),
        "recall_curve_peak": float(np.max(recall)) if len(recall) else 0.0,
        "latency_ms": float(latency_ms or 0.0),
    }


def benchmark_table(results: Iterable[ModelResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        metrics = classification_metrics(result.y_true, result.y_score, latency_ms=result.latency_ms)
        metrics["model"] = result.name
        rows.append(metrics)
    return pd.DataFrame(rows).sort_values(["pr_auc", "roc_auc"], ascending=False).reset_index(drop=True)
