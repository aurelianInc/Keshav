from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None


@dataclass(slots=True)
class FusionArtifacts:
    train_scores: np.ndarray
    val_scores: np.ndarray
    test_scores: np.ndarray


class HybridFusionModel:
    def __init__(self) -> None:
        if XGBClassifier is not None:
            self.model = XGBClassifier(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=42,
            )
        else:
            self.model = LogisticRegression(max_iter=2000, class_weight="balanced")

    def fit(
        self,
        train_tabular: np.ndarray,
        train_graph_embeddings: np.ndarray,
        train_graph_scores: np.ndarray,
        y_train: np.ndarray,
    ) -> None:
        train_matrix = self._fusion_matrix(train_tabular, train_graph_embeddings, train_graph_scores)
        self.model.fit(train_matrix, y_train)

    def predict_proba(
        self,
        tabular_matrix: np.ndarray,
        graph_embeddings: np.ndarray,
        graph_scores: np.ndarray,
    ) -> np.ndarray:
        matrix = self._fusion_matrix(tabular_matrix, graph_embeddings, graph_scores)
        return self.model.predict_proba(matrix)[:, 1]

    @staticmethod
    def _fusion_matrix(
        tabular_matrix: np.ndarray,
        graph_embeddings: np.ndarray,
        graph_scores: np.ndarray,
    ) -> np.ndarray:
        graph_scores = graph_scores.reshape(-1, 1)
        return np.hstack([tabular_matrix, graph_embeddings, graph_scores])
