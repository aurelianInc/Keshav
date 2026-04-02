from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import networkx as nx
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover
    XGBClassifier = None

from evaluation import ModelResult


@dataclass(slots=True)
class BaselineRun:
    name: str
    pipeline: Pipeline
    val_result: ModelResult
    test_result: ModelResult


class TabularBaselineSuite:
    def __init__(
        self,
        numeric_features: list[str],
        categorical_features: list[str],
        label_col: str = "fraud_label",
    ) -> None:
        self.numeric_features = numeric_features
        self.categorical_features = categorical_features
        self.label_col = label_col
        self.runs: dict[str, BaselineRun] = {}

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> dict[str, BaselineRun]:
        x_train = train_df[self.numeric_features + self.categorical_features]
        y_train = train_df[self.label_col].to_numpy()
        x_val = val_df[self.numeric_features + self.categorical_features]
        y_val = val_df[self.label_col].to_numpy()
        x_test = test_df[self.numeric_features + self.categorical_features]
        y_test = test_df[self.label_col].to_numpy()

        for name, estimator in self._model_factories().items():
            pipeline = Pipeline(
                [
                    ("preprocess", self._build_preprocessor()),
                    ("model", estimator),
                ]
            )
            pipeline.fit(x_train, y_train)

            val_start = time.perf_counter()
            val_scores = pipeline.predict_proba(x_val)[:, 1]
            val_latency_ms = ((time.perf_counter() - val_start) / max(len(x_val), 1)) * 1000

            test_start = time.perf_counter()
            test_scores = pipeline.predict_proba(x_test)[:, 1]
            test_latency_ms = ((time.perf_counter() - test_start) / max(len(x_test), 1)) * 1000

            self.runs[name] = BaselineRun(
                name=name,
                pipeline=pipeline,
                val_result=ModelResult(name=name, y_true=y_val, y_score=val_scores, latency_ms=val_latency_ms),
                test_result=ModelResult(name=name, y_true=y_test, y_score=test_scores, latency_ms=test_latency_ms),
            )
        return self.runs

    def best_model(self, criterion: str = "pr_auc") -> BaselineRun:
        if not self.runs:
            raise ValueError("No baseline runs available. Call fit() first.")
        ranking = sorted(
            self.runs.values(),
            key=lambda run: getattr(run.val_result, "latency_ms", 0.0),
        )
        if criterion == "pr_auc":
            ranking = sorted(
                self.runs.values(),
                key=lambda run: float(average_precision_score(run.val_result.y_true, run.val_result.y_score)),
                reverse=True,
            )
        return ranking[0]

    def _build_preprocessor(self) -> ColumnTransformer:
        return ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median")),
                            ("scale", StandardScaler()),
                        ]
                    ),
                    self.numeric_features,
                ),
                (
                    "cat",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    self.categorical_features,
                ),
            ]
        )

    @staticmethod
    def _model_factories() -> dict[str, Any]:
        models: dict[str, Any] = {
            "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
            "RandomForest": RandomForestClassifier(
                n_estimators=280,
                max_depth=10,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=1,
            ),
        }
        if XGBClassifier is not None:
            models["XGBoost"] = XGBClassifier(
                n_estimators=260,
                max_depth=6,
                learning_rate=0.06,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_lambda=1.0,
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )
        else:
            models["HistGradientBoosting"] = HistGradientBoostingClassifier(
                max_depth=6,
                learning_rate=0.06,
                max_iter=260,
                random_state=42,
            )
        return models


class Node2VecRandomForestBaseline:
    def __init__(
        self,
        dimensions: int = 32,
        walk_length: int = 12,
        num_walks: int = 24,
        context_window: int = 4,
        return_bias: float = 1.0,
        inout_bias: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.context_window = context_window
        self.return_bias = return_bias
        self.inout_bias = inout_bias
        self.seed = seed
        self.model = RandomForestClassifier(
            n_estimators=240,
            max_depth=10,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=1,
        )
        self.embeddings: dict[str, np.ndarray] = {}
        self.graph: nx.DiGraph | None = None

    def fit(self, history_df: pd.DataFrame, train_edges_df: pd.DataFrame) -> None:
        self.graph = nx.DiGraph()
        self.graph.add_edges_from(history_df[["payer_id", "payee_id"]].itertuples(index=False, name=None))
        if self.graph.number_of_nodes() == 0:
            raise ValueError("History graph is empty; cannot fit shallow graph baseline.")

        self.embeddings = self._build_embeddings(self.graph)

        x_train = self._edge_matrix(train_edges_df)
        y_train = train_edges_df["fraud_label"].to_numpy()
        self.model.fit(x_train, y_train)

    def predict_proba(self, edge_df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self._edge_matrix(edge_df))[:, 1]

    def _edge_matrix(self, edge_df: pd.DataFrame) -> np.ndarray:
        vectors = []
        zeros = np.zeros(self.dimensions, dtype=float)
        for row in edge_df.itertuples(index=False):
            src = self.embeddings.get(str(row.payer_id), zeros)
            dst = self.embeddings.get(str(row.payee_id), zeros)
            vectors.append(np.concatenate([src, dst, np.abs(src - dst), src * dst]))
        return np.asarray(vectors, dtype=float)

    def _build_embeddings(self, graph: nx.DiGraph) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        nodes = list(graph.nodes())
        node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        walks = [self._random_walk(graph, start=node, rng=rng) for node in nodes for _ in range(self.num_walks)]
        cooc = sparse.lil_matrix((len(nodes), len(nodes)), dtype=np.float32)

        for walk in walks:
            walk_idx = [node_to_idx[node] for node in walk]
            for center_pos, center in enumerate(walk_idx):
                start = max(0, center_pos - self.context_window)
                end = min(len(walk_idx), center_pos + self.context_window + 1)
                for context_pos in range(start, end):
                    if context_pos == center_pos:
                        continue
                    cooc[center, walk_idx[context_pos]] += 1.0

        svd = TruncatedSVD(n_components=min(self.dimensions, max(2, len(nodes) - 1)), random_state=self.seed)
        embeddings = svd.fit_transform(cooc.tocsr())
        if embeddings.shape[1] < self.dimensions:
            pad = np.zeros((embeddings.shape[0], self.dimensions - embeddings.shape[1]), dtype=np.float32)
            embeddings = np.hstack([embeddings, pad])
        return {node: embeddings[idx].astype(float) for node, idx in node_to_idx.items()}

    def _random_walk(self, graph: nx.DiGraph, start: str, rng: np.random.Generator) -> list[str]:
        walk = [start]
        previous = None
        current = start
        for _ in range(self.walk_length - 1):
            neighbors = list(graph.successors(current))
            if not neighbors:
                break
            if previous is None:
                current = str(rng.choice(neighbors))
            else:
                weights = []
                for nxt in neighbors:
                    if nxt == previous:
                        weight = 1.0 / self.return_bias
                    elif graph.has_edge(nxt, previous) or graph.has_edge(previous, nxt):
                        weight = 1.0
                    else:
                        weight = 1.0 / self.inout_bias
                    weights.append(weight)
                probs = np.asarray(weights, dtype=float)
                probs = probs / probs.sum()
                current = str(rng.choice(neighbors, p=probs))
            walk.append(current)
            previous = walk[-2]
        return walk
