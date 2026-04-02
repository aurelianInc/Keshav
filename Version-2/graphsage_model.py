from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch_geometric.nn import SAGEConv
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    SAGEConv = None

from evaluation import ModelResult
from temporal_graph import build_edge_index, build_node_feature_frame


@dataclass(slots=True)
class GraphSnapshot:
    node_features: np.ndarray
    edge_index: np.ndarray
    target_edge_index: np.ndarray
    edge_attr: np.ndarray
    labels: np.ndarray
    transaction_ids: np.ndarray


def prepare_temporal_snapshots(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    edge_feature_cols: list[str],
    warmup_fraction: float = 0.2,
) -> dict[str, GraphSnapshot]:
    warmup_end = max(1, int(len(train_df) * warmup_fraction))
    train_history = train_df.iloc[:warmup_end].copy()
    train_target = train_df.iloc[warmup_end:].copy()

    return {
        "train": build_snapshot(train_history, train_target, edge_feature_cols),
        "val": build_snapshot(train_df, val_df, edge_feature_cols),
        "test": build_snapshot(pd.concat([train_df, val_df], ignore_index=True), test_df, edge_feature_cols),
    }


def build_snapshot(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    edge_feature_cols: list[str],
) -> GraphSnapshot:
    history = history_df.sort_values("timestamp").reset_index(drop=True)
    target = target_df.sort_values("timestamp").reset_index(drop=True)
    if target.empty:
        raise ValueError("Target dataframe is empty; cannot build a snapshot.")

    nodes = pd.Index(
        sorted(set(history["payer_id"]) | set(history["payee_id"]) | set(target["payer_id"]) | set(target["payee_id"]))
    )
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    reference_ts = pd.Timestamp(target["timestamp"].min())
    node_frame = build_node_feature_frame(history, reference_ts=reference_ts, nodes=nodes)
    edge_index = build_edge_index(history, node_to_idx)
    target_edge_index = np.asarray(
        [
            target["payer_id"].map(node_to_idx).to_numpy(dtype=np.int64),
            target["payee_id"].map(node_to_idx).to_numpy(dtype=np.int64),
        ]
    )

    return GraphSnapshot(
        node_features=node_frame.drop(columns=["node_id"]).to_numpy(dtype=np.float32),
        edge_index=edge_index,
        target_edge_index=target_edge_index,
        edge_attr=target[edge_feature_cols].to_numpy(dtype=np.float32),
        labels=target["fraud_label"].to_numpy(dtype=np.float32),
        transaction_ids=target["transaction_id"].to_numpy(),
    )


class EdgeGraphSAGE(nn.Module):  # type: ignore[misc]
    def __init__(self, node_dim: int, edge_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.input_proj = nn.Linear(node_dim, hidden_dim)
        self.conv1 = SAGEConv(node_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return F.relu(self.input_proj(x))
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index)
        return F.relu(x)

    def score_edges(
        self,
        node_embeddings: torch.Tensor,
        edge_pairs: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        src_emb = node_embeddings[edge_pairs[0]]
        dst_emb = node_embeddings[edge_pairs[1]]
        edge_repr = torch.cat([src_emb, dst_emb, edge_attr], dim=1)
        logits = self.edge_mlp(edge_repr).squeeze(-1)
        return logits, torch.cat([src_emb, dst_emb], dim=1)


class TemporalGraphSAGEPipeline:
    def __init__(self, hidden_dim: int = 64, lr: float = 1e-3, epochs: int = 30) -> None:
        if torch is None or SAGEConv is None:
            raise ImportError("torch and torch_geometric are required for the GraphSAGE pipeline.")
        torch.set_num_threads(1)
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.model: EdgeGraphSAGE | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, train_snapshot: GraphSnapshot, val_snapshot: GraphSnapshot | None = None) -> None:
        self.model = EdgeGraphSAGE(
            node_dim=train_snapshot.node_features.shape[1],
            edge_dim=train_snapshot.edge_attr.shape[1],
            hidden_dim=self.hidden_dim,
        ).to(self.device)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        pos_weight = self._class_weight(train_snapshot.labels)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        train_tensors = self._to_tensors(train_snapshot)
        val_tensors = self._to_tensors(val_snapshot) if val_snapshot else None

        best_state = None
        best_val_loss = float("inf")

        for _ in range(self.epochs):
            self.model.train()
            optimizer.zero_grad()
            logits, _ = self._forward_tensors(train_tensors)
            loss = criterion(logits, train_tensors["labels"])
            loss.backward()
            optimizer.step()

            if val_tensors is None:
                continue

            self.model.eval()
            with torch.no_grad():
                val_logits, _ = self._forward_tensors(val_tensors)
                val_loss = criterion(val_logits, val_tensors["labels"]).item()
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model.state_dict().items()}

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def predict(self, snapshot: GraphSnapshot) -> tuple[np.ndarray, np.ndarray, float]:
        if self.model is None:
            raise ValueError("GraphSAGE model is not trained.")

        tensors = self._to_tensors(snapshot)
        self.model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            logits, edge_embeddings = self._forward_tensors(tensors)
            scores = torch.sigmoid(logits).cpu().numpy()
        latency_ms = ((time.perf_counter() - start) / max(len(scores), 1)) * 1000
        return scores, edge_embeddings.cpu().numpy(), latency_ms

    def evaluate(self, name: str, snapshot: GraphSnapshot) -> tuple[ModelResult, np.ndarray]:
        scores, edge_embeddings, latency_ms = self.predict(snapshot)
        return ModelResult(name=name, y_true=snapshot.labels, y_score=scores, latency_ms=latency_ms), edge_embeddings

    def score_event(self, history_df: pd.DataFrame, event_df: pd.DataFrame, edge_feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        snapshot = build_snapshot(history_df, event_df, edge_feature_cols)
        scores, edge_embeddings, _ = self.predict(snapshot)
        return scores, edge_embeddings

    def _forward_tensors(self, tensors: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.model is None:
            raise ValueError("GraphSAGE model is not trained.")
        node_embeddings = self.model.encode(tensors["x"], tensors["edge_index"])
        logits, edge_embeddings = self.model.score_edges(
            node_embeddings=node_embeddings,
            edge_pairs=tensors["target_edge_index"],
            edge_attr=tensors["edge_attr"],
        )
        return logits, edge_embeddings

    def _to_tensors(self, snapshot: GraphSnapshot | None) -> dict[str, torch.Tensor]:
        if snapshot is None:
            raise ValueError("Snapshot is required.")
        return {
            "x": torch.tensor(snapshot.node_features, dtype=torch.float32, device=self.device),
            "edge_index": torch.tensor(snapshot.edge_index, dtype=torch.long, device=self.device),
            "target_edge_index": torch.tensor(snapshot.target_edge_index, dtype=torch.long, device=self.device),
            "edge_attr": torch.tensor(snapshot.edge_attr, dtype=torch.float32, device=self.device),
            "labels": torch.tensor(snapshot.labels, dtype=torch.float32, device=self.device),
        }

    def _class_weight(self, labels: np.ndarray) -> torch.Tensor:
        positives = max(float(np.sum(labels == 1)), 1.0)
        negatives = max(float(np.sum(labels == 0)), 1.0)
        return torch.tensor(negatives / positives, dtype=torch.float32, device=self.device)
