from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class TemporalGraphConfig:
    graph_window: str = "24h"
    cycle_depth: int = 3


class TemporalGraphState:
    def __init__(self, config: TemporalGraphConfig = TemporalGraphConfig()) -> None:
        self.config = config
        self.window = pd.Timedelta(config.graph_window)
        self.outgoing: dict[str, deque[tuple[pd.Timestamp, str, float, int]]] = defaultdict(deque)
        self.incoming: dict[str, deque[tuple[pd.Timestamp, str, float, int]]] = defaultdict(deque)
        self.edge_history: dict[tuple[str, str], deque[tuple[pd.Timestamp, float, int]]] = defaultdict(deque)
        self.node_last_seen: dict[str, pd.Timestamp] = {}
        self.node_fraud_counts: dict[str, int] = defaultdict(int)
        self.all_recent_edges: deque[tuple[pd.Timestamp, str, str, float, int]] = deque()

    def compute_features(self, event: dict[str, Any]) -> dict[str, float]:
        ts = pd.Timestamp(event["timestamp"])
        sender = str(event["payer_id"])
        receiver = str(event["payee_id"])

        self._prune(ts, sender, receiver)

        sender_out = self.outgoing[sender]
        receiver_in = self.incoming[receiver]
        edge_window = self.edge_history[(sender, receiver)]

        sender_neighbors = {dst for _, dst, _, _ in sender_out}
        receiver_neighbors = {src for _, src, _, _ in receiver_in}
        shared_neighbors = len(sender_neighbors & receiver_neighbors)

        sender_recency = self._seconds_since(ts, self.node_last_seen.get(sender))
        receiver_recency = self._seconds_since(ts, self.node_last_seen.get(receiver))

        sender_fraud_exposure = sum(label for _, _, _, label in sender_out) + sum(
            label for _, _, _, label in self.incoming[sender]
        )
        receiver_fraud_exposure = sum(label for _, _, _, label in receiver_in) + sum(
            label for _, _, _, label in self.outgoing[receiver]
        )

        return {
            "sender_out_degree_24h": float(len(sender_neighbors)),
            "receiver_in_degree_24h": float(len(receiver_neighbors)),
            "edge_count_24h": float(len(edge_window)),
            "recent_edge_weight_sum": float(sum(amount for _, amount, _ in edge_window)),
            "node_recency_sender_sec": sender_recency,
            "node_recency_receiver_sec": receiver_recency,
            "graph_neighborhood_fraud_exposure": float(sender_fraud_exposure + receiver_fraud_exposure),
            "suspicious_cycle_score": float(self._cycle_risk(receiver, sender, ts)),
            "mule_hop_score": float(self._mule_hop_score(receiver)),
            "community_anomaly_score": float(1.0 / (1.0 + shared_neighbors)),
            "graph_window_edge_count": float(len(self.all_recent_edges)),
            "historical_sender_fraud_count": float(self.node_fraud_counts[sender]),
            "historical_receiver_fraud_count": float(self.node_fraud_counts[receiver]),
        }

    def update(self, event: dict[str, Any]) -> None:
        ts = pd.Timestamp(event["timestamp"])
        sender = str(event["payer_id"])
        receiver = str(event["payee_id"])
        amount = float(event["amount"])
        label = int(event.get("fraud_label", 0))

        self.outgoing[sender].append((ts, receiver, amount, label))
        self.incoming[receiver].append((ts, sender, amount, label))
        self.edge_history[(sender, receiver)].append((ts, amount, label))
        self.all_recent_edges.append((ts, sender, receiver, amount, label))
        self.node_last_seen[sender] = ts
        self.node_last_seen[receiver] = ts

        if label == 1:
            self.node_fraud_counts[sender] += 1
            self.node_fraud_counts[receiver] += 1

        self._prune(ts, sender, receiver)

    def _prune(self, ts: pd.Timestamp, sender: str, receiver: str) -> None:
        cutoff = ts - self.window
        self._prune_queue(self.outgoing[sender], cutoff)
        self._prune_queue(self.incoming[receiver], cutoff)
        self._prune_queue(self.incoming[sender], cutoff)
        self._prune_queue(self.outgoing[receiver], cutoff)
        self._prune_queue(self.edge_history[(sender, receiver)], cutoff)

        while self.all_recent_edges and self.all_recent_edges[0][0] < cutoff:
            self.all_recent_edges.popleft()

    @staticmethod
    def _prune_queue(queue_obj: deque[Any], cutoff: pd.Timestamp) -> None:
        while queue_obj and queue_obj[0][0] < cutoff:
            queue_obj.popleft()

    @staticmethod
    def _seconds_since(now: pd.Timestamp, previous: pd.Timestamp | None) -> float:
        if previous is None:
            return float(7 * 24 * 3600)
        return float((now - previous).total_seconds())

    def _cycle_risk(self, start_node: str, target_node: str, ts: pd.Timestamp) -> int:
        frontier = deque([(start_node, 0)])
        seen = {start_node}

        while frontier:
            node, depth = frontier.popleft()
            if depth >= self.config.cycle_depth:
                continue
            for edge_ts, nxt, _, _ in self.outgoing[node]:
                if edge_ts > ts:
                    continue
                if nxt == target_node:
                    return 1
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, depth + 1))
        return 0

    def _mule_hop_score(self, node: str) -> int:
        incoming_sources = {src for _, src, _, _ in self.incoming[node]}
        outgoing_targets = {dst for _, dst, _, _ in self.outgoing[node]}
        return int(len(incoming_sources) >= 2 and len(outgoing_targets) >= 2)


def build_node_feature_frame(
    history_df: pd.DataFrame,
    reference_ts: pd.Timestamp,
    nodes: list[str] | pd.Index,
) -> pd.DataFrame:
    nodes_index = pd.Index(nodes, name="node_id")
    if history_df.empty:
        return pd.DataFrame(
            {
                "node_id": nodes_index,
                "out_txn_count": 0.0,
                "in_txn_count": 0.0,
                "out_amount_mean": 0.0,
                "in_amount_mean": 0.0,
                "node_fraud_exposure": 0.0,
                "node_recency_sec": float(7 * 24 * 3600),
            }
        )

    history = history_df.copy()
    history["timestamp"] = pd.to_datetime(history["timestamp"])

    sender_stats = (
        history.groupby("payer_id")
        .agg(
            out_txn_count=("transaction_id", "count"),
            out_amount_mean=("amount", "mean"),
            out_fraud_count=("fraud_label", "sum"),
            sender_last_seen=("timestamp", "max"),
        )
        .rename_axis("node_id")
    )
    receiver_stats = (
        history.groupby("payee_id")
        .agg(
            in_txn_count=("transaction_id", "count"),
            in_amount_mean=("amount", "mean"),
            in_fraud_count=("fraud_label", "sum"),
            receiver_last_seen=("timestamp", "max"),
        )
        .rename_axis("node_id")
    )

    node_frame = pd.DataFrame(index=nodes_index).join(sender_stats, how="left").join(receiver_stats, how="left")
    last_seen = node_frame[["sender_last_seen", "receiver_last_seen"]].max(axis=1)

    node_frame["node_fraud_exposure"] = node_frame[["out_fraud_count", "in_fraud_count"]].fillna(0).sum(axis=1)
    node_frame["node_recency_sec"] = (
        (pd.Timestamp(reference_ts) - last_seen).dt.total_seconds().fillna(7 * 24 * 3600)
    )

    node_frame = node_frame.fillna(0)
    node_frame = node_frame.reset_index()[  # noqa: PD901
        [
            "node_id",
            "out_txn_count",
            "in_txn_count",
            "out_amount_mean",
            "in_amount_mean",
            "node_fraud_exposure",
            "node_recency_sec",
        ]
    ]
    return node_frame


def build_edge_index(history_df: pd.DataFrame, node_to_idx: dict[str, int]) -> np.ndarray:
    if history_df.empty:
        return np.zeros((2, 0), dtype=np.int64)

    dedup = history_df[["payer_id", "payee_id"]].drop_duplicates()
    edges = dedup.assign(
        src=dedup["payer_id"].map(node_to_idx),
        dst=dedup["payee_id"].map(node_to_idx),
    )[["src", "dst"]]
    return edges.to_numpy(dtype=np.int64).T
