from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from temporal_graph import TemporalGraphState
from time_safe_features import PointInTimeFeatureBuilder


@dataclass(slots=True)
class ReplayConfig:
    speedup_factor: float = 720.0
    alert_threshold: float = 0.8
    queue_size: int = 2048


class InMemoryStateManager:
    def __init__(self) -> None:
        self.feature_builder = PointInTimeFeatureBuilder(graph_state=TemporalGraphState())
        self.history_rows: list[dict[str, object]] = []

    def preview_features(self, event: dict[str, object]) -> dict[str, float]:
        return self.feature_builder.featurize_event(event)

    def commit(self, event: dict[str, object]) -> None:
        self.feature_builder.update_state(event)
        self.history_rows.append(dict(event))

    def history_frame(self) -> pd.DataFrame:
        if not self.history_rows:
            return pd.DataFrame(columns=["transaction_id", "payer_id", "payee_id", "amount", "timestamp", "fraud_label"])
        return pd.DataFrame(self.history_rows)


class QueueReplayEngine:
    def __init__(
        self,
        scorer: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
        config: ReplayConfig = ReplayConfig(),
    ) -> None:
        self.scorer = scorer
        self.config = config
        self.state_manager = InMemoryStateManager()

    def replay(self, events_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
        ordered = events_df.sort_values("timestamp").reset_index(drop=True)
        event_queue: queue.Queue[dict[str, object] | None] = queue.Queue(maxsize=self.config.queue_size)
        alerts: list[dict[str, object]] = []
        latency_ms: list[float] = []
        start_wall = time.perf_counter()

        producer = threading.Thread(target=self._producer, args=(ordered, event_queue), daemon=True)
        consumer = threading.Thread(
            target=self._consumer,
            args=(event_queue, alerts, latency_ms),
            daemon=True,
        )
        producer.start()
        consumer.start()
        producer.join()
        consumer.join()

        elapsed = max(time.perf_counter() - start_wall, 1e-9)
        stats = {
            "events_processed": float(len(ordered)),
            "alerts_generated": float(len(alerts)),
            "avg_latency_ms": float(np.mean(latency_ms) if latency_ms else 0.0),
            "throughput_tps": float(len(ordered) / elapsed),
        }
        return pd.DataFrame(alerts), stats

    def _producer(self, ordered: pd.DataFrame, event_queue: queue.Queue[dict[str, object] | None]) -> None:
        last_ts: pd.Timestamp | None = None
        for event in ordered.to_dict(orient="records"):
            ts = pd.Timestamp(event["timestamp"])
            if last_ts is not None:
                delay = max((ts - last_ts).total_seconds() / self.config.speedup_factor, 0.0)
                time.sleep(min(delay, 0.25))
            event_queue.put(event)
            last_ts = ts
        event_queue.put(None)

    def _consumer(
        self,
        event_queue: queue.Queue[dict[str, object] | None],
        alerts: list[dict[str, object]],
        latency_ms: list[float],
    ) -> None:
        while True:
            event = event_queue.get()
            if event is None:
                return

            feature_row = dict(event)
            feature_row.update(self.state_manager.preview_features(event))
            feature_df = pd.DataFrame([feature_row])

            start = time.perf_counter()
            score = float(self.scorer(self.state_manager.history_frame(), feature_df)[0])
            latency_ms.append((time.perf_counter() - start) * 1000)

            if score >= self.config.alert_threshold:
                alerts.append(
                    {
                        "transaction_id": event["transaction_id"],
                        "timestamp": event["timestamp"],
                        "payer_id": event["payer_id"],
                        "payee_id": event["payee_id"],
                        "fraud_probability": score,
                        "rule_label": "high_priority_fraud_alert",
                    }
                )

            self.state_manager.commit(event)
