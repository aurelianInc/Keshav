from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from temporal_graph import TemporalGraphState


@dataclass(slots=True)
class FeatureConfig:
    short_window: str = "5min"
    long_window: str = "1h"
    medium_window: str = "24h"


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n_rows = len(ordered)
    train_end = int(n_rows * train_ratio)
    val_end = int(n_rows * (train_ratio + val_ratio))
    return (
        ordered.iloc[:train_end].copy(),
        ordered.iloc[train_end:val_end].copy(),
        ordered.iloc[val_end:].copy(),
    )


class PointInTimeFeatureBuilder:
    def __init__(
        self,
        config: FeatureConfig = FeatureConfig(),
        graph_state: TemporalGraphState | None = None,
    ) -> None:
        self.config = config
        self.short_window = pd.Timedelta(config.short_window)
        self.long_window = pd.Timedelta(config.long_window)
        self.medium_window = pd.Timedelta(config.medium_window)
        self.graph_state = graph_state or TemporalGraphState()

        self.user_history: dict[str, deque[tuple[pd.Timestamp, float, str, str, str]]] = defaultdict(deque)
        self.user_all_amounts: dict[str, list[float]] = defaultdict(list)
        self.user_receivers: dict[str, set[str]] = defaultdict(set)
        self.user_last_ts: dict[str, pd.Timestamp] = {}
        self.user_last_device: dict[str, str] = {}
        self.user_devices_recent: dict[str, deque[tuple[pd.Timestamp, str]]] = defaultdict(deque)
        self.device_users_recent: dict[str, deque[tuple[pd.Timestamp, str]]] = defaultdict(deque)
        self.merchant_usage_recent: dict[str, deque[pd.Timestamp]] = defaultdict(deque)
        self.failed_attempts_recent: dict[str, deque[pd.Timestamp]] = defaultdict(deque)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        ordered = df.sort_values("timestamp").reset_index(drop=True)
        features = []
        for row in ordered.to_dict(orient="records"):
            features.append(self.featurize_event(row))
            self.update_state(row)
        feature_df = pd.DataFrame(features)
        return pd.concat([ordered.reset_index(drop=True), feature_df], axis=1)

    def featurize_event(self, event: dict[str, Any]) -> dict[str, float]:
        ts = pd.Timestamp(event["timestamp"])
        sender = str(event["payer_id"])
        receiver = str(event["payee_id"])
        device = str(event["device_id"])
        merchant = str(event["merchant_id"])
        amount = float(event["amount"])

        self._prune(ts, sender, device, merchant)

        short_txns = [item for item in self.user_history[sender] if item[0] >= ts - self.short_window]
        long_txns = [item for item in self.user_history[sender] if item[0] >= ts - self.long_window]
        medium_txns = [item for item in self.user_history[sender] if item[0] >= ts - self.medium_window]

        avg_amount = float(np.mean(self.user_all_amounts[sender])) if self.user_all_amounts[sender] else 0.0
        std_amount = float(np.std(self.user_all_amounts[sender])) if len(self.user_all_amounts[sender]) > 1 else 0.0
        z_score = (amount - avg_amount) / std_amount if std_amount > 0 else 0.0

        device_entropy = self._entropy([user for _, user in self.device_users_recent[device]])
        device_count_24h = len({seen_device for _, seen_device in self.user_devices_recent[sender]})
        receiver_novelty = float(receiver not in self.user_receivers[sender])
        sender_last_ts = self.user_last_ts.get(sender)

        merchant_recent = self.merchant_usage_recent[merchant]
        total_sender_medium = max(len(medium_txns), 1)
        repeated_failed_attempts = len(self.failed_attempts_recent[sender])

        features = {
            "tx_count_last_5min": float(len(short_txns)),
            "amount_sum_last_1h": float(sum(item[1] for item in long_txns)),
            "receiver_novelty": receiver_novelty,
            "device_user_entropy": float(device_entropy),
            "user_avg_amount_before_tx": avg_amount,
            "user_amount_zscore": float(z_score),
            "rolling_merchant_usage_frequency": float(len(merchant_recent) / total_sender_medium),
            "time_since_previous_tx_sec": float((ts - sender_last_ts).total_seconds()) if sender_last_ts else float(7 * 24 * 3600),
            "unique_beneficiaries_1h": float(len({item[2] for item in long_txns})),
            "device_switches_24h": float(device_count_24h),
            "failed_attempts_last_1h": float(repeated_failed_attempts),
            "is_late_night": float(int(ts.hour < 6)),
            "merchant_rarity_flag": float(int(merchant.endswith("9") or merchant.endswith("8"))),
            "hour_sin": float(np.sin((2 * np.pi * ts.hour) / 24.0)),
            "hour_cos": float(np.cos((2 * np.pi * ts.hour) / 24.0)),
        }
        features.update(self.graph_state.compute_features(event))
        return features

    def update_state(self, event: dict[str, Any]) -> None:
        ts = pd.Timestamp(event["timestamp"])
        sender = str(event["payer_id"])
        receiver = str(event["payee_id"])
        device = str(event["device_id"])
        merchant = str(event["merchant_id"])
        amount = float(event["amount"])
        status = str(event["txn_status"])

        self.user_history[sender].append((ts, amount, receiver, device, status))
        if status == "success":
            self.user_all_amounts[sender].append(amount)
        else:
            self.failed_attempts_recent[sender].append(ts)

        self.user_receivers[sender].add(receiver)
        self.user_last_ts[sender] = ts
        self.user_last_device[sender] = device
        self.user_devices_recent[sender].append((ts, device))
        self.device_users_recent[device].append((ts, sender))
        self.merchant_usage_recent[merchant].append(ts)
        self.graph_state.update(event)

        self._prune(ts, sender, device, merchant)

    def _prune(self, ts: pd.Timestamp, sender: str, device: str, merchant: str) -> None:
        self._prune_history(self.user_history[sender], ts - self.medium_window)
        self._prune_history(self.user_devices_recent[sender], ts - self.medium_window)
        self._prune_history(self.device_users_recent[device], ts - self.medium_window)
        self._prune_history(self.merchant_usage_recent[merchant], ts - self.medium_window)
        self._prune_history(self.failed_attempts_recent[sender], ts - self.long_window)

    @staticmethod
    def _prune_history(queue_obj: deque[Any], cutoff: pd.Timestamp) -> None:
        while queue_obj:
            head = queue_obj[0]
            head_ts = head[0] if isinstance(head, tuple) else head
            if head_ts >= cutoff:
                break
            queue_obj.popleft()

    @staticmethod
    def _entropy(values: list[str]) -> float:
        if not values:
            return 0.0
        counts = Counter(values)
        probs = np.asarray([count / len(values) for count in counts.values()], dtype=float)
        return float(-(probs * np.log2(probs)).sum())
