from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
import math
import random
from typing import Iterable


FEATURE_NAMES = [
    "amount",
    "log_amount",
    "amount_ratio",
    "velocity_5m",
    "velocity_60m",
    "minutes_since_last_txn",
    "off_hour",
    "novel_receiver",
    "pair_seen_count",
    "sender_degree_centrality",
    "receiver_in_degree",
    "receiver_popularity",
    "sender_two_hop_reach",
    "reciprocity_flag",
    "rw_embed_0",
    "rw_embed_1",
    "rw_embed_2",
    "rw_embed_3",
]


@dataclass(frozen=True)
class Transaction:
    transaction_id: str
    timestamp: datetime
    sender: str
    receiver: str
    amount: float
    label: int
    channel: str
    note: str


@dataclass
class ScoredTransaction:
    transaction: Transaction
    features: dict[str, float]
    probability: float
    rules: list[str]
    alert: bool
    severity: str


class KafkaTopicSimulator:
    def __init__(self) -> None:
        self._queue: deque[Transaction] = deque()

    def produce(self, transaction: Transaction) -> None:
        self._queue.append(transaction)

    def consume(self) -> Transaction | None:
        if not self._queue:
            return None
        return self._queue.popleft()


class StreamingFeaturePipeline:
    def __init__(self, seed: int = 11) -> None:
        self.seed = seed
        self.sender_windows: dict[str, deque[datetime]] = defaultdict(deque)
        self.sender_last_seen: dict[str, datetime] = {}
        self.sender_amount_total: dict[str, float] = defaultdict(float)
        self.sender_count: dict[str, int] = defaultdict(int)
        self.known_receivers: dict[str, set[str]] = defaultdict(set)
        self.pair_count: dict[tuple[str, str], int] = defaultdict(int)
        self.out_edges: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.in_edges: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.node_set: set[str] = set()
        self.edge_count = 0

    def extract_features(self, transaction: Transaction) -> dict[str, float]:
        sender = transaction.sender
        receiver = transaction.receiver
        now = transaction.timestamp
        recent_times = self.sender_windows[sender]
        self._prune_window(recent_times, now)

        sender_count = self.sender_count[sender]
        sender_avg_amount = self.sender_amount_total[sender] / sender_count if sender_count else transaction.amount
        amount_ratio = transaction.amount / max(sender_avg_amount, 1.0)

        velocity_60m = float(len(recent_times))
        cutoff_5m = now - timedelta(minutes=5)
        velocity_5m = float(sum(1 for ts in recent_times if ts >= cutoff_5m))

        last_seen = self.sender_last_seen.get(sender)
        if last_seen is None:
            minutes_since_last = 240.0
        else:
            minutes_since_last = max((now - last_seen).total_seconds() / 60.0, 0.0)

        off_hour = 1.0 if now.hour < 6 or now.hour >= 23 else 0.0
        novel_receiver = 1.0 if receiver not in self.known_receivers[sender] else 0.0
        pair_seen_count = float(self.pair_count[(sender, receiver)])

        total_nodes = max(len(self.node_set), 1)
        sender_degree = len(self._all_neighbors(sender))
        sender_degree_centrality = sender_degree / max(total_nodes - 1, 1)
        receiver_in_degree = float(len(self.in_edges[receiver]))
        receiver_popularity = float(sum(self.in_edges[receiver].values()))
        sender_two_hop_reach = float(self._two_hop_reach(sender))
        reciprocity_flag = 1.0 if sender in self.out_edges[receiver] else 0.0

        rw_sender = self._random_walk_sketch(sender)
        rw_receiver = self._random_walk_sketch(receiver)
        rw_embedding = [(left + right) / 2.0 for left, right in zip(rw_sender, rw_receiver)]

        return {
            "amount": transaction.amount,
            "log_amount": math.log(transaction.amount + 1.0),
            "amount_ratio": amount_ratio,
            "velocity_5m": velocity_5m,
            "velocity_60m": velocity_60m,
            "minutes_since_last_txn": minutes_since_last,
            "off_hour": off_hour,
            "novel_receiver": novel_receiver,
            "pair_seen_count": pair_seen_count,
            "sender_degree_centrality": sender_degree_centrality,
            "receiver_in_degree": receiver_in_degree,
            "receiver_popularity": receiver_popularity,
            "sender_two_hop_reach": sender_two_hop_reach,
            "reciprocity_flag": reciprocity_flag,
            "rw_embed_0": rw_embedding[0],
            "rw_embed_1": rw_embedding[1],
            "rw_embed_2": rw_embedding[2],
            "rw_embed_3": rw_embedding[3],
        }

    def update(self, transaction: Transaction) -> None:
        sender = transaction.sender
        receiver = transaction.receiver
        now = transaction.timestamp

        recent_times = self.sender_windows[sender]
        self._prune_window(recent_times, now)
        recent_times.append(now)
        self.sender_last_seen[sender] = now
        self.sender_amount_total[sender] += transaction.amount
        self.sender_count[sender] += 1
        self.known_receivers[sender].add(receiver)
        self.pair_count[(sender, receiver)] += 1

        if self.out_edges[sender][receiver] == 0:
            self.edge_count += 1
        self.out_edges[sender][receiver] += 1
        self.in_edges[receiver][sender] += 1
        self.node_set.add(sender)
        self.node_set.add(receiver)

    def _prune_window(self, window: deque[datetime], now: datetime) -> None:
        cutoff = now - timedelta(minutes=60)
        while window and window[0] < cutoff:
            window.popleft()

    def _all_neighbors(self, node: str) -> set[str]:
        return set(self.out_edges[node]) | set(self.in_edges[node])

    def _two_hop_reach(self, node: str) -> int:
        first_hop = self._all_neighbors(node)
        if not first_hop:
            return 0
        two_hop: set[str] = set()
        for neighbor in first_hop:
            two_hop.update(self._all_neighbors(neighbor))
        two_hop.discard(node)
        two_hop -= first_hop
        return len(two_hop)

    def _random_walk_sketch(self, node: str, buckets: int = 4, walks: int = 6, walk_length: int = 4) -> list[float]:
        if not self._all_neighbors(node):
            return [0.0] * buckets

        counts = [0.0] * buckets
        base_seed = self.seed + self.edge_count * 31 + len(self.node_set) * 17
        for walk_id in range(walks):
            current = node
            previous = None
            walker = random.Random(base_seed + (hash((node, walk_id)) & 0xFFFF))
            for _ in range(walk_length):
                neighbors = list(self._all_neighbors(current))
                if not neighbors:
                    break
                if previous is not None and previous in neighbors and len(neighbors) > 1 and walker.random() < 0.35:
                    neighbors = [candidate for candidate in neighbors if candidate != previous]
                next_node = walker.choice(neighbors)
                bucket = abs(hash((node, next_node, walk_id))) % buckets
                counts[bucket] += 1.0
                previous, current = current, next_node

        total = sum(counts) or 1.0
        return [value / total for value in counts]


class StandardScaler:
    def __init__(self) -> None:
        self.means: list[float] = []
        self.stds: list[float] = []

    def fit(self, rows: list[list[float]]) -> None:
        if not rows:
            raise ValueError("Cannot fit scaler without data.")
        columns = list(zip(*rows))
        self.means = [sum(column) / len(column) for column in columns]
        self.stds = []
        for mean, column in zip(self.means, columns):
            variance = sum((value - mean) ** 2 for value in column) / len(column)
            self.stds.append(math.sqrt(variance) or 1.0)

    def transform_row(self, row: list[float]) -> list[float]:
        return [(value - mean) / std for value, mean, std in zip(row, self.means, self.stds)]

    def transform(self, rows: list[list[float]]) -> list[list[float]]:
        return [self.transform_row(row) for row in rows]


class LogisticSGD:
    def __init__(self, learning_rate: float = 0.05, epochs: int = 80, l2: float = 0.001, seed: int = 11) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.weights: list[float] = []
        self.bias = 0.0

    def fit(self, rows: list[list[float]], labels: list[int]) -> None:
        if not rows:
            raise ValueError("Cannot fit logistic model without data.")

        self.weights = [0.0] * len(rows[0])
        positives = sum(labels)
        negatives = len(labels) - positives
        positive_weight = negatives / max(positives, 1)
        rng = random.Random(self.seed)
        indices = list(range(len(rows)))

        for _ in range(self.epochs):
            rng.shuffle(indices)
            for idx in indices:
                row = rows[idx]
                label = labels[idx]
                probability = self.predict_probability(row)
                error = probability - label
                class_weight = positive_weight if label == 1 else 1.0
                for feature_idx, value in enumerate(row):
                    gradient = error * value * class_weight + self.l2 * self.weights[feature_idx]
                    self.weights[feature_idx] -= self.learning_rate * gradient
                self.bias -= self.learning_rate * error * class_weight

    def predict_probability(self, row: list[float]) -> float:
        score = self.bias + sum(weight * value for weight, value in zip(self.weights, row))
        return 1.0 / (1.0 + math.exp(-max(min(score, 35.0), -35.0)))


class GaussianNB:
    def __init__(self, smoothing: float = 1e-3) -> None:
        self.smoothing = smoothing
        self.means: dict[int, list[float]] = {}
        self.vars: dict[int, list[float]] = {}
        self.priors: dict[int, float] = {}

    def fit(self, rows: list[list[float]], labels: list[int]) -> None:
        grouped: dict[int, list[list[float]]] = {0: [], 1: []}
        for row, label in zip(rows, labels):
            grouped[label].append(row)

        total = len(rows)
        for label, subset in grouped.items():
            if not subset:
                raise ValueError(f"Missing class {label} for GaussianNB fit.")
            columns = list(zip(*subset))
            means = [sum(column) / len(column) for column in columns]
            variances = []
            for mean, column in zip(means, columns):
                variance = sum((value - mean) ** 2 for value in column) / len(column)
                variances.append(variance + self.smoothing)
            self.means[label] = means
            self.vars[label] = variances
            self.priors[label] = len(subset) / total

    def predict_probability(self, row: list[float]) -> float:
        log_probs: dict[int, float] = {}
        for label in (0, 1):
            total = math.log(self.priors[label])
            for value, mean, variance in zip(row, self.means[label], self.vars[label]):
                total -= 0.5 * math.log(2.0 * math.pi * variance)
                total -= ((value - mean) ** 2) / (2.0 * variance)
            log_probs[label] = total

        margin = max(min(log_probs[1] - log_probs[0], 35.0), -35.0)
        return 1.0 / (1.0 + math.exp(-margin))


class HybridFraudEnsemble:
    def __init__(self, seed: int = 11) -> None:
        self.scaler = StandardScaler()
        self.linear = LogisticSGD(seed=seed)
        self.gaussian = GaussianNB()

    def fit(self, feature_dicts: list[dict[str, float]], labels: list[int]) -> None:
        rows = [vectorize_features(feature_dict) for feature_dict in feature_dicts]
        self.scaler.fit(rows)
        scaled = self.scaler.transform(rows)
        self.linear.fit(scaled, labels)
        self.gaussian.fit(scaled, labels)

    def predict_probability(self, feature_dict: dict[str, float]) -> float:
        row = vectorize_features(feature_dict)
        scaled_row = self.scaler.transform_row(row)
        linear_probability = self.linear.predict_probability(scaled_row)
        gaussian_probability = self.gaussian.predict_probability(scaled_row)
        return 0.65 * linear_probability + 0.35 * gaussian_probability

    def feature_importance(self) -> list[tuple[str, float]]:
        pairs = zip(FEATURE_NAMES, self.linear.weights)
        return sorted(((name, abs(weight)) for name, weight in pairs), key=lambda item: item[1], reverse=True)


def vectorize_features(feature_dict: dict[str, float]) -> list[float]:
    return [float(feature_dict[name]) for name in FEATURE_NAMES]


def generate_synthetic_transactions(n_transactions: int = 720, seed: int = 11) -> list[Transaction]:
    rng = random.Random(seed)
    users = [f"user_{idx:03d}" for idx in range(36)]
    merchants = [f"merchant_{idx:02d}" for idx in range(8)]
    mule_accounts = [f"mule_{idx:02d}" for idx in range(5)]
    receivers = users + merchants
    profiles: dict[str, dict[str, object]] = {}

    for user in users:
        legitimate_receivers = [candidate for candidate in receivers if candidate != user]
        preferred = rng.sample(legitimate_receivers, 5)
        profiles[user] = {
            "avg_amount": rng.uniform(450.0, 3200.0),
            "preferred": preferred,
            "merchant_bias": rng.random(),
        }

    transactions: list[Transaction] = []
    current_time = datetime(2026, 1, 1, 8, 0, 0)
    sender_burst_budget: dict[str, int] = defaultdict(int)

    for idx in range(n_transactions):
        sender = rng.choice(users)
        profile = profiles[sender]
        base_fraud = 0.11
        burst_active = sender_burst_budget[sender] > 0
        fraud_probability = 0.52 if burst_active else base_fraud
        label = 1 if rng.random() < fraud_probability else 0

        if label == 1 and not burst_active and rng.random() < 0.35:
            sender_burst_budget[sender] = rng.randint(2, 4)
            burst_active = True

        minutes_to_next = rng.randint(1, 4) if burst_active else rng.randint(8, 70)
        current_time += timedelta(minutes=minutes_to_next)

        if label == 0 and (current_time.hour < 6 or current_time.hour > 22):
            current_time = _move_to_next_hour(current_time, rng.randint(8, 21), rng.randint(0, 59))
        elif label == 1 and rng.random() < 0.45:
            current_time = _move_to_next_hour(current_time, rng.choice([0, 1, 2, 3, 4, 23]), rng.randint(0, 59))

        if label == 0:
            preferred = profile["preferred"]
            if rng.random() < 0.78:
                receiver = rng.choice(preferred)
            else:
                receiver = rng.choice(merchants)
            if receiver == sender:
                receiver = rng.choice(merchants)
            avg_amount = float(profile["avg_amount"])
            amount = max(45.0, rng.gauss(avg_amount, avg_amount * 0.32))
            channel = "p2p" if receiver.startswith("user_") else "merchant"
            note = "Regular payment pattern"
        else:
            if sender_burst_budget[sender] > 0:
                sender_burst_budget[sender] -= 1
            receiver_pool = mule_accounts if rng.random() < 0.75 else merchants
            receiver = rng.choice(receiver_pool)
            avg_amount = float(profile["avg_amount"])
            amount = max(avg_amount * 2.4, rng.gauss(avg_amount * 4.6, avg_amount * 1.4))
            channel = "p2p" if receiver.startswith("mule_") else "merchant"
            note = "Fraud burst, off-hours, or mule transfer"

        transactions.append(
            Transaction(
                transaction_id=f"txn_{idx:05d}",
                timestamp=current_time,
                sender=sender,
                receiver=receiver,
                amount=round(amount, 2),
                label=label,
                channel=channel,
                note=note,
            )
        )

    return transactions


def _move_to_next_hour(base_time: datetime, hour: int, minute: int) -> datetime:
    candidate = base_time.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if candidate <= base_time:
        candidate += timedelta(days=1)
    return candidate


def build_feature_rows(transactions: Iterable[Transaction], seed: int = 11) -> tuple[list[dict[str, float]], list[int]]:
    pipeline = StreamingFeaturePipeline(seed=seed)
    feature_rows: list[dict[str, float]] = []
    labels: list[int] = []
    for transaction in transactions:
        feature_rows.append(pipeline.extract_features(transaction))
        labels.append(transaction.label)
        pipeline.update(transaction)
    return feature_rows, labels


def rule_engine(probability: float, feature_dict: dict[str, float]) -> tuple[bool, str, list[str]]:
    reasons: list[str] = []
    if feature_dict["amount_ratio"] > 3.0:
        reasons.append("Amount is much larger than the sender baseline")
    if feature_dict["velocity_5m"] >= 2.0 or feature_dict["velocity_60m"] >= 5.0:
        reasons.append("Velocity spike detected in the sender history")
    if feature_dict["off_hour"] == 1.0 and feature_dict["novel_receiver"] == 1.0:
        reasons.append("Off-hour transfer to a new counterparty")
    if feature_dict["receiver_popularity"] >= 4.0 and feature_dict["sender_two_hop_reach"] >= 8.0:
        reasons.append("Graph pattern matches a connected mule hub")
    if feature_dict["reciprocity_flag"] == 0.0 and feature_dict["pair_seen_count"] == 0.0:
        reasons.append("No prior trust path between sender and receiver")

    alert = probability >= 0.82 or (probability >= 0.62 and len(reasons) >= 1) or len(reasons) >= 3
    if not alert:
        severity = "low"
    elif probability >= 0.88 or len(reasons) >= 4:
        severity = "high"
    else:
        severity = "medium"
    return alert, severity, reasons


def select_threshold(labels: list[int], probabilities: list[float]) -> float:
    best_threshold = 0.60
    best_score = -1.0
    for raw in range(35, 86, 3):
        threshold = raw / 100.0
        metrics = classification_metrics(labels, probabilities, threshold)
        score = metrics["f1"] + metrics["precision"] * 0.15
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return best_threshold


def classification_metrics(labels: list[int], probabilities: list[float], threshold: float) -> dict[str, float]:
    predictions = [1 if probability >= threshold else 0 for probability in probabilities]
    tp = sum(1 for y, pred in zip(labels, predictions) if y == 1 and pred == 1)
    fp = sum(1 for y, pred in zip(labels, predictions) if y == 0 and pred == 1)
    tn = sum(1 for y, pred in zip(labels, predictions) if y == 0 and pred == 0)
    fn = sum(1 for y, pred in zip(labels, predictions) if y == 1 and pred == 0)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-9)
    accuracy = (tp + tn) / max(len(labels), 1)
    return {
        "threshold": threshold,
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def roc_curve(labels: list[int], probabilities: list[float]) -> tuple[list[tuple[float, float]], float]:
    paired = sorted(zip(probabilities, labels), reverse=True)
    positives = sum(labels)
    negatives = len(labels) - positives
    tp = fp = 0
    points = [(0.0, 0.0)]
    for probability, label in paired:
        del probability
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / max(positives, 1)
        fpr = fp / max(negatives, 1)
        points.append((fpr, tpr))
    points.append((1.0, 1.0))
    return points, auc(points)


def pr_curve(labels: list[int], probabilities: list[float]) -> tuple[list[tuple[float, float]], float]:
    paired = sorted(zip(probabilities, labels), reverse=True)
    positives = sum(labels)
    tp = fp = 0
    points = [(0.0, 1.0)]
    for probability, label in paired:
        del probability
        if label == 1:
            tp += 1
        else:
            fp += 1
        precision = tp / max(tp + fp, 1)
        recall = tp / max(positives, 1)
        points.append((recall, precision))
    return points, auc(points)


def auc(points: list[tuple[float, float]]) -> float:
    area = 0.0
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        area += (x2 - x1) * (y1 + y2) / 2.0
    return area


def evaluate_model(model: HybridFraudEnsemble, feature_rows: list[dict[str, float]], labels: list[int], threshold: float) -> dict[str, object]:
    probabilities = [model.predict_probability(feature_row) for feature_row in feature_rows]
    metrics = classification_metrics(labels, probabilities, threshold)
    roc_points, roc_auc = roc_curve(labels, probabilities)
    pr_points, pr_auc = pr_curve(labels, probabilities)
    metrics["roc_auc"] = roc_auc
    metrics["pr_auc"] = pr_auc
    return {
        "probabilities": probabilities,
        "metrics": metrics,
        "roc_points": roc_points,
        "pr_points": pr_points,
    }


def run_realtime_stream(
    transactions: list[Transaction],
    model: HybridFraudEnsemble,
    threshold: float,
    warm_count: int,
    seed: int = 11,
) -> list[ScoredTransaction]:
    topic = KafkaTopicSimulator()
    pipeline = StreamingFeaturePipeline(seed=seed)

    for transaction in transactions[:warm_count]:
        pipeline.extract_features(transaction)
        pipeline.update(transaction)

    for transaction in transactions[warm_count:]:
        topic.produce(transaction)

    scored: list[ScoredTransaction] = []
    while True:
        transaction = topic.consume()
        if transaction is None:
            break
        feature_dict = pipeline.extract_features(transaction)
        probability = model.predict_probability(feature_dict)
        alert, severity, reasons = rule_engine(probability, feature_dict)
        if probability >= threshold and "Model score exceeds calibrated threshold" not in reasons:
            reasons = ["Model score exceeds calibrated threshold"] + reasons
        scored.append(
            ScoredTransaction(
                transaction=transaction,
                features=feature_dict,
                probability=probability,
                rules=reasons,
                alert=alert,
                severity=severity,
            )
        )
        pipeline.update(transaction)

    return scored


def summarize_transactions(transactions: list[Transaction]) -> dict[str, object]:
    fraud_count = sum(transaction.label for transaction in transactions)
    legitimate_count = len(transactions) - fraud_count
    hourly_counts = {hour: {"legit": 0, "fraud": 0} for hour in range(24)}
    receiver_totals: dict[str, int] = defaultdict(int)

    for transaction in transactions:
        bucket = "fraud" if transaction.label else "legit"
        hourly_counts[transaction.timestamp.hour][bucket] += 1
        receiver_totals[transaction.receiver] += 1

    hottest_receivers = sorted(receiver_totals.items(), key=lambda item: item[1], reverse=True)[:6]
    return {
        "fraud_count": fraud_count,
        "legitimate_count": legitimate_count,
        "hourly_counts": hourly_counts,
        "top_receivers": hottest_receivers,
    }


def run_demo(n_transactions: int = 720, seed: int = 11) -> dict[str, object]:
    transactions = generate_synthetic_transactions(n_transactions=n_transactions, seed=seed)
    feature_rows, labels = build_feature_rows(transactions, seed=seed)

    fit_end = int(len(transactions) * 0.55)
    validation_end = int(len(transactions) * 0.70)

    train_features = feature_rows[:fit_end]
    train_labels = labels[:fit_end]
    validation_features = feature_rows[fit_end:validation_end]
    validation_labels = labels[fit_end:validation_end]
    test_features = feature_rows[validation_end:]
    test_labels = labels[validation_end:]

    model = HybridFraudEnsemble(seed=seed)
    model.fit(train_features, train_labels)

    validation_probabilities = [model.predict_probability(feature_row) for feature_row in validation_features]
    threshold = select_threshold(validation_labels, validation_probabilities)
    evaluation = evaluate_model(model, test_features, test_labels, threshold)
    stream_results = run_realtime_stream(transactions, model, threshold, warm_count=validation_end, seed=seed)

    summary = summarize_transactions(transactions)
    top_alerts = [row for row in stream_results if row.alert][:8]
    feature_importance = model.feature_importance()[:8]

    alert_rows = []
    for row in top_alerts:
        alert_rows.append(
            {
                "transaction_id": row.transaction.transaction_id,
                "timestamp": row.transaction.timestamp.isoformat(sep=" ", timespec="minutes"),
                "sender": row.transaction.sender,
                "receiver": row.transaction.receiver,
                "amount": round(row.transaction.amount, 2),
                "label": row.transaction.label,
                "probability": round(row.probability, 3),
                "severity": row.severity,
                "rules": "; ".join(row.rules[:3]),
            }
        )

    preview_rows = []
    for transaction in transactions[:6]:
        preview_rows.append(
            {
                "transaction_id": transaction.transaction_id,
                "timestamp": transaction.timestamp.isoformat(sep=" ", timespec="minutes"),
                "sender": transaction.sender,
                "receiver": transaction.receiver,
                "amount": transaction.amount,
                "label": transaction.label,
                "channel": transaction.channel,
            }
        )

    narrative = [
        "Producer -> Kafka simulator -> Consumer -> Behavioral features -> Hybrid ensemble -> Rule engine -> Alert queue",
        "Kafka stays intentionally thin here: it behaves like a streaming buffer, not a full infrastructure exercise.",
        "Graph learning is approximated with random-walk sketch features so the notebook stays lightweight while still showing Node2Vec-style intuition.",
    ]

    return {
        "transactions": transactions,
        "preview_rows": preview_rows,
        "summary": summary,
        "threshold": threshold,
        "evaluation": evaluation,
        "feature_importance": feature_importance,
        "alerts": alert_rows,
        "narrative": narrative,
        "charts": {
            "fraud_distribution": bar_chart_svg(
                "Fraud Distribution",
                [("Legitimate", summary["legitimate_count"]), ("Fraud", summary["fraud_count"])],
                color="#1f6feb",
            ),
            "hourly_patterns": multi_line_chart_svg(
                "Hourly Transaction Pattern",
                [
                    {
                        "name": "Legitimate",
                        "points": [(hour, values["legit"]) for hour, values in summary["hourly_counts"].items()],
                        "color": "#1f6feb",
                    },
                    {
                        "name": "Fraud",
                        "points": [(hour, values["fraud"]) for hour, values in summary["hourly_counts"].items()],
                        "color": "#d73a49",
                    },
                ],
                x_label="Hour of day",
                y_label="Transactions",
            ),
            "feature_importance": bar_chart_svg(
                "Top Feature Importance",
                [(name, round(score, 3)) for name, score in feature_importance],
                color="#d97706",
            ),
            "roc_pr": dual_curve_svg(
                evaluation["roc_points"],
                evaluation["pr_points"],
                evaluation["metrics"]["roc_auc"],
                evaluation["metrics"]["pr_auc"],
            ),
            "graph_receivers": bar_chart_svg(
                "Most Connected Receivers",
                summary["top_receivers"],
                color="#0f766e",
            ),
        },
    }


def bar_chart_svg(title: str, items: list[tuple[str, float]], color: str = "#1f6feb") -> str:
    width, height = 760, 320
    margin_left, margin_bottom, margin_top = 70, 70, 45
    plot_width = width - margin_left - 30
    plot_height = height - margin_top - margin_bottom
    max_value = max((value for _, value in items), default=1.0) or 1.0
    bar_width = plot_width / max(len(items), 1)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-size="18" font-family="Helvetica" fill="#111827">{title}</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - 20}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.5"/>',
    ]

    for index, (label, value) in enumerate(items):
        x = margin_left + index * bar_width + 18
        usable_width = max(bar_width - 28, 24)
        bar_height = (value / max_value) * (plot_height - 10)
        y = height - margin_bottom - bar_height
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{usable_width:.1f}" height="{bar_height:.1f}" fill="{color}" rx="6"/>')
        parts.append(f'<text x="{x + usable_width / 2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="12" font-family="Helvetica" fill="#111827">{value}</text>')
        parts.append(
            f'<text x="{x + usable_width / 2:.1f}" y="{height - margin_bottom + 22}" text-anchor="middle" font-size="11" font-family="Helvetica" fill="#475569">{label}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def multi_line_chart_svg(
    title: str,
    series: list[dict[str, object]],
    x_label: str,
    y_label: str,
) -> str:
    width, height = 760, 340
    margin_left, margin_bottom, margin_top = 70, 70, 45
    plot_width = width - margin_left - 30
    plot_height = height - margin_top - margin_bottom
    all_points = [point for item in series for point in item["points"]]
    max_x = max((point[0] for point in all_points), default=1.0) or 1.0
    max_y = max((point[1] for point in all_points), default=1.0) or 1.0

    def project(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        canvas_x = margin_left + (x / max_x) * plot_width
        canvas_y = margin_top + plot_height - (y / max_y) * plot_height
        return canvas_x, canvas_y

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="26" text-anchor="middle" font-size="18" font-family="Helvetica" fill="#111827">{title}</text>',
        f'<line x1="{margin_left}" y1="{height - margin_bottom}" x2="{width - 20}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height - margin_bottom}" stroke="#334155" stroke-width="1.5"/>',
        f'<text x="{width / 2}" y="{height - 20}" text-anchor="middle" font-size="12" font-family="Helvetica" fill="#475569">{x_label}</text>',
        f'<text x="20" y="{height / 2}" transform="rotate(-90 20 {height / 2})" text-anchor="middle" font-size="12" font-family="Helvetica" fill="#475569">{y_label}</text>',
    ]

    for tick in range(0, int(max_x) + 1, max(1, int(max_x // 6) or 1)):
        x, _ = project((tick, 0))
        parts.append(f'<line x1="{x:.1f}" y1="{height - margin_bottom}" x2="{x:.1f}" y2="{height - margin_bottom + 5}" stroke="#94a3b8"/>')
        parts.append(f'<text x="{x:.1f}" y="{height - margin_bottom + 18}" text-anchor="middle" font-size="10" font-family="Helvetica" fill="#475569">{tick}</text>')

    for item in series:
        points = item["points"]
        coordinates = [project(point) for point in points]
        path = " ".join(
            [
                f'{"M" if index == 0 else "L"} {x:.1f} {y:.1f}'
                for index, (x, y) in enumerate(coordinates)
            ]
        )
        parts.append(f'<path d="{path}" fill="none" stroke="{item["color"]}" stroke-width="2.5"/>')
        for x, y in coordinates:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.8" fill="{item["color"]}"/>')

    legend_x = width - 170
    legend_y = 52
    for index, item in enumerate(series):
        y = legend_y + index * 18
        parts.append(f'<line x1="{legend_x}" y1="{y}" x2="{legend_x + 18}" y2="{y}" stroke="{item["color"]}" stroke-width="3"/>')
        parts.append(f'<text x="{legend_x + 24}" y="{y + 4}" font-size="11" font-family="Helvetica" fill="#334155">{item["name"]}</text>')
    parts.append("</svg>")
    return "".join(parts)


def dual_curve_svg(
    roc_points: list[tuple[float, float]],
    pr_points: list[tuple[float, float]],
    roc_auc: float,
    pr_auc: float,
) -> str:
    width, height = 760, 340
    half_width = 350
    margin = 45

    def chart(points: list[tuple[float, float]], x_offset: int, title: str, auc_value: float, color: str, x_label: str, y_label: str) -> list[str]:
        plot_size = 230

        def project(point: tuple[float, float]) -> tuple[float, float]:
            x, y = point
            return (
                x_offset + margin + x * plot_size,
                margin + plot_size - y * plot_size,
            )

        coordinates = [project(point) for point in points]
        path = " ".join(
            [
                f'{"M" if index == 0 else "L"} {x:.1f} {y:.1f}'
                for index, (x, y) in enumerate(coordinates)
            ]
        )
        return [
            f'<text x="{x_offset + half_width / 2}" y="26" text-anchor="middle" font-size="18" font-family="Helvetica" fill="#111827">{title}</text>',
            f'<line x1="{x_offset + margin}" y1="{margin + plot_size}" x2="{x_offset + margin + plot_size}" y2="{margin + plot_size}" stroke="#334155" stroke-width="1.5"/>',
            f'<line x1="{x_offset + margin}" y1="{margin}" x2="{x_offset + margin}" y2="{margin + plot_size}" stroke="#334155" stroke-width="1.5"/>',
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.6"/>',
            f'<text x="{x_offset + half_width / 2}" y="{margin + plot_size + 35}" text-anchor="middle" font-size="12" font-family="Helvetica" fill="#475569">{x_label}</text>',
            f'<text x="{x_offset + 18}" y="{margin + plot_size / 2}" transform="rotate(-90 {x_offset + 18} {margin + plot_size / 2})" text-anchor="middle" font-size="12" font-family="Helvetica" fill="#475569">{y_label}</text>',
            f'<text x="{x_offset + half_width - 30}" y="{margin + 18}" text-anchor="end" font-size="12" font-family="Helvetica" fill="#111827">AUC {auc_value:.3f}</text>',
        ]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    parts.extend(chart(roc_points, 0, "ROC Curve", roc_auc, "#1f6feb", "False positive rate", "True positive rate"))
    parts.extend(chart(pr_points, 380, "Precision-Recall Curve", pr_auc, "#d73a49", "Recall", "Precision"))
    parts.append("</svg>")
    return "".join(parts)


def format_table(rows: list[dict[str, object]], columns: list[str] | None = None) -> str:
    if not rows:
        return "(no rows)"
    if columns is None:
        columns = list(rows[0].keys())
    widths = {column: len(column) for column in columns}
    for row in rows:
        for column in columns:
            widths[column] = max(widths[column], len(str(row.get(column, ""))))
    header = " | ".join(column.ljust(widths[column]) for column in columns)
    divider = "-+-".join("-" * widths[column] for column in columns)
    body = [
        " | ".join(str(row.get(column, "")).ljust(widths[column]) for column in columns)
        for row in rows
    ]
    return "\n".join([header, divider] + body)


def display_svg(svg_text: str) -> None:
    try:
        from IPython.display import SVG, display

        display(SVG(svg_text))
    except Exception:
        print("SVG rendering is available in Jupyter environments.")


if __name__ == "__main__":
    report = run_demo()
    metrics = report["evaluation"]["metrics"]
    print("Realtime UPI Fraud Detection Demo")
    print(f"Threshold: {report['threshold']:.2f}")
    print(
        "Precision={precision:.3f} Recall={recall:.3f} F1={f1:.3f} ROC_AUC={roc_auc:.3f} PR_AUC={pr_auc:.3f}".format(
            **metrics
        )
    )
    print()
    print("Sample alerts")
    print(format_table(report["alerts"][:5]))
