from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("MPLCONFIGDIR", str((Path.cwd() / ".mplconfig").resolve()))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from data_generation import SyntheticUPIConfig, build_synthetic_upi_dataset
from evaluation import ModelResult, benchmark_table
from graphsage_model import TemporalGraphSAGEPipeline, prepare_temporal_snapshots
from hybrid_fusion import HybridFusionModel
from streaming_replay import QueueReplayEngine, ReplayConfig
from tabular_baselines import Node2VecRandomForestBaseline, TabularBaselineSuite
from time_safe_features import PointInTimeFeatureBuilder, chronological_split
from visual_demo import (
    plot_architecture_diagram,
    plot_benchmark_table,
    plot_graph_snapshot,
    plot_replay_alerts,
)


NUMERIC_FEATURES = [
    "amount",
    "tx_count_last_5min",
    "amount_sum_last_1h",
    "receiver_novelty",
    "device_user_entropy",
    "user_avg_amount_before_tx",
    "user_amount_zscore",
    "rolling_merchant_usage_frequency",
    "time_since_previous_tx_sec",
    "unique_beneficiaries_1h",
    "device_switches_24h",
    "failed_attempts_last_1h",
    "is_late_night",
    "merchant_rarity_flag",
    "hour_sin",
    "hour_cos",
    "sender_out_degree_24h",
    "receiver_in_degree_24h",
    "edge_count_24h",
    "recent_edge_weight_sum",
    "node_recency_sender_sec",
    "node_recency_receiver_sec",
    "graph_neighborhood_fraud_exposure",
    "suspicious_cycle_score",
    "mule_hop_score",
    "community_anomaly_score",
    "graph_window_edge_count",
    "historical_sender_fraud_count",
    "historical_receiver_fraud_count",
]

CATEGORICAL_FEATURES = [
    "channel",
    "txn_status",
    "merchant_id",
    "scenario_family",
]

GRAPH_EDGE_FEATURES = [
    "amount",
    "tx_count_last_5min",
    "amount_sum_last_1h",
    "receiver_novelty",
    "user_amount_zscore",
    "time_since_previous_tx_sec",
    "failed_attempts_last_1h",
    "graph_neighborhood_fraud_exposure",
    "suspicious_cycle_score",
    "mule_hop_score",
]


def run_pipeline(
    artifacts_dir: str | Path = "artifacts",
    data_config: SyntheticUPIConfig = SyntheticUPIConfig(),
) -> dict[str, Any]:
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    transactions = build_synthetic_upi_dataset(data_config)
    feature_builder = PointInTimeFeatureBuilder()
    enriched = feature_builder.transform(transactions)
    train_df, val_df, test_df = chronological_split(enriched)

    baseline_suite = TabularBaselineSuite(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    baseline_runs = baseline_suite.fit(train_df, val_df, test_df)
    best_baseline = max(
        baseline_runs.values(),
        key=lambda run: average_precision_score(run.val_result.y_true, run.val_result.y_score),
    )

    results: list[ModelResult] = [run.test_result for run in baseline_runs.values()]
    model_outputs: dict[str, dict[str, Any]] = {name: {"pipeline": run.pipeline} for name, run in baseline_runs.items()}

    try:
        graph_snapshots = prepare_temporal_snapshots(train_df, val_df, test_df, GRAPH_EDGE_FEATURES)
        graph_pipeline = TemporalGraphSAGEPipeline(hidden_dim=64, epochs=10)
        graph_pipeline.fit(graph_snapshots["train"], graph_snapshots["val"])

        train_graph_scores, train_embeddings, _ = graph_pipeline.predict(graph_snapshots["train"])
        val_graph_result, val_embeddings = graph_pipeline.evaluate("GraphSAGE", graph_snapshots["val"])
        test_graph_result, test_embeddings = graph_pipeline.evaluate("GraphSAGE", graph_snapshots["test"])
        results.append(test_graph_result)

        fusion_model = HybridFusionModel()
        train_tabular = train_df.iloc[len(train_df) - len(train_graph_scores) :][GRAPH_EDGE_FEATURES].to_numpy(dtype=float)
        val_tabular = val_df[GRAPH_EDGE_FEATURES].to_numpy(dtype=float)
        test_tabular = test_df[GRAPH_EDGE_FEATURES].to_numpy(dtype=float)
        fusion_model.fit(train_tabular, train_embeddings, train_graph_scores, graph_snapshots["train"].labels)
        val_fusion_scores = fusion_model.predict_proba(val_tabular, val_embeddings, val_graph_result.y_score)
        test_fusion_scores = fusion_model.predict_proba(test_tabular, test_embeddings, test_graph_result.y_score)
        results.append(ModelResult(name="Hybrid GraphSAGE + XGBoost", y_true=test_df["fraud_label"].to_numpy(), y_score=test_fusion_scores))
        model_outputs["GraphSAGE"] = {"pipeline": graph_pipeline, "val_scores": val_graph_result.y_score, "test_scores": test_graph_result.y_score}
        model_outputs["Hybrid"] = {"model": fusion_model, "test_scores": test_fusion_scores}
    except ImportError:
        graph_pipeline = None
        fusion_model = None

    try:
        n2v = Node2VecRandomForestBaseline()
        train_history = train_df.iloc[: max(1, int(len(train_df) * 0.2))]
        train_edges = train_df.iloc[max(1, int(len(train_df) * 0.2)) :]
        n2v.fit(train_history, train_edges)
        n2v_scores = n2v.predict_proba(test_df)
        results.append(ModelResult(name="Node2Vec + RF", y_true=test_df["fraud_label"].to_numpy(), y_score=n2v_scores))
        model_outputs["Node2Vec + RF"] = {"model": n2v, "test_scores": n2v_scores}
    except ImportError:
        pass

    benchmark_df = benchmark_table(results)
    benchmark_csv = artifacts_path / "benchmark_metrics.csv"
    benchmark_df.to_csv(benchmark_csv, index=False)

    architecture_path = plot_architecture_diagram(artifacts_path)
    benchmark_plot_path = plot_benchmark_table(benchmark_df, artifacts_path)
    graph_snapshot_path = plot_graph_snapshot(pd.concat([train_df, val_df], ignore_index=True), artifacts_path)

    replay_scorer = _build_replay_scorer(
        best_baseline_pipeline=best_baseline.pipeline,
        graph_pipeline=graph_pipeline,
        fusion_model=fusion_model,
    )
    replay_engine = QueueReplayEngine(replay_scorer, ReplayConfig(speedup_factor=1200.0, alert_threshold=0.82))
    alerts_df, replay_stats = replay_engine.replay(test_df.head(300))
    alerts_csv = artifacts_path / "replay_alerts.csv"
    alerts_df.to_csv(alerts_csv, index=False)
    replay_plot_path = plot_replay_alerts(alerts_df, artifacts_path)

    return {
        "transactions": transactions,
        "enriched": enriched,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "benchmark": benchmark_df,
        "replay_alerts": alerts_df,
        "replay_stats": replay_stats,
        "artifacts": {
            "benchmark_csv": benchmark_csv,
            "architecture_diagram": architecture_path,
            "benchmark_plot": benchmark_plot_path,
            "graph_snapshot": graph_snapshot_path,
            "replay_plot": replay_plot_path,
            "replay_alerts_csv": alerts_csv,
        },
        "models": model_outputs,
    }


def _build_replay_scorer(best_baseline_pipeline: Any, graph_pipeline: Any, fusion_model: Any):
    def score(history_df: pd.DataFrame, feature_df: pd.DataFrame) -> np.ndarray:
        baseline_score = best_baseline_pipeline.predict_proba(feature_df[NUMERIC_FEATURES + CATEGORICAL_FEATURES])[:, 1]
        if graph_pipeline is None or fusion_model is None or history_df.empty:
            return baseline_score

        graph_scores, graph_embeddings = graph_pipeline.score_event(history_df, feature_df, GRAPH_EDGE_FEATURES)
        tabular_matrix = feature_df[GRAPH_EDGE_FEATURES].to_numpy(dtype=float)
        fused_score = fusion_model.predict_proba(tabular_matrix, graph_embeddings, graph_scores)
        return 0.35 * baseline_score + 0.65 * fused_score

    return score


if __name__ == "__main__":
    outputs = run_pipeline()
    print(outputs["benchmark"])
    print(outputs["replay_stats"])
