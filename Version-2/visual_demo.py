from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd


def plot_architecture_diagram(output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.axis("off")

    boxes = [
        (0.05, 0.55, "Ingestion\nSynthetic UPI events"),
        (0.25, 0.55, "Point-in-time\nfeature store"),
        (0.45, 0.55, "Temporal graph\nengine"),
        (0.65, 0.55, "Edge GraphSAGE\n+ tabular ML"),
        (0.85, 0.55, "Replay alerts\n+ metrics"),
    ]
    for x, y, label in boxes:
        rect = plt.Rectangle((x, y), 0.14, 0.18, facecolor="#d7eaf7", edgecolor="#204a66", linewidth=2)
        ax.add_patch(rect)
        ax.text(x + 0.07, y + 0.09, label, ha="center", va="center", fontsize=11, weight="bold")

    for idx in range(len(boxes) - 1):
        x = boxes[idx][0] + 0.14
        y = boxes[idx][1] + 0.09
        ax.annotate("", xy=(boxes[idx + 1][0], y), xytext=(x, y), arrowprops={"arrowstyle": "->", "lw": 2})

    fig_path = output_dir / "architecture_diagram.png"
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


def plot_benchmark_table(benchmark_df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    sorted_df = benchmark_df.sort_values("pr_auc", ascending=True)
    ax.barh(sorted_df["model"], sorted_df["pr_auc"], color="#2c7fb8")
    ax.set_xlabel("PR-AUC")
    ax.set_title("Fraud Benchmark Comparison")
    fig.tight_layout()

    fig_path = output_dir / "benchmark_pr_auc.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


def plot_replay_alerts(alerts_df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 4))
    if not alerts_df.empty:
        alerts = alerts_df.copy()
        alerts["timestamp"] = pd.to_datetime(alerts["timestamp"])
        ax.plot(alerts["timestamp"], alerts["fraud_probability"], color="#c0392b", marker="o", linewidth=1.5)
    ax.set_title("Replay Fraud Alerts")
    ax.set_ylabel("Fraud probability")
    ax.set_xlabel("Timestamp")
    fig.autofmt_xdate()
    fig.tight_layout()

    fig_path = output_dir / "replay_alerts.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path


def plot_graph_snapshot(history_df: pd.DataFrame, output_dir: str | Path, sample_size: int = 140) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample = history_df.sort_values("timestamp").tail(sample_size)
    graph = nx.from_pandas_edgelist(sample, source="payer_id", target="payee_id", create_using=nx.DiGraph())
    pos = nx.spring_layout(graph, seed=42, k=0.4)

    fig, ax = plt.subplots(figsize=(10, 8))
    nx.draw_networkx_nodes(graph, pos, node_size=90, node_color="#9ecae1", ax=ax)
    nx.draw_networkx_edges(graph, pos, alpha=0.35, edge_color="#3182bd", arrows=False, ax=ax)
    ax.set_title("Recent Temporal Transaction Graph Snapshot")
    ax.axis("off")
    fig.tight_layout()

    fig_path = output_dir / "graph_snapshot.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    return fig_path
