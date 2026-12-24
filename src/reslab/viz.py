"""阶段 4：数据可视化。

双轨：静态论文级图（matplotlib + seaborn）与交互式探索图（plotly HTML）。
原则：一图一脚本，图表由数据 + 代码复现，图名即函数名。
"""

import logging
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns

# 静默 matplotlib 的 categorical units 等 INFO 噪音
logging.getLogger("matplotlib").setLevel(logging.WARNING)
logging.getLogger("PIL").setLevel(logging.WARNING)


def plot_correlation_heatmap(corr: pd.DataFrame, save_path: Path) -> None:
    """相关性热图（静态，论文级）。"""
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, ax=ax, cmap="RdBu_r", center=0, square=True, linewidths=0.3)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, cols: list, save_path: Path, max_cols: int = 12) -> None:
    """特征直方图网格。"""
    cols = cols[:max_cols]
    n = len(cols)
    ncols = 4
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    axes = np.asarray(axes).reshape(-1)
    for ax, col in zip(axes, cols):
        df[col].hist(ax=ax, bins=30)
        ax.set_title(col, fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_target_relation(
    df: pd.DataFrame, target: str, features: list, save_path: Path, top_k: int = 8
) -> None:
    """Top-K 特征按目标类别分组的小提琴图。"""
    features = features[:top_k]
    ncols = 4
    nrows = math.ceil(len(features) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows))
    axes = np.asarray(axes).reshape(-1)
    for ax, feat in zip(axes, features):
        sns.violinplot(data=df, x=target, y=feat, ax=ax, hue=target, legend=False)
        ax.set_title(feat, fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axes[len(features):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_embedding(
    emb: np.ndarray, y_true, cluster_labels, save_path: Path, method: str
) -> None:
    """降维散点：左=真实类别着色，右=聚类着色。"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(emb[:, 0], emb[:, 1], c=y_true, cmap="viridis", s=12, alpha=0.8)
    axes[0].set_title(f"{method.upper()} — True Class")
    axes[1].scatter(emb[:, 0], emb[:, 1], c=cluster_labels, cmap="Set1", s=12, alpha=0.8)
    axes[1].set_title(f"{method.upper()} — Clusters")
    for ax in axes:
        ax.set_xlabel("dim 1")
        ax.set_ylabel("dim 2")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap_html(corr: pd.DataFrame, save_path: Path) -> None:
    """相关性热图（交互式 HTML）。"""
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu_r",
            zmid=0,
        )
    )
    fig.update_layout(title="Feature Correlation Matrix (interactive)")
    fig.write_html(str(save_path))


def plot_embedding_html(
    emb: np.ndarray, y_true, cluster_labels, save_path: Path, method: str
) -> None:
    """降维散点（交互式 HTML，可悬停查看）。"""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=emb[:, 0],
            y=emb[:, 1],
            mode="markers",
            marker=dict(color=y_true, colorscale="Viridis", size=8),
            text=[f"class={int(c)}" for c in y_true],
            name="真实类别",
        )
    )
    fig.update_layout(title=f"{method.upper()} Embedding (interactive)")
    fig.write_html(str(save_path))
