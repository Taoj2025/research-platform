"""阶段 10 前置：论文级图表管线。

与 `viz.py`（探索性可视化）的分工：
- viz.py：快速看数、交互式探索，样式服务于「看清」。
- paper_figures.py：出版质量，样式服务于「审稿人接受」，遵循：
  1. **一图一脚本**：每张图由独立函数生成，图名与论文 Figure 编号绑定。
  2. **矢量优先**：PNG 300dpi 供预览，PDF/SVG 供排版。
  3. **字体嵌入**：关闭顶部/右侧框线，避免与论文边框重复。
  4. **数值直接标注**：关键数值直接写在图上，减少正文复述。
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter

from .paths import PAPER_FIGURES

# 论文图表统一风格
_PAPER_RC = {
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "SimHei"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

_ACCENT = "#02743B"
_SECOND = "#80C1FF"
_MUTED = "#52525B"


def _apply_style() -> None:
    plt.rcParams.update(_PAPER_RC)


def _save(fig, out_dir: Path, name: str) -> Dict[str, str]:
    """同时输出 PNG（预览）与 PDF（排版），返回路径字典。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for ext in ("png", "pdf"):
        p = out_dir / f"{name}.{ext}"
        fig.savefig(p, dpi=300 if ext == "png" else None)
        paths[ext] = str(p)
    plt.close(fig)
    return paths


def figure_model_comparison(
    comparison: pd.DataFrame,
    out_dir: Path = PAPER_FIGURES,
    name: str = "fig01_model_comparison",
    metric: str = "roc_auc",
) -> Dict[str, str]:
    """Figure: 多模型对比条形图（含标准差误差棒）。"""
    _apply_style()
    df = comparison.copy()
    if f"{metric}_mean" not in df.columns:
        raise ValueError(f"[paper-fig] 对比表缺少 {metric}_mean 列")

    labels = df["model"].tolist()
    means = df[f"{metric}_mean"].astype(float).values
    stds = df[f"{metric}_std"].astype(float).values if f"{metric}_std" in df.columns else None

    fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(labels) + 1.6))
    colors = [_ACCENT if m == means.max() else "#9EC9B0" for m in means]
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=stds, color=colors, capsize=3, height=0.6,
            error_kw={"ecolor": _MUTED, "elinewidth": 1})
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(metric.replace("_", " ").upper())
    ax.set_xlim(min(means) - 0.02, min(1.0, max(means) + 0.02))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    for yi, m in zip(y, means):
        ax.text(m + 0.002, yi, f"{m:.4f}", va="center", ha="left", fontsize=9, color=_MUTED)

    ax.set_title("Model comparison (5-fold cross-validation)", loc="left")
    return _save(fig, out_dir, name)


def figure_ablation(
    ablation: pd.DataFrame,
    out_dir: Path = PAPER_FIGURES,
    name: str = "fig02_ablation",
) -> Dict[str, str]:
    """Figure: 消融实验 —— 各变体的 roc_auc 及其相对完整模型的差异。"""
    _apply_style()
    df = ablation.copy()
    labels = df["variant"].tolist()
    means = df["roc_auc_mean"].astype(float).values
    deltas = df["delta_roc_auc"].astype(float).values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 0.42 * len(labels) + 1.6))

    colors = [_ACCENT if d == 0 else _SECOND for d in deltas]
    y = np.arange(len(labels))
    ax1.barh(y, means, color=colors, height=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("ROC-AUC (CV mean)")
    ax1.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    for yi, m in zip(y, means):
        ax1.text(m + 0.0005, yi, f"{m:.4f}", va="center", fontsize=9, color=_MUTED)

    ax2.barh(y, deltas, color=colors, height=0.6)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.axvline(0, color=_MUTED, linewidth=0.8)
    ax2.set_xlabel("$\\Delta$ ROC-AUC vs. full pipeline")
    ax2.xaxis.set_major_formatter(FormatStrFormatter("%+.4f"))
    for yi, d in zip(y, deltas):
        offset = 0.0005 if d >= 0 else -0.0005
        ax2.text(d + offset, yi, f"{d:+.4f}", va="center",
                 ha="left" if d >= 0 else "right", fontsize=9, color=_MUTED)

    fig.suptitle("Ablation study: contribution of each pipeline component",
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    return _save(fig, out_dir, name)


def figure_cv_folds(fold_metrics: Dict[str, List[Dict]], out_dir: Path = PAPER_FIGURES,
                    name: str = "fig03_cv_folds") -> Dict[str, str]:
    """Figure: 各模型的逐折指标分布（箱线图），展示稳定性而非仅均值。"""
    _apply_style()
    models = list(fold_metrics)
    fig, ax = plt.subplots(figsize=(1.1 * len(models) + 2.4, 3.6))

    data = []
    labels = []
    for m in models:
        folds = fold_metrics[m]
        data.append([f["roc_auc"] for f in folds if "roc_auc" in f])
        labels.append(m)

    bp = ax.boxplot(data, tick_labels=labels, patch_artist=True, widths=0.5,
                    medianprops={"color": "#171717", "linewidth": 1.2})
    for patch in bp["boxes"]:
        patch.set_facecolor(_SECOND)
        patch.set_alpha(0.85)
        patch.set_edgecolor(_MUTED)
        patch.set_linewidth(0.6)

    for i, vals in enumerate(data, start=1):
        ax.scatter([i] * len(vals), vals, s=18, color=_ACCENT, zorder=3, alpha=0.9)

    ax.set_ylabel("ROC-AUC (per fold)")
    ax.set_title("Cross-validation stability across folds", loc="left")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    fig.tight_layout()
    return _save(fig, out_dir, name)


def figure_feature_importance(
    importances: pd.DataFrame,
    out_dir: Path = PAPER_FIGURES,
    name: str = "fig04_feature_importance",
    top_k: int = 15,
) -> Dict[str, str]:
    """Figure: 特征重要性排序（基于置换重要性或系数绝对值）。"""
    _apply_style()
    df = importances.copy()
    df = df.head(top_k).iloc[::-1]

    fig, ax = plt.subplots(figsize=(6.0, 0.3 * len(df) + 1.5))
    y = np.arange(len(df))
    ax.barh(y, df["importance"].astype(float).values, color=_ACCENT, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(df["feature"].tolist())
    ax.set_xlabel(df.get("source", pd.Series(["importance"] * len(df)))[0] if "source" in df else "importance")
    ax.set_title(f"Top-{top_k} feature importance", loc="left")
    fig.tight_layout()
    return _save(fig, out_dir, name)


def build_all_paper_figures(
    comparison: Optional[pd.DataFrame] = None,
    ablation: Optional[pd.DataFrame] = None,
    fold_metrics: Optional[Dict[str, List[Dict]]] = None,
    importances: Optional[pd.DataFrame] = None,
    out_dir: Path = PAPER_FIGURES,
) -> Dict[str, Dict[str, str]]:
    """生成全部论文图，返回 {figure_key: {ext: path}}。"""
    figures: Dict[str, Dict[str, str]] = {}
    if comparison is not None:
        figures["fig01_model_comparison"] = figure_model_comparison(comparison, out_dir)
    if ablation is not None:
        figures["fig02_ablation"] = figure_ablation(ablation, out_dir)
    if fold_metrics:
        figures["fig03_cv_folds"] = figure_cv_folds(fold_metrics, out_dir)
    if importances is not None:
        figures["fig04_feature_importance"] = figure_feature_importance(importances, out_dir)
    return figures
