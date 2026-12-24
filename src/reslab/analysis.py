"""阶段 3：数据分析（EDA）。

产出可复现的 EDA 报告：数值特征分布图 + 目标变量关联图 + HTML 统计摘要。
设计原则「一图一脚本」：图与数据同源，均由本模块从 processed 数据生成。
"""

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .paths import FIGURES, REPORTS


def _plot_feature_distributions(df: pd.DataFrame, feature_cols: List[str], out_path: Path) -> Path:
    """所有数值特征的直方图网格（排除目标列）。"""
    n = len(feature_cols)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.4 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, col in zip(axes, feature_cols):
        ax.hist(df[col].dropna(), bins=30, color="#0FDC78", edgecolor="none")
        ax.set_title(col, fontsize=8)
        ax.tick_params(labelsize=6)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_target_association(df: pd.DataFrame, feature_cols: List[str], target: str, out_path: Path) -> Path:
    """各特征与目标变量的相关性（Pearson）。"""
    corr = df[feature_cols + [target]].corr(numeric_only=True)[target].drop(target)
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(7.0, max(4.0, 0.22 * len(corr))))
    colors = ["#0FDC78" if v > 0 else "#80C1FF" for v in corr]
    ax.barh(range(len(corr)), corr.values, color=colors)
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.index, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Pearson r with target", fontsize=9)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_target_distribution(df: pd.DataFrame, target: str, out_path: Path) -> Path:
    """目标变量类别分布。"""
    counts = df[target].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(4.0, 3.2))
    ax.bar([str(i) for i in counts.index], counts.values, color="#0FDC78")
    ax.set_xlabel(target, fontsize=9)
    ax.set_ylabel("count", fontsize=9)
    ax.tick_params(labelsize=8)
    for x, v in enumerate(counts.values):
        ax.text(x, v, str(v), ha="center", va="bottom", fontsize=8)
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _build_html(stats: Dict, figures: Dict[str, Path], dataset_name: str) -> str:
    """把统计摘要与图路径拼成自包含的 HTML 报告。"""
    dist_rows = "".join(
        f"<tr><td>{k}</td><td>{v['mean']:.4f}</td><td>{v['std']:.4f}</td>"
        f"<td>{v['min']:.4f}</td><td>{v['max']:.4f}</td></tr>"
        for k, v in stats["feature_stats"].items()
    )
    corr_rows = "".join(
        f"<tr><td>{k}</td><td>{v:+.4f}</td></tr>" for k, v in stats["top_correlations"].items()
    )
    fig_blocks = "".join(
        f'<figure><img src="{p.name}" alt="{title}"><figcaption>{title}</figcaption></figure>'
        for title, p in figures.items()
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>EDA 报告 - {dataset_name}</title>
<style>
  body {{ font-family: "PingFang SC", system-ui, sans-serif; margin: var(--pad, 32px); color: #171717; }}
  h1 {{ font-size: 20px; margin-bottom: 4px; }}
  .meta {{ color: #52525B; font-size: 13px; margin-bottom: 24px; }}
  table {{ border-collapse: collapse; margin-bottom: 28px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid rgba(23,23,23,0.12); padding: 6px 14px 6px 0; text-align: left; }}
  th {{ font-weight: 500; color: #52525B; }}
  figure {{ margin: 0 0 28px; }}
  img {{ max-width: 100%; border: 1px solid rgba(23,23,23,0.12); border-radius: 8px; }}
  figcaption {{ color: #52525B; font-size: 13px; margin-top: 6px; }}
</style>
</head>
<body>
<h1>EDA 报告 — {dataset_name}</h1>
<div class="meta">
  契约版本 {stats['contract_version']} · 样本数 {stats['n_rows']} ·
  特征数 {stats['n_features']} · 目标正类率 {stats['target_positive_rate']:.4f}
</div>

<h2 style="font-size:16px">目标变量分布</h2>
{''.join(f'<tr><th>类别</th><th>样本数</th></tr>' for _ in [0])}
<table><tbody>
{''.join(f'<tr><td>{k}</td><td>{v}</td></tr>' for k, v in stats['target_distribution'].items())}
</tbody></table>

<h2 style="font-size:16px">与目标变量相关性 Top 10</h2>
<table><thead><tr><th>特征</th><th>Pearson r</th></tr></thead><tbody>
{corr_rows}
</tbody></table>

<h2 style="font-size:16px">特征统计</h2>
<table><thead><tr><th>特征</th><th>mean</th><th>std</th><th>min</th><th>max</th></tr></thead><tbody>
{dist_rows}
</tbody></table>

<h2 style="font-size:16px">图</h2>
{fig_blocks}
</body>
</html>
"""


def run_eda(processed_path: Path, dataset_name: str = "breast_cancer", target: str = "target") -> Dict:
    """对 processed 数据执行 EDA，产出图 + HTML 报告，返回统计摘要。"""
    df = pd.read_parquet(processed_path)
    feature_cols = [c for c in df.columns if c != target]

    figures = {
        "目标变量分布": _plot_target_distribution(df, target, FIGURES / f"eda_target_distribution.png"),
        "特征与目标相关性": _plot_target_association(df, feature_cols, target, FIGURES / "eda_target_correlation.png"),
        "特征分布": _plot_feature_distributions(df, feature_cols, FIGURES / "eda_feature_distributions.png"),
    }

    stats = {
        "dataset": dataset_name,
        "n_rows": int(len(df)),
        "n_features": len(feature_cols),
        "contract_version": "1.0",
        "target_distribution": {str(k): int(v) for k, v in df[target].value_counts().items()},
        "target_positive_rate": round(float(df[target].mean()), 6),
        "feature_stats": {
            c: {
                "mean": float(df[c].mean()),
                "std": float(df[c].std()),
                "min": float(df[c].min()),
                "max": float(df[c].max()),
            }
            for c in feature_cols
        },
        "top_correlations": {
            c: float(v)
            for c, v in df[feature_cols + [target]].corr(numeric_only=True)[target]
            .drop(target)
            .abs()
            .sort_values(ascending=False)
            .head(10)
            .items()
        },
    }
    stats["top_correlations"] = {
        c: float(df[feature_cols + [target]].corr(numeric_only=True)[target][c]) for c in stats["top_correlations"]
    }

    REPORTS.mkdir(parents=True, exist_ok=True)
    html_path = REPORTS / f"eda_{dataset_name}.html"
    html_path.write_text(_build_html(stats, figures, dataset_name), encoding="utf-8")

    (REPORTS / f"eda_{dataset_name}.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[eda] 报告完成 -> {html_path} (+{len(figures)} 张图)")
    return stats
