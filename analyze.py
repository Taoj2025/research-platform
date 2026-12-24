"""深度数据分析链入口：EDA(阶段3) + 可视化(阶段4) + 数据挖掘(阶段5)。

用法：
    uv run python analyze.py                          # 默认 PCA 降维 + k=2 聚类
    uv run python analyze.py mining.dim_method=tsne   # 切换降维方法
    uv run python analyze.py mining.n_clusters=3      # 切换聚类数
"""

import hydra
import pandas as pd
from omegaconf import DictConfig

from reslab import mining, viz
from reslab.analysis import run_eda
from reslab.contract import load_contract
from reslab.paths import DATA_PROCESSED, FIGURES


def run_deep_analysis(cfg) -> dict:
    """EDA → 可视化 → 数据挖掘 全链，产出报告与图表。"""
    contract = load_contract(cfg)
    dataset = cfg.dataset.name
    target = cfg.dataset.target
    processed = DATA_PROCESSED / dataset / "breast_cancer.parquet"

    # 阶段 3：EDA（HTML 报告 + 论文级图）
    stats = run_eda(processed, dataset, target)

    # 阶段 4 + 5：交互可视化 + 数据挖掘
    df = pd.read_parquet(processed)
    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols]

    corr = X.corr(numeric_only=True)
    viz.plot_correlation_heatmap(corr, FIGURES / "correlation_heatmap.png")
    viz.plot_correlation_heatmap_html(corr, FIGURES / "correlation_heatmap.html")

    cluster_labels, sil = mining.cluster_analysis(
        X, n_clusters=cfg.mining.n_clusters, seed=cfg.seed
    )
    emb = mining.reduce_dimensions(X, method=cfg.mining.dim_method, seed=cfg.seed)
    viz.plot_embedding(
        emb, df[target].values, cluster_labels, FIGURES / "embedding.png", cfg.mining.dim_method
    )
    viz.plot_embedding_html(
        emb, df[target].values, cluster_labels, FIGURES / "embedding.html", cfg.mining.dim_method
    )

    anom_labels, _ = mining.detect_anomalies(X, cfg.mining.contamination, cfg.seed)
    n_anomalies = int((anom_labels == -1).sum())

    result = {"silhouette": sil, "n_anomalies": n_anomalies, **stats}
    print(
        f"[deep-analysis] silhouette={sil:.4f}, anomalies={n_anomalies}/{len(df)}"
    )
    return result


@hydra.main(version_base=None, config_path="configs", config_name="analyze")
def main(cfg: DictConfig) -> None:
    run_deep_analysis(cfg)


if __name__ == "__main__":
    main()
