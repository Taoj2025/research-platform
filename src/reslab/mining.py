"""阶段 5：数据挖掘。

聚类、异常检测、降维。输入特征矩阵 X，内部统一标准化。
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _scale(X: np.ndarray) -> np.ndarray:
    return StandardScaler().fit_transform(X)


def reduce_dimensions(X: np.ndarray, method: str = "pca", n_components: int = 2, seed: int = 42):
    """降维到低维空间（PCA / t-SNE），用于可视化与模式发现。"""
    X = _scale(X)
    if method == "pca":
        return PCA(n_components=n_components, random_state=seed).fit_transform(X)
    if method == "tsne":
        return TSNE(
            n_components=n_components,
            random_state=seed,
            perplexity=min(30, len(X) - 1),
        ).fit_transform(X)
    raise ValueError(f"[mining] 未知降维方法: {method}")


def cluster_analysis(X: np.ndarray, n_clusters: int = 2, seed: int = 42):
    """KMeans 聚类，返回 (标签, 轮廓系数)。"""
    X = _scale(X)
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10).fit(X)
    sil = silhouette_score(X, km.labels_)
    return km.labels_, float(sil)


def detect_anomalies(X: np.ndarray, contamination: float = 0.05, seed: int = 42):
    """IsolationForest 异常检测，返回 (标签, 异常分数)。标签 -1=异常, 1=正常。"""
    X = _scale(X)
    iso = IsolationForest(contamination=contamination, random_state=seed).fit(X)
    return iso.predict(X), iso.decision_function(X)
