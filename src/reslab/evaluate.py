"""阶段 8：实验结果评估。

计算指标、生成论文级图表（一图一脚本），返回指标字典。
"""

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")  # 无显示环境也能出图

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    roc_auc_score,
)


def evaluate(
    y_true,
    y_pred,
    y_proba,
    save_fig: Optional[Path] = None,
) -> dict:
    """评估二分类模型，返回指标；可选保存混淆矩阵图。"""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba[:, 1])),
    }

    if save_fig is not None:
        save_fig.parent.mkdir(parents=True, exist_ok=True)
        ConfusionMatrixDisplay.from_predictions(y_true, y_pred)
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.savefig(save_fig, dpi=150)
        plt.close()

    return metrics
