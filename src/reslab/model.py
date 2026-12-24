"""阶段 7：数据预测 / 建模。

按 Hydra 配置构建模型，便于通过 configs/model/*.yaml 切换与扩展。
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_model(cfg):
    """根据 cfg.model.name 构建模型实例。"""
    name = cfg.model.name
    params = dict(cfg.model.params)
    seed = cfg.seed

    if name == "logistic":
        return LogisticRegression(**params, random_state=seed)
    if name == "random_forest":
        return RandomForestClassifier(**params, random_state=seed)

    raise ValueError(f"[model] 未知模型类型: {name}")
