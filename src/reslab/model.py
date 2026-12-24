"""阶段 7：数据预测 / 建模。

按 Hydra 配置构建模型，便于通过 configs/model/*.yaml 切换与扩展。
注册表化的目的是支持「多模型对比」：同一份数据、同一套切分下横向评测多个候选模型。
"""

from typing import Callable, Dict

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# 模型注册表：name -> (构造函数, 默认超参空间)
# 构造函数签名统一为 (params: dict, seed: int) -> estimator
MODEL_REGISTRY: Dict[str, Callable[[dict, int], object]] = {
    "logistic": lambda p, s: LogisticRegression(**p, random_state=s),
    "random_forest": lambda p, s: RandomForestClassifier(**p, random_state=s),
    "gradient_boosting": lambda p, s: GradientBoostingClassifier(**p, random_state=s),
    "lda": lambda p, s: LinearDiscriminantAnalysis(**p),
    "gaussian_nb": lambda p, s: GaussianNB(**p),
    "knn": lambda p, s: KNeighborsClassifier(**p),
    "svc": lambda p, s: SVC(**p, random_state=s, probability=True),
}


def build_model(cfg):
    """根据 cfg.model.name 构建模型实例。"""
    name = cfg.model.name
    params = dict(cfg.model.params)
    seed = cfg.seed

    if name not in MODEL_REGISTRY:
        raise ValueError(f"[model] 未知模型类型: {name}（可用: {sorted(MODEL_REGISTRY)}）")
    return MODEL_REGISTRY[name](params, seed)


def available_models() -> list:
    """已注册的候选模型名列表（按字典序）。"""
    return sorted(MODEL_REGISTRY)
