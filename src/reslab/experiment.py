"""阶段 7/8 扩展：实验方法学。

在基础训练之上提供四件套：
- **交叉验证**：k 折分层 CV，给出均值±标准差而非单点切分结果。
- **超参搜索**：Optuna TPE 搜索，目标为交叉验证 roc_auc。
- **消融实验**：逐项移除特征管道组件，量化各组件贡献。
- **多模型对比**：同一数据、同一 CV 协议下横向评测候选模型。

设计要点：所有方法共用同一份 CV 划分（同一 seed 生成的同一组折），
避免因切分差异造成模型间不可比。
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .features import build_feature_pipeline
from .model import MODEL_REGISTRY

# 消融实验的组件开关：(组件名, 是否启用)
ABLATION_COMPONENTS = ("scaler",)


@dataclass
class CVResult:
    """一次交叉验证的结果。"""

    model_name: str
    params: Dict
    cv_mean: Dict[str, float] = field(default_factory=dict)
    cv_std: Dict[str, float] = field(default_factory=dict)
    fold_metrics: List[Dict[str, float]] = field(default_factory=list)

    def summary(self) -> Dict[str, float]:
        out = {}
        for key, mean in self.cv_mean.items():
            out[f"cv_{key}_mean"] = round(float(mean), 6)
            out[f"cv_{key}_std"] = round(float(self.cv_std[key]), 6)
        return out


def make_cv(n_splits: int = 5, seed: int = 42) -> StratifiedKFold:
    """分层 k 折，保证每折类别分布一致。"""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def _fit_predict_fold(pipeline, X_train, y_train, X_test, y_test) -> Dict[str, float]:
    """在单折上训练并返回该折指标。"""
    pipeline = clone(pipeline)
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }
    if hasattr(pipeline, "predict_proba"):
        y_proba = pipeline.predict_proba(X_test)
        metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba[:, 1]))
    return metrics


def cross_validate(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> Tuple[Dict[str, float], Dict[str, float], List[Dict[str, float]]]:
    """执行 k 折交叉验证，返回 (均值, 标准差, 每折明细)。"""
    fold_metrics: List[Dict[str, float]] = []
    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        metrics = _fit_predict_fold(
            pipeline, X.iloc[train_idx], y.iloc[train_idx], X.iloc[test_idx], y.iloc[test_idx]
        )
        metrics["fold"] = fold
        fold_metrics.append(metrics)

    keys = [k for k in fold_metrics[0] if k != "fold"]
    mean = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}
    std = {k: float(np.std([m[k] for m in fold_metrics])) for k in keys}
    return mean, std, fold_metrics


def evaluate_model(
    model_name: str,
    params: Dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
    feature_cols: Sequence[str],
) -> CVResult:
    """对单个候选模型做交叉验证。"""
    from .model import MODEL_REGISTRY as REG

    pipeline = _make_pipeline(model_name, params, seed, feature_cols)
    mean, std, folds = cross_validate(pipeline, X, y, cv)
    return CVResult(model_name=model_name, params=dict(params), cv_mean=mean, cv_std=std, fold_metrics=folds)


def _make_pipeline(model_name: str, params: Dict, seed: int, feature_cols: Sequence[str]):
    """组装 特征管道 + 模型 的完整 Pipeline（与 run.py 保持同构）。"""
    from sklearn.pipeline import Pipeline

    feat_pipe = build_feature_pipeline(list(feature_cols))
    model = MODEL_REGISTRY[model_name](dict(params), seed)
    return Pipeline(steps=[("features", feat_pipe), ("model", model)])


def compare_models(
    candidates: Dict[str, Dict],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
    feature_cols: Sequence[str],
) -> List[CVResult]:
    """多模型横向对比：同一 CV 协议下评测每个候选模型。"""
    results = []
    for name, params in candidates.items():
        if name not in MODEL_REGISTRY:
            raise ValueError(f"[experiment] 未知模型类型: {name}")
        results.append(evaluate_model(name, params, X, y, cv, seed, feature_cols))
    return results


def comparison_table(results: List[CVResult]) -> pd.DataFrame:
    """把多模型对比结果整理成论文级表格（按 roc_auc 降序）。"""
    rows = []
    for r in results:
        row = {"model": r.model_name}
        for key in ("accuracy", "f1", "roc_auc"):
            if key in r.cv_mean:
                row[f"{key}_mean"] = round(r.cv_mean[key], 6)
                row[f"{key}_std"] = round(r.cv_std[key], 6)
        rows.append(row)
    df = pd.DataFrame(rows)
    if "roc_auc_mean" in df.columns:
        df = df.sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    return df


def ablation_study(
    model_name: str,
    params: Dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
    feature_cols: Sequence[str],
) -> pd.DataFrame:
    """消融实验：逐项关闭特征管道组件，量化其贡献。

    当前组件集：scaler（标准化）。关闭 scaler 即用原始量纲训练。
    """
    rows = []

    full = evaluate_model(model_name, params, X, y, cv, seed, feature_cols)
    rows.append(
        {
            "variant": "full",
            "removed": "-",
            "roc_auc_mean": round(full.cv_mean.get("roc_auc", float("nan")), 6),
            "roc_auc_std": round(full.cv_std.get("roc_auc", float("nan")), 6),
            "f1_mean": round(full.cv_mean.get("f1", float("nan")), 6),
            "delta_roc_auc": 0.0,
        }
    )

    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    for component in ABLATION_COMPONENTS:
        if component == "scaler":
            preprocessor = ColumnTransformer(
                transformers=[("passthrough", "passthrough", list(feature_cols))],
                remainder="drop",
            )
        else:
            continue

        model = MODEL_REGISTRY[model_name](dict(params), seed)
        pipeline = Pipeline(steps=[("features", Pipeline(steps=[("preprocess", preprocessor)])), ("model", model)])
        mean, std, _ = cross_validate(pipeline, X, y, cv)
        rows.append(
            {
                "variant": f"without_{component}",
                "removed": component,
                "roc_auc_mean": round(mean.get("roc_auc", float("nan")), 6),
                "roc_auc_std": round(std.get("roc_auc", float("nan")), 6),
                "f1_mean": round(mean.get("f1", float("nan")), 6),
                "delta_roc_auc": round(
                    mean.get("roc_auc", float("nan")) - full.cv_mean.get("roc_auc", float("nan")), 6
                ),
            }
        )

    return pd.DataFrame(rows)


def tune_hyperparams(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    seed: int,
    feature_cols: Sequence[str],
    n_trials: int = 20,
    study_name: Optional[str] = None,
) -> Tuple[Dict, "optuna.study.Study"]:
    """Optuna 超参搜索，目标为交叉验证 roc_auc。

    返回 (最优超参, study)。study 供后续查看 trial 明细。
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = _suggest_params(model_name, trial)
        mean, _, _ = cross_validate(
            _make_pipeline(model_name, params, seed, feature_cols), X, y, cv
        )
        return float(mean.get("roc_auc", 0.0))

    study = optuna.create_study(
        direction="maximize",
        study_name=study_name,
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    return dict(study.best_params), study


def _suggest_params(model_name: str, trial) -> Dict:
    """按模型定义各自的搜索空间。"""
    if model_name == "logistic":
        # sklearn 1.10 起 C 被 alpha 取代（alpha = 1/C）
        return {
            "alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True),
            "max_iter": trial.suggest_int("max_iter", 200, 2000),
            "solver": "lbfgs",
        }
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        }
    if model_name == "gradient_boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
        }
    if model_name == "knn":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", 1, 30),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
        }
    if model_name == "svc":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e3, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1e1, log=True),
            "kernel": "rbf",
        }
    if model_name == "lda":
        return {"solver": trial.suggest_categorical("solver", ["svd", "lsqr"])}
    if model_name == "gaussian_nb":
        return {"var_smoothing": trial.suggest_float("var_smoothing", 1e-12, 1e-6, log=True)}

    raise ValueError(f"[experiment] 模型 {model_name} 未定义搜索空间")


def save_results(
    comparison: pd.DataFrame,
    ablation: Optional[pd.DataFrame],
    best_params: Optional[Dict],
    out_dir: Path,
    prefix: str = "experiment",
) -> Dict[str, str]:
    """落盘对比表、消融表与最优超参，返回各产物路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    comp_path = out_dir / f"{prefix}_model_comparison.csv"
    comparison.to_csv(comp_path, index=False, encoding="utf-8-sig")
    paths["comparison_csv"] = str(comp_path)

    if ablation is not None:
        abl_path = out_dir / f"{prefix}_ablation.csv"
        ablation.to_csv(abl_path, index=False, encoding="utf-8-sig")
        paths["ablation_csv"] = str(abl_path)

    if best_params is not None:
        params_path = out_dir / f"{prefix}_best_params.json"
        params_path.write_text(json.dumps(best_params, indent=2, ensure_ascii=False), encoding="utf-8")
        paths["best_params_json"] = str(params_path)

    return paths
