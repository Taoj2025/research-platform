"""阶段 7/8 入口：完整建模实验（交叉验证 → 超参搜索 → 消融 → 多模型对比）。

与 run.py 的分工：
- run.py：单模型、单切分的**基线**实验，作为可复现性锚点（指标必须稳定）。
- experiment_runner.py：**方法学**实验，产出对比表/消融表/最优超参，回答「哪个模型更好、为什么」。

两者共享同一套数据处理与特征管道，保证结论可比。
"""

import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import mlflow
import pandas as pd

from .contract import load_contract
from .experiment import (
    ablation_study,
    compare_models,
    comparison_table,
    make_cv,
    save_results,
    tune_hyperparams,
)
from .model import MODEL_REGISTRY
from .paper_figures import build_all_paper_figures
from .paths import DATA_PROCESSED, MLFLOW_DB, MLRUNS, REPORTS, file_uri
from .provenance import collect
from .seed import set_seed

# sklearn 收敛警告在 CV 里会刷屏，统一降噪但保留可查
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def _default_candidates() -> Dict[str, Dict]:
    """默认对比候选：每个模型一套合理默认超参。"""
    return {
        "logistic": {"max_iter": 2000},
        "random_forest": {"n_estimators": 100, "max_depth": 5},
        "gradient_boosting": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
        "knn": {"n_neighbors": 5},
        "lda": {"solver": "svd"},
        "gaussian_nb": {},
    }


def run_methodology_experiment(cfg) -> dict:
    """执行完整方法学实验，返回结果摘要。"""
    seed = cfg.seed
    set_seed(seed)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")
    exp_name = cfg.get("experiment_name", "reslab_p0") + "_methodology"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=file_uri(MLRUNS))
    mlflow.set_experiment(exp_name)

    contract = load_contract(cfg)
    dataset = cfg.dataset.name
    target = cfg.dataset.target

    processed = DATA_PROCESSED / dataset / "breast_cancer.parquet"
    if not processed.exists():
        raise FileNotFoundError(
            f"[experiment] 未找到 processed 数据 {processed}，请先运行 uv run python run.py"
        )

    df = pd.read_parquet(processed)
    X = df.drop(columns=[target])
    y = df[target]
    feature_cols = list(X.columns)

    n_splits = int(cfg.get("cv", {}).get("n_splits", 5))
    n_trials = int(cfg.get("tuning", {}).get("n_trials", 20))
    tune_model = cfg.get("tuning", {}).get("model", "logistic")

    candidates = _default_candidates()
    if cfg.get("candidates"):
        candidates = {k: dict(v) for k, v in dict(cfg.candidates).items()}

    cv = make_cv(n_splits=n_splits, seed=seed)

    with mlflow.start_run(run_name=f"methodology-{cfg.get('model_name', 'multi')}") as run:
        # 1) 多模型交叉验证对比
        results = compare_models(candidates, X, y, cv, seed, feature_cols)
        comparison = comparison_table(results)
        comparison.attrs["n_splits"] = n_splits
        mlflow.log_table(comparison, artifact_file="model_comparison.parquet")

        # 2) 超参搜索
        best_params, study = tune_hyperparams(
            tune_model, X, y, cv, seed, feature_cols, n_trials=n_trials
        )
        mlflow.log_params({f"tuned_{k}": v for k, v in best_params.items()})
        mlflow.log_metric("tuned_cv_roc_auc", float(study.best_value))

        # 3) 消融实验（以调优后的模型为例）
        ablation = ablation_study(tune_model, best_params, X, y, cv, seed, feature_cols)
        mlflow.log_table(ablation, artifact_file="ablation.parquet")

        # 4) 落盘
        out_dir = REPORTS / "experiments"
        paths = save_results(comparison, ablation, best_params, out_dir)

        # 5) 论文级图表（一图一脚本，编号绑定）
        fold_metrics = {r.model_name: r.fold_metrics for r in results}
        figures = build_all_paper_figures(
            comparison=comparison, ablation=ablation, fold_metrics=fold_metrics
        )
        for name, ext_paths in figures.items():
            for ext, path in ext_paths.items():
                mlflow.log_artifact(path, artifact_path=f"paper_figures/{name}.{ext}")

        summary = {
            "best_model": str(comparison.iloc[0]["model"]),
            "best_cv_roc_auc": float(comparison.iloc[0]["roc_auc_mean"]),
            "tuned_model": tune_model,
            "tuned_best_params": best_params,
            "tuned_cv_roc_auc": float(study.best_value),
            "n_candidates": len(candidates),
            "cv_n_splits": n_splits,
            **collect(dataset),
        }
        mlflow.log_params({f"summary_{k}": v for k, v in summary.items() if isinstance(v, (str, int, float, bool))})

        print(f"[experiment] 最优模型: {summary['best_model']} (CV roc_auc={summary['best_cv_roc_auc']:.4f})")
        print(f"[experiment] 调优 {tune_model}: roc_auc={summary['tuned_cv_roc_auc']:.4f} params={best_params}")
        print(f"[experiment] 产物 -> {out_dir}")
        print(f"[experiment] 论文图 -> {len(figures)} 张")

        summary["run_id"] = run.info.run_id
        summary["paths"] = paths
        summary["figures"] = figures
        summary["comparison"] = comparison
        summary["ablation"] = ablation
        return summary


def load_comparison_table(prefix: str = "experiment") -> Optional[pd.DataFrame]:
    """读取已落盘的模型对比表。"""
    path = REPORTS / "experiments" / f"{prefix}_model_comparison.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)
