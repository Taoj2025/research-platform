"""统一实验入口：run_experiment(cfg)。

借鉴 AgiLab 的 quant/engine.py 范式 —— 所有实验走同一入口，结论可复现。
串起：采集 -> 处理 -> 特征 -> 建模 -> 评估 -> MLflow 追踪。
"""

from datetime import datetime

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .analysis import run_eda
from .contract import load_contract
from .evaluate import evaluate
from .features import build_feature_pipeline
from .ingest import ingest
from .model import build_model
from .paths import FIGURES, MLFLOW_DB, MLRUNS, REPORTS, file_uri
from .process import process
from .provenance import collect
from .seed import set_seed


def _ensure_experiment(cfg) -> None:
    """确保实验存在，并把 artifact 根目录锚定到项目的 mlruns/（不依赖 cwd）。"""
    name = cfg.experiment_name
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=file_uri(MLRUNS))
    mlflow.set_experiment(name)


def run_experiment(cfg) -> dict:
    """执行一次完整实验，返回指标与 run_id。"""
    set_seed(cfg.seed)

    # MLflow 3.x：文件后端已弃用，改用 SQLite 后端
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")
    _ensure_experiment(cfg)

    with mlflow.start_run(run_name=f"{cfg.model.name}-{datetime.now():%H%M%S}") as run:
        # 阶段 1：采集
        ingest(cfg.dataset.name)

        # 阶段 2：处理（契约强校验 + interim 中间层）
        contract = load_contract(cfg)
        processed_path, meta = process(contract, cfg.dataset.name, cfg.dataset.target)

        # 阶段 3：EDA（分析报告 + 论文级图）
        eda_stats = run_eda(processed_path, cfg.dataset.name, cfg.dataset.target)

        # 读取建模就绪数据
        df = pd.read_parquet(processed_path)
        target = cfg.dataset.target
        X = df.drop(columns=[target])
        y = df[target]
        feature_cols = list(X.columns)

        # 阶段 6：特征 + 阶段 7：模型，组成完整 Pipeline
        feat_pipe = build_feature_pipeline(feature_cols)
        model = build_model(cfg)
        pipeline = Pipeline(steps=[("features", feat_pipe), ("model", model)])

        # 训练/测试切分（分层抽样，保证类别分布一致）
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=cfg.dataset.split.test_size,
            random_state=cfg.seed,
            stratify=y if cfg.dataset.split.stratify else None,
        )

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)

        # 阶段 8：评估 + 图表
        fig_path = FIGURES / "confusion_matrix.png"
        metrics = evaluate(y_test, y_pred, y_proba, save_fig=fig_path)

        # 记录到 MLflow：参数 + 指标 + 溯源（代码 commit / 数据版本 / 契约版本）
        params = {
            "model": cfg.model.name,
            "seed": cfg.seed,
            "test_size": cfg.dataset.split.test_size,
            **dict(cfg.model.params),
            **{f"data_{k}": v for k, v in meta.items()},
            "eda_n_rows": eda_stats["n_rows"],
            "eda_n_features": eda_stats["n_features"],
            **collect(cfg.dataset.name),
        }
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(fig_path))
        mlflow.log_artifact(str(REPORTS / f"eda_{cfg.dataset.name}.html"))
        mlflow.sklearn.log_model(pipeline, name="model", input_example=X_test.head(1))

        result = {**metrics, "run_id": run.info.run_id, "model": cfg.model.name}
        print(f"[run] run_id = {run.info.run_id}")
        print(f"[run] metrics = {metrics}")
        return result
