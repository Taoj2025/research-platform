"""阶段 9 入口：模型部署流水线。

流程：训练 Pipeline → ONNX 导出 → 数值一致性校验 → MLflow Registry 注册 → 写服务清单。

用法：
    uv run python deploy.py
"""

import json
import warnings
from pathlib import Path
from typing import Dict, Optional

import mlflow
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .deploy import export_to_onnx, list_registered_models, register_model, verify_onnx
from .features import build_feature_pipeline
from .model import build_model
from .paths import DATA_PROCESSED, MLFLOW_DB, MLRUNS, MODELS, REPORTS, file_uri
from .provenance import collect
from .seed import set_seed

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")


def run_deploy(cfg) -> dict:
    """执行部署流水线，返回部署清单。"""
    from omegaconf import OmegaConf

    seed = cfg.seed
    set_seed(seed)

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")
    exp_name = cfg.get("experiment_name", "reslab_p0") + "_deploy"
    if mlflow.get_experiment_by_name(exp_name) is None:
        mlflow.create_experiment(exp_name, artifact_location=file_uri(MLRUNS))
    mlflow.set_experiment(exp_name)

    dataset = cfg.dataset.name
    target = cfg.dataset.target
    processed = DATA_PROCESSED / dataset / "breast_cancer.parquet"
    if not processed.exists():
        raise FileNotFoundError(
            f"[deploy] 未找到 processed 数据 {processed}，请先运行 uv run python run.py"
        )

    df = pd.read_parquet(processed)
    X = df.drop(columns=[target])
    y = df[target]
    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.dataset.split.test_size, random_state=seed,
        stratify=y if cfg.dataset.split.stratify else None,
    )

    # 完整 Pipeline：特征管道 + 模型（与训练/评估完全同构）
    # ONNX 导出要求按列索引选择特征（输入是张量，无列名）
    pipeline = Pipeline(
        steps=[
            ("features", build_feature_pipeline(feature_cols, use_column_names=False)),
            ("model", build_model(cfg)),
        ]
    )
    pipeline.fit(X_train, y_train)

    with mlflow.start_run(run_name=f"deploy-{cfg.model.name}") as run:
        # 1) ONNX 导出
        export_info = export_to_onnx(pipeline, feature_cols)
        onnx_path = Path(export_info["onnx_path"])

        # 2) 数值一致性校验（部署硬门槛，不一致即失败）
        consistency = verify_onnx(onnx_path, pipeline, X_test, feature_cols)
        mlflow.log_metrics(consistency)
        mlflow.log_params({f"deploy_{k}": v for k, v in export_info.items()})

        # 3) 注册到 MLflow Registry
        registration = register_model(
            pipeline,
            feature_cols,
            run_id=run.info.run_id,
            model_name=cfg.get("registry_name", "reslab-breast-cancer"),
            description=f"breast_cancer classifier ({cfg.model.name}), seed={seed}",
        )
        mlflow.log_params({f"registry_{k}": v for k, v in registration.items()})

        # 4) 写部署清单（服务据此加载模型）
        MODELS.mkdir(parents=True, exist_ok=True)
        manifest = {
            "model_name": registration["model_name"],
            "version": registration["version"],
            "run_id": run.info.run_id,
            "onnx_path": str(onnx_path),
            "feature_cols": feature_cols,
            "n_features": len(feature_cols),
            "target": target,
            "dataset": dataset,
            "sklearn_model_uri": registration["uri"],
            "consistency": consistency,
            "seed": seed,
            **collect(dataset),
        }
        manifest_path = MODELS / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(onnx_path))
        mlflow.log_artifact(str(manifest_path))

        print(f"[deploy] ONNX 导出 -> {onnx_path}")
        print(
            f"[deploy] 一致性校验通过：最大绝对误差={consistency['onnx_max_abs_diff']:.2e}, "
            f"预测一致率={consistency['onnx_prediction_agreement']:.4f}"
        )
        print(f"[deploy] 注册 {registration['model_name']} v{registration['version']} (run={run.info.run_id})")
        print(f"[deploy] 部署清单 -> {manifest_path}")

        manifest["run_id"] = run.info.run_id
        return manifest


def show_registry() -> None:
    """打印已注册模型清单。"""
    models = list_registered_models()
    if not models:
        print("[registry] 尚无已注册模型，先运行 uv run python deploy.py")
        return
    print(f"[registry] 共 {len(models)} 个版本：")
    for m in models:
        print(f"  - {m['name']} v{m['version']}  status={m['status']}  run={m['run_id']}")
