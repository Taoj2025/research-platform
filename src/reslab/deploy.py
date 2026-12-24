"""阶段 9：模型部署。

三件事：
1. **ONNX 导出**：把「特征管道 + 模型」整条 Pipeline 导出为 ONNX，
   保证线上推理用的是与训练完全一致的预处理（杜绝 train/serve skew）。
2. **数值一致性校验**：ONNX 推理结果必须与 sklearn 原生结果一致（容差内），
   不一致即报错——这是部署前的硬门槛。
3. **MLflow Registry**：模型注册与版本管理。
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .paths import ONNX, ROOT


def export_to_onnx(
    pipeline,
    feature_cols: List[str],
    out_dir: Path = ONNX,
    name: str = "model",
    opset: int = 15,
) -> Dict[str, str]:
    """把完整 Pipeline 导出为 ONNX。

    feature_cols 决定输入列顺序；调用方必须保证推理端按同一顺序传参。
    """
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{name}.onnx"

    # 初始类型用 (None, n_features) 表示动态批大小
    initial_type = [("float_input", FloatTensorType([None, len(feature_cols)]))]
    onnx_model = convert_sklearn(pipeline, initial_types=initial_type, target_opset=opset)

    # 只改输入名；输出名由转换器决定（分类器有 label/probability 两个输出，
    # 强行改名会造成类型不匹配）
    onnx_model.graph.input[0].name = "float_input"

    onnx_model.metadata_props.add(key="feature_names", value=",".join(feature_cols))
    onnx_model.metadata_props.add(key="n_features", value=str(len(feature_cols)))

    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    return {"onnx_path": str(onnx_path), "n_features": str(len(feature_cols))}


def _probabilities_from_session(session, sample: np.ndarray) -> np.ndarray:
    """从 ONNX session 取正类概率矩阵 (n_samples, 2)。

    skl2onnx 导出的分类器有两个输出：
    - output_label：int64 标签
    - output_probability：ZipMap 序列（形如 [{0: p0, 1: p1}, ...]）或普通二维张量
    这里按输出名定位概率输出，并兼容两种表示形式。
    """
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: sample})
    output_names = [o.name for o in session.get_outputs()]

    # 优先按名字匹配概率输出
    for name, value in zip(output_names, outputs):
        if "probab" not in name.lower():
            continue
        arr = np.asarray(value)
        if arr.dtype == object:
            # ZipMap：元素为 {class_idx: prob}
            rows = [np.asarray(list(d.values()), dtype=np.float64) for d in arr]
            return np.vstack(rows)
        if arr.ndim == 2:
            return arr.astype(np.float64)
        if arr.ndim == 1:
            return np.column_stack([1.0 - arr, arr]).astype(np.float64)

    # 回退：取第一个二维浮点输出
    for value in outputs:
        arr = np.asarray(value)
        if arr.ndim == 2 and arr.dtype.kind == "f":
            return arr.astype(np.float64)

    raise RuntimeError("[deploy] 未能从 ONNX 输出中定位概率张量")


def verify_onnx(
    onnx_path: Path,
    pipeline,
    X: pd.DataFrame,
    feature_cols: List[str],
    tolerance: float = 1e-5,
) -> Dict[str, float]:
    """校验 ONNX 与 sklearn 推理结果一致。

    返回一致性指标（最大绝对误差等）；不一致超容差则抛 RuntimeError。
    """
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    sample = X[feature_cols].to_numpy(dtype=np.float32)
    onnx_proba = _probabilities_from_session(session, sample)

    sklearn_proba = pipeline.predict_proba(sample)

    max_abs_diff = float(np.max(np.abs(onnx_proba - sklearn_proba)))
    pred_match = float(
        np.mean(np.argmax(onnx_proba, axis=1) == np.argmax(sklearn_proba, axis=1))
    )

    if max_abs_diff > tolerance:
        raise RuntimeError(
            f"[deploy] ONNX 与 sklearn 推理结果不一致：最大绝对误差 {max_abs_diff:.2e} "
            f"超过容差 {tolerance:.2e}，禁止部署"
        )

    return {
        "onnx_max_abs_diff": max_abs_diff,
        "onnx_prediction_agreement": pred_match,
        "n_samples": float(len(sample)),
    }


def predict_onnx(onnx_path: Path, X: pd.DataFrame, feature_cols: List[str]) -> np.ndarray:
    """用 ONNX 模型推理，返回正类概率。"""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    sample = X[feature_cols].to_numpy(dtype=np.float32)
    proba = _probabilities_from_session(session, sample)
    return proba[:, 1]


def register_model(
    pipeline,
    feature_cols: List[str],
    run_id: Optional[str] = None,
    model_name: str = "reslab-breast-cancer",
    description: Optional[str] = None,
) -> Dict[str, str]:
    """把 Pipeline 注册进 MLflow Model Registry，返回注册信息。

    若当前已有活跃 run（run_id 传入且与活跃 run 一致），直接复用它，
    不再开新 run —— 否则 MLflow 会报 "already active"。
    """
    import mlflow
    from mlflow.models import infer_signature

    from .paths import MLFLOW_DB

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")

    # 用一份样例数据推断签名，保证线上输入 schema 明确
    sample = pd.DataFrame([{c: 0.0 for c in feature_cols}])
    signature = infer_signature(sample, pipeline.predict_proba(sample))

    active = mlflow.active_run()
    reuse_active = active is not None and (run_id is None or active.info.run_id == run_id)

    if reuse_active:
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=sample,
            registered_model_name=model_name,
        )
        used_run_id = active.info.run_id
    else:
        with mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run() as run:
            model_info = mlflow.sklearn.log_model(
                pipeline,
                name="model",
                signature=signature,
                input_example=sample,
                registered_model_name=model_name,
            )
            used_run_id = run.info.run_id

    return {
        "model_name": model_name,
        "version": str(model_info.registered_model_version),
        "run_id": used_run_id,
        "uri": model_info.model_uri,
    }


def list_registered_models() -> List[Dict[str, str]]:
    """列出已注册模型及其版本。"""
    import mlflow

    from .paths import MLFLOW_DB

    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")
    client = mlflow.MlflowClient()
    out = []
    for rm in client.search_registered_models():
        versions = client.search_model_versions(f"name='{rm.name}'")
        for v in versions:
            out.append(
                {
                    "name": rm.name,
                    "version": str(v.version),
                    "run_id": v.run_id,
                    "status": str(v.status),
                    "source": str(v.source),
                }
            )
    return out
