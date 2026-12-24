"""阶段 9：FastAPI 推理服务。

用 ONNX 模型提供 REST 推理。关键设计：
- 输入用 pydantic 强校验（线上 schema 与训练一致）。
- 模型在启动时加载一次，常驻内存。
- /health 返回模型版本与特征维度，便于探活与灰度核对。

启动：
    uv run uvicorn serve.app:app --port 8000
    uv run python serve/app.py     # 直接运行亦可
"""

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from reslab.paths import MODELS, ROOT

# 允许从仓库根导入 reslab 包（uv run uvicorn serve.app:app 时 cwd 在仓库根）
if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

MANIFEST_PATH = MODELS / "manifest.json"


class PredictRequest(BaseModel):
    """单条样本的预测请求。字段名与训练特征一一对应。"""

    features: List[float] = Field(
        ...,
        description="按训练时 feature_cols 顺序排列的特征值",
        json_schema_extra={"example": [17.4, 19.2, 122.5, 1512.0, 0.0939, 0.0639, 0.0270, 0.0325]},
    )


class PredictResponse(BaseModel):
    """预测响应。"""

    prediction: int = Field(..., description="预测类别：0=良性, 1=恶性")
    probability: float = Field(..., description="正类（恶性）概率")
    model_version: str
    run_id: str


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: str
    model_name: str
    model_version: str
    n_features: int
    target: str
    run_id: str


class ModelHolder:
    """模型加载器：懒加载 + 常驻。"""

    def __init__(self, manifest_path: Path = MANIFEST_PATH):
        self.manifest_path = manifest_path
        self._session = None
        self._manifest: Optional[Dict] = None

    @property
    def manifest(self) -> Dict:
        if self._manifest is None:
            if not self.manifest_path.exists():
                raise FileNotFoundError(
                    f"[serve] 未找到部署清单 {self.manifest_path}，请先运行 uv run python deploy.py"
                )
            import json

            self._manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return self._manifest

    @property
    def session(self):
        if self._session is None:
            import onnxruntime as ort

            onnx_path = Path(self.manifest["onnx_path"])
            if not onnx_path.exists():
                raise FileNotFoundError(f"[serve] 未找到 ONNX 模型 {onnx_path}")
            self._session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return self._session

    @property
    def feature_cols(self) -> List[str]:
        return list(self.manifest["feature_cols"])

    def predict_proba(self, feature_rows: np.ndarray) -> np.ndarray:
        """返回 (n, 2) 概率矩阵。"""
        from reslab.deploy import _probabilities_from_session

        return _probabilities_from_session(self.session, feature_rows)


holder = ModelHolder()
app = FastAPI(
    title="ResLab 推理服务",
    description="breast_cancer 二分类模型推理接口（ONNX Runtime）",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """健康检查：确认模型可用并返回版本信息。"""
    try:
        m = holder.manifest
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return HealthResponse(
        status="ok",
        model_name=m.get("model_name", "unknown"),
        model_version=m.get("version", "unknown"),
        n_features=int(m.get("n_features", 0)),
        target=m.get("target", "unknown"),
        run_id=m.get("run_id", "unknown"),
    )


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    """单条预测。"""
    return _predict_batch(req.features)


@app.post("/predict/batch", response_model=List[PredictResponse])
def predict_batch(req: PredictRequest) -> List[PredictResponse]:
    """批量预测（复用同一请求体，便于一次提交多行）。"""
    return [_predict_batch(f) for f in req.features] if isinstance(req.features[0], list) else [_predict_batch(req.features)]


def _predict_batch(feature_values: List[float]) -> PredictResponse:
    """执行一次推理。"""
    try:
        m = holder.manifest
        n_features = int(m.get("n_features", 0))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if len(feature_values) != n_features:
        raise HTTPException(
            status_code=422,
            detail=f"特征维度不匹配：期望 {n_features} 个，实际 {len(feature_values)} 个",
        )

    arr = np.asarray([feature_values], dtype=np.float32)
    proba = holder.predict_proba(arr)
    positive = float(proba[0][1])

    return PredictResponse(
        prediction=int(positive >= 0.5),
        probability=positive,
        model_version=str(m.get("version", "unknown")),
        run_id=str(m.get("run_id", "unknown")),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
