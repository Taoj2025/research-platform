"""P3 部署链测试：ONNX 导出、一致性校验、推理服务接口。"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from reslab.deploy import export_to_onnx, predict_onnx, verify_onnx
from reslab.features import build_feature_pipeline
from reslab.model import MODEL_REGISTRY
from reslab.paths import MODELS, ONNX

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def fitted_pipeline():
    path = ROOT / "data" / "processed" / "breast_cancer" / "breast_cancer.parquet"
    if not path.exists():
        pytest.skip("processed 数据不存在，先运行 uv run python run.py")
    df = pd.read_parquet(path)
    X = df.drop(columns=["target"])
    y = df["target"]
    feature_cols = list(X.columns)

    pipeline = Pipeline(
        steps=[
            ("features", build_feature_pipeline(feature_cols, use_column_names=False)),
            ("model", MODEL_REGISTRY["logistic"]({"max_iter": 2000}, 42)),
        ]
    )
    pipeline.fit(X, y)
    return pipeline, X, y, feature_cols


def test_export_creates_onnx_file(fitted_pipeline, tmp_path):
    pipeline, X, y, cols = fitted_pipeline
    info = export_to_onnx(pipeline, cols, out_dir=tmp_path)
    p = Path(info["onnx_path"])
    assert p.exists() and p.stat().st_size > 0
    assert info["n_features"] == str(len(cols))


def test_verify_onnx_passes_consistency_gate(fitted_pipeline, tmp_path):
    pipeline, X, y, cols = fitted_pipeline
    info = export_to_onnx(pipeline, cols, out_dir=tmp_path)
    metrics = verify_onnx(Path(info["onnx_path"]), pipeline, X.head(50), cols)
    assert metrics["onnx_max_abs_diff"] < 1e-5
    assert metrics["onnx_prediction_agreement"] == 1.0


def test_onnx_predictions_match_sklearn(fitted_pipeline, tmp_path):
    pipeline, X, y, cols = fitted_pipeline
    info = export_to_onnx(pipeline, cols, out_dir=tmp_path)
    onnx_path = Path(info["onnx_path"])
    proba = predict_onnx(onnx_path, X.head(30), cols)
    expected = pipeline.predict_proba(X.head(30).to_numpy(dtype=np.float32))[:, 1]
    assert np.allclose(proba, expected, atol=1e-5)


def test_verify_onnx_rejects_mismatched_model(fitted_pipeline, tmp_path):
    """把 ONNX 与另一个模型比较，应触发一致性门槛。"""
    pipeline, X, y, cols = fitted_pipeline
    info = export_to_onnx(pipeline, cols, out_dir=tmp_path)

    other = Pipeline(
        steps=[
            ("features", build_feature_pipeline(cols, use_column_names=False)),
            ("model", MODEL_REGISTRY["logistic"]({"max_iter": 2000, "alpha": 100.0}, 42)),
        ]
    )
    other.fit(X, y)
    with pytest.raises(RuntimeError, match="不一致"):
        verify_onnx(Path(info["onnx_path"]), other, X.head(50), cols, tolerance=1e-8)


def test_manifest_exists_after_deploy():
    manifest_path = MODELS / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("尚未运行 deploy.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "onnx_path" in manifest
    assert manifest["n_features"] == len(manifest["feature_cols"])
    assert Path(manifest["onnx_path"]).exists()


def test_health_endpoint_reports_model():
    from fastapi.testclient import TestClient

    from serve.app import app

    client = TestClient(app)
    resp = client.get("/health")
    if resp.status_code == 503:
        pytest.skip("尚未运行 deploy.py")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_features"] == 30


def test_predict_endpoint_returns_valid_probability():
    from fastapi.testclient import TestClient

    from serve.app import app

    client = TestClient(app)
    health = client.get("/health")
    if health.status_code == 503:
        pytest.skip("尚未运行 deploy.py")

    feature_cols = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))["feature_cols"]
    resp = client.post("/predict", json={"features": [0.0] * len(feature_cols)})
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in (0, 1)
    assert 0.0 <= body["probability"] <= 1.0


def test_predict_rejects_wrong_dimension():
    from fastapi.testclient import TestClient

    from serve.app import app

    client = TestClient(app)
    if client.get("/health").status_code == 503:
        pytest.skip("尚未运行 deploy.py")
    resp = client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 422
