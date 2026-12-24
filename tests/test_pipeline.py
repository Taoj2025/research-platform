"""建模管线测试：切分可复现、Pipeline 打包完整、评估指标口径正确。"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from reslab.evaluate import evaluate
from reslab.features import build_feature_pipeline
from reslab.model import build_model
from reslab.paths import FIGURES, REPORTS
from reslab.analysis import run_eda
from reslab.seed import set_seed

from omegaconf import OmegaConf


@pytest.fixture(scope="module")
def processed():
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "breast_cancer" / "breast_cancer.parquet"
    if not path.exists():
        pytest.skip("processed 数据不存在，先运行 uv run python run.py")
    return pd.read_parquet(path)


def _split(df, seed=42):
    X = df.drop(columns=["target"])
    y = df["target"]
    return train_test_split(X, y, test_size=0.2, random_state=seed, stratify=y)


def test_split_is_reproducible(processed):
    a = _split(processed)
    b = _split(processed)
    for left, right in zip(a, b):
        assert left.equals(right)


def test_pipeline_bundles_features_with_model(processed):
    X_train, _, y_train, _ = _split(processed)
    cfg = OmegaConf.create(
        {"model": {"name": "logistic", "params": {"max_iter": 1000, "alpha": 1.0, "solver": "lbfgs"}}, "seed": 42}
    )
    pipeline = build_feature_pipeline(list(X_train.columns))
    pipeline.steps.append(("model", build_model(cfg)))
    pipeline.fit(X_train, y_train)
    assert [name for name, _ in pipeline.steps] == ["preprocess", "model"]
    assert pipeline.predict(X_train.head(5)).shape == (5,)


def test_unknown_model_raises():
    cfg = OmegaConf.create({"model": {"name": "svm_magic", "params": {}}, "seed": 42})
    with pytest.raises(ValueError, match="未知模型类型"):
        build_model(cfg)


def test_evaluate_returns_expected_metrics():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 0])
    y_proba = np.array([[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.7, 0.3]])
    metrics = evaluate(y_true, y_pred, y_proba)
    assert set(metrics) == {"accuracy", "f1", "roc_auc"}
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_evaluate_saves_confusion_matrix(tmp_path):
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    y_proba = np.array([[0.9, 0.1], [0.1, 0.9]])
    fig = tmp_path / "cm.png"
    evaluate(y_true, y_pred, y_proba, save_fig=fig)
    assert fig.exists() and fig.stat().st_size > 0


def test_eda_writes_report_and_figures(processed, tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "breast_cancer" / "breast_cancer.parquet"
    stats = run_eda(path, "breast_cancer", "target")
    assert stats["n_rows"] == len(processed)
    assert stats["n_features"] == 30
    assert (REPORTS / "eda_breast_cancer.html").exists()
    assert (REPORTS / "eda_breast_cancer.json").exists()
    assert (FIGURES / "eda_feature_distributions.png").exists()
    assert (FIGURES / "eda_target_correlation.png").exists()
    assert (FIGURES / "eda_target_distribution.png").exists()


def test_seed_makes_random_deterministic():
    set_seed(7)
    a = np.random.rand(5)
    set_seed(7)
    b = np.random.rand(5)
    assert np.allclose(a, b)
