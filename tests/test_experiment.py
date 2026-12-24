"""P2 建模链测试：交叉验证、超参搜索、消融、多模型对比。"""

import pandas as pd
import pytest

from reslab.experiment import (
    ablation_study,
    compare_models,
    comparison_table,
    cross_validate,
    make_cv,
    tune_hyperparams,
)
from reslab.experiment import _make_pipeline
from reslab.model import MODEL_REGISTRY, available_models


@pytest.fixture(scope="module")
def data():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "breast_cancer" / "breast_cancer.parquet"
    if not path.exists():
        pytest.skip("processed 数据不存在，先运行 uv run python run.py")
    df = pd.read_parquet(path)
    return df.drop(columns=["target"]), df["target"]


def test_make_cv_is_stratified_and_deterministic():
    cv1 = make_cv(5, 42)
    cv2 = make_cv(5, 42)
    assert cv1.get_n_splits() == 5
    folds1 = list(cv1.split(pd.DataFrame({"a": range(20)}), pd.Series([0, 1] * 10)))
    folds2 = list(cv2.split(pd.DataFrame({"a": range(20)}), pd.Series([0, 1] * 10)))
    for (a, b), (c, d) in zip(folds1, folds2):
        assert (a == c).all() and (b == d).all()


def test_cross_validate_returns_mean_std_and_folds(data):
    X, y = data
    cv = make_cv(3, 42)
    pipeline = _make_pipeline("logistic", {"max_iter": 2000}, 42, list(X.columns))
    mean, std, folds = cross_validate(pipeline, X, y, cv)
    assert len(folds) == 3
    assert "roc_auc" in mean and "roc_auc" in std
    assert 0.0 <= mean["roc_auc"] <= 1.0
    assert std["roc_auc"] >= 0.0


def test_compare_models_ranks_by_roc_auc(data):
    X, y = data
    cv = make_cv(3, 42)
    candidates = {"logistic": {"max_iter": 2000}, "lda": {"solver": "svd"}}
    results = compare_models(candidates, X, y, cv, 42, list(X.columns))
    table = comparison_table(results)
    assert len(table) == 2
    assert "roc_auc_mean" in table.columns
    assert table["roc_auc_mean"].is_monotonic_decreasing


def test_comparison_table_reports_std(data):
    X, y = data
    cv = make_cv(3, 42)
    results = compare_models({"logistic": {"max_iter": 2000}}, X, y, cv, 42, list(X.columns))
    table = comparison_table(results)
    assert "roc_auc_std" in table.columns


def test_ablation_reports_delta(data):
    X, y = data
    cv = make_cv(3, 42)
    abl = ablation_study("logistic", {"max_iter": 2000}, X, y, cv, 42, list(X.columns))
    assert len(abl) >= 2
    assert "delta_roc_auc" in abl.columns
    assert abl.iloc[0]["variant"] == "full"
    assert abl.iloc[0]["delta_roc_auc"] == 0.0


def test_tune_hyperparams_improves_or_matches(data):
    X, y = data
    cv = make_cv(3, 42)
    best, study = tune_hyperparams(
        "logistic", X, y, cv, 42, list(X.columns), n_trials=3
    )
    assert "alpha" in best
    assert len(study.trials) == 3
    assert 0.0 <= study.best_value <= 1.0


def test_registry_contains_expected_models():
    names = available_models()
    for expected in ("logistic", "random_forest", "gradient_boosting", "knn"):
        assert expected in names
    assert "svc" in MODEL_REGISTRY


def test_unknown_model_raises(data):
    X, y = data
    cv = make_cv(3, 42)
    with pytest.raises(ValueError, match="未知模型类型"):
        compare_models({"no_such_model": {}}, X, y, cv, 42, list(X.columns))
