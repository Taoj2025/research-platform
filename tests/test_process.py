"""数据处理阶段测试：interim 中间层、契约校验接入、质量报告产出。"""

import json

import pandas as pd
import pytest

from reslab.paths import DATA_INTERIM, DATA_PROCESSED, REPORTS
from reslab.process import process


def test_process_produces_interim_and_processed(contract):
    out_path, meta = process(contract, "breast_cancer", "target")

    assert out_path.exists()
    assert meta["raw_rows"] == meta["processed_rows"]
    assert meta["n_features"] == 30

    interim_path = DATA_INTERIM / "breast_cancer" / "breast_cancer.parquet"
    assert interim_path.exists()
    assert pd.read_parquet(interim_path).shape == pd.read_parquet(out_path).shape


def test_processed_output_satisfies_contract(contract):
    out_path, _ = process(contract, "breast_cancer", "target")
    df = pd.read_parquet(out_path)
    assert df["target"].dtype == "int8"
    assert df.isna().sum().sum() == 0
    assert set(df["target"].unique()) <= {0, 1}


def test_quality_report_written(contract):
    _, meta = process(contract, "breast_cancer", "target")
    report_path = REPORTS / "quality_breast_cancer.json"
    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["processed_rows"] == meta["processed_rows"]
    assert report["missing_cells"] == 0
    assert report["target_positive_rate"] > 0.5


def test_contract_snapshot_written(contract):
    process(contract, "breast_cancer", "target")
    snapshot = DATA_PROCESSED / "breast_cancer" / "contract_snapshot.yaml"
    assert snapshot.exists()
    assert "schema" in snapshot.read_text(encoding="utf-8")


def test_process_is_idempotent(contract):
    first, meta_first = process(contract, "breast_cancer", "target")
    second, meta_second = process(contract, "breast_cancer", "target")
    assert first == second
    assert meta_first["processed_rows"] == meta_second["processed_rows"]
    assert pd.read_parquet(first).equals(pd.read_parquet(second))
