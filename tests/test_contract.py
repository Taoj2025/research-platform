"""数据契约层测试：正常数据放行、违规数据拦截、check 表达式解析。"""

import pandas as pd
import pytest
from omegaconf import OmegaConf

from reslab.contract import (
    ContractError,
    _build_schema,
    _parse_check,
    contract_summary,
    load_contract,
    validate,
)


def test_valid_data_passes(contract, raw_df):
    out = validate(raw_df, contract, "target", stage="raw")
    assert len(out) == len(raw_df)
    assert out["target"].dtype == "int8"


def test_target_out_of_range_is_rejected(contract, raw_df):
    bad = raw_df.copy()
    bad.loc[0, "target"] = 7
    with pytest.raises(ContractError):
        validate(bad, contract, "target", stage="raw")


def test_missing_feature_value_is_rejected(contract, raw_df):
    bad = raw_df.copy()
    bad.loc[1, "mean radius"] = None
    with pytest.raises(ContractError):
        validate(bad, contract, "target", stage="raw")


def test_negative_feature_is_rejected(contract, raw_df):
    bad = raw_df.copy()
    bad.loc[2, "mean area"] = -1.0
    with pytest.raises(ContractError):
        validate(bad, contract, "target", stage="raw")


def test_parse_check_supports_documented_syntax():
    assert _parse_check("isin:[0, 1]") is not None
    assert _parse_check("gte:0.0") is not None
    assert _parse_check("lt:10.0") is not None
    assert _parse_check("eq:1") is not None


def test_parse_check_rejects_unknown_kind():
    with pytest.raises(ValueError, match="未知 check 表达式"):
        _parse_check("regex:^a")


def test_parse_check_rejects_malformed_expression():
    with pytest.raises(ValueError, match="未知 check 表达式"):
        _parse_check("nocolon")


def test_build_schema_covers_every_column(contract, raw_df):
    schema = _build_schema(contract.schema, list(raw_df.columns), "target")
    assert set(schema.columns.keys()) == set(raw_df.columns)


def test_expected_columns_enforces_exact_set(contract, raw_df):
    from omegaconf import OmegaConf as OC

    cfg = OC.create(
        {
            "version": "1.0",
            "schema": {
                "columns": {"target": {"dtype": "int8", "nullable": False}},
                "features": {"dtype": "float64", "nullable": False},
                "expected_columns": ["target", "mean radius"],
            },
        }
    )
    extra = raw_df.copy()
    extra["surprise"] = 1.0
    with pytest.raises(ContractError):
        validate(extra, cfg, "target", stage="raw")


def test_contract_summary_reports_version(contract, raw_df):
    summary = contract_summary(raw_df, contract, "target")
    assert summary["contract_version"] == "1.0"
    assert summary["target_column"] == "target"
    assert summary["target_missing"] == 0
    assert summary["n_features"] == 30


def test_contract_without_dataset_section_raises():
    with pytest.raises(ContractError):
        load_contract(OmegaConf.create({}))
