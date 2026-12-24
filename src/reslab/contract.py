"""数据契约校验 —— 把 configs/dataset/<name>.yaml 的 schema 声明转成 pandera 强校验。

设计文档 §7.1：每个数据集声明 schema，在管道入口(raw)/出口(processed)强校验，
任何一步不满足即抛 ContractError，阻断下游。

schema 支持的字段（见 configs/dataset/breast_cancer.yaml）：
  columns.<col>:
    dtype: int8|int16|int32|int64|float32|float64|str|bool|category
    nullable: bool
    checks: ["isin:[0,1]", "gte:0.0", "gt:0", "lte:1.0", "lt:1", "eq:0"]
  features:             # 应用于所有非显式声明的特征列
    dtype / nullable / min / max / checks
  expected_columns:     # 可选；声明后强制列集合完全一致（多列/缺列均报错）
"""

from typing import List

import numpy as np
import pandera.pandas as pa
from omegaconf import DictConfig, OmegaConf

_DTYPE_MAP = {
    "int8": np.int8,
    "int16": np.int16,
    "int32": np.int32,
    "int64": np.int64,
    "float32": np.float32,
    "float64": np.float64,
    "str": str,
    "string": str,
    "bool": bool,
    "category": "category",
}


class ContractError(ValueError):
    """数据契约校验失败。"""


def _coerce_value(v: str):
    v = v.strip()
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            continue
    return v


def _parse_check(expr: str) -> pa.Check:
    """把 "isin:[0,1]" / "gte:0.0" 等字符串表达式解析为 pandera Check。"""
    name, _, arg = expr.partition(":")
    name = name.strip()
    if name == "isin":
        vals = [_coerce_value(x) for x in arg.strip("[]").split(",") if x.strip()]
        return pa.Check.isin(vals)
    if name == "gte":
        return pa.Check.greater_than_or_equal_to(float(arg))
    if name == "gt":
        return pa.Check.greater_than(float(arg))
    if name == "lte":
        return pa.Check.less_than_or_equal_to(float(arg))
    if name == "lt":
        return pa.Check.less_than(float(arg))
    if name == "eq":
        return pa.Check.equal_to(_coerce_value(arg))
    raise ValueError(f"[contract] 未知 check 表达式: {expr!r}（应形如 'isin:[0,1]'）")


def _make_column(name: str, spec) -> pa.Column:
    checks = [_parse_check(c) for c in spec.get("checks", [])]
    if spec.get("min") is not None:
        checks.append(pa.Check.greater_than_or_equal_to(float(spec["min"])))
    if spec.get("max") is not None:
        checks.append(pa.Check.less_than_or_equal_to(float(spec["max"])))
    dtype = _DTYPE_MAP[str(spec["dtype"])]
    return pa.Column(dtype, nullable=bool(spec.get("nullable", False)), checks=checks, name=name)


def _build_schema(schema_cfg, df_columns: List[str], target: str) -> pa.DataFrameSchema:
    """按数据实际列 + 契约声明构建 pandera schema。

    - 显式列（如 target）用 columns.<col> 的约束；
    - 其余特征列用 features 段的统一约束；
    - 若声明了 expected_columns，则按该清单构建并启用 strict（列集合必须完全一致）。
    """
    explicit = dict(schema_cfg.columns)
    expected = schema_cfg.get("expected_columns")

    if expected:
        source_columns = list(expected)
        strict = True
    else:
        source_columns = df_columns
        strict = False

    columns = {}
    for col in source_columns:
        if col in explicit:
            spec = explicit[col]
        elif col != target and "features" in schema_cfg:
            spec = schema_cfg.features
        else:
            continue
        columns[col] = _make_column(col, spec)
    return pa.DataFrameSchema(columns=columns, coerce=True, strict=strict)


def validate(df, contract, target: str, stage: str = "processed"):
    """按契约校验 df，必要时强转 dtype；失败抛 ContractError。"""
    schema_cfg = contract.schema
    schema = _build_schema(schema_cfg, list(df.columns), target)
    try:
        return schema.validate(df, lazy=True)
    except (pa.errors.SchemaError, pa.errors.SchemaErrors) as exc:
        detail = getattr(exc, "message", None) or str(exc)
        raise ContractError(f"[contract] {stage} 阶段校验失败：\n{detail}") from exc


def contract_summary(df, contract, target: str) -> dict:
    """契约执行摘要（供 MLflow 记录，值必须为基本类型）。"""
    return {
        "contract_version": str(contract.get("version", "unknown")),
        "target_column": str(target),
        "target_positive_rate": round(float(df[target].mean()), 6),
        "target_missing": int(df[target].isna().sum()),
        "n_features": int(len(df.columns) - 1),
    }


def write_contract_snapshot(contract, out_dir, dataset_name: str) -> str:
    """把当前契约快照写入 out_dir，作为可追溯证据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "contract_snapshot.yaml"
    OmegaConf.save(config=contract, f=str(path))
    return str(path)


def load_contract(cfg: DictConfig) -> DictConfig:
    """从 Hydra 配置中取出数据集契约（configs/dataset/<name>.yaml 已在 cfg.dataset 中）。"""
    if "dataset" not in cfg:
        raise ContractError("[contract] 配置缺少 dataset 段，无法定位数据契约")
    return cfg.dataset
