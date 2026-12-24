"""阶段 2：数据处理。

raw -> interim -> processed：去重、契约校验、缺失处理、类型规整、质量检查。
契约由 configs/dataset/<name>.yaml 声明，校验逻辑见 contract.py。
"""

import json
from pathlib import Path
from typing import Tuple

import pandas as pd
from omegaconf import DictConfig, OmegaConf

from .contract import ContractError, contract_summary, validate, write_contract_snapshot
from .paths import DATA_INTERIM, DATA_PROCESSED, DATA_RAW, REPORTS


def _quality_report(df: pd.DataFrame, raw_rows: int, contract: DictConfig, target: str) -> dict:
    """汇总数据质量指标，写入 reports/quality_<dataset>.json。"""
    report = {
        "dataset": str(contract.get("name", "unknown")),
        "contract_version": str(contract.get("version", "unknown")),
        "raw_rows": int(raw_rows),
        "processed_rows": int(len(df)),
        "rows_removed": int(raw_rows - len(df)),
        "n_columns": int(len(df.columns)),
        "n_features": int(len(df.columns) - 1),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "target_distribution": {str(k): int(v) for k, v in df[target].value_counts().items()},
        "target_positive_rate": round(float(df[target].mean()), 6),
        "feature_dtype_counts": {str(k): int(v) for k, v in df.dtypes.value_counts().items()},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS / f"quality_{contract.get('name', 'dataset')}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def process(
    contract: DictConfig,
    dataset_name: str = "breast_cancer",
    target: str = "target",
) -> Tuple[Path, dict]:
    """执行清洗管道：raw -> interim -> processed。

    返回 (processed 数据路径, 元信息字典)。
    契约校验失败时抛 ContractError，阻断下游。
    """
    raw_path = DATA_RAW / dataset_name / "breast_cancer.csv"
    df = pd.read_csv(raw_path)
    n_before = len(df)

    # 1) 去重
    df = df.drop_duplicates()

    # 2) 入口契约校验：raw 必须满足声明的 schema（dtype 强转 + 值域检查）
    df = validate(df, contract, target, stage="raw")

    # 3) 落盘 interim：契约校验后的干净快照，作为 raw->processed 的可审计中间层
    interim_dir = DATA_INTERIM / dataset_name
    interim_dir.mkdir(parents=True, exist_ok=True)
    interim_path = interim_dir / "breast_cancer.parquet"
    df.to_parquet(interim_path, index=False)

    # 4) 出口契约校验：processed 出口再校验一次，防止中间步骤破坏契约
    df = validate(df, contract, target, stage="processed")

    # 5) 落盘 processed
    out_dir = DATA_PROCESSED / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "breast_cancer.parquet"
    df.to_parquet(out_path, index=False)

    # 6) 契约快照 + 质量报告
    write_contract_snapshot(contract, out_dir, dataset_name)
    quality = _quality_report(df, n_before, contract, target)

    meta = {
        "raw_rows": n_before,
        "processed_rows": len(df),
        "n_columns": len(df.columns),
        "n_features": len(df.columns) - 1,
        "interim_path": str(interim_path),
        **contract_summary(df, contract, target),
    }
    print(
        f"[process] 清洗完成 -> {out_path} "
        f"(rows {n_before} -> {len(df)}, interim -> {interim_path.name})"
    )
    return out_path, meta
