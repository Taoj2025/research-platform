"""阶段 2：数据处理。

raw -> processed：去重、缺失校验、类型规整、质量检查，落盘 Parquet。
P0 用轻量断言，生产环境可替换为 great_expectations / pandera 的 schema 强校验。
"""

from pathlib import Path
from typing import Tuple

import pandas as pd

from .paths import DATA_PROCESSED, DATA_RAW


def process(dataset_name: str = "breast_cancer", target: str = "target") -> Tuple[Path, dict]:
    """读取 raw，做基础清洗，落盘 processed parquet。返回 (输出路径, 元信息)。"""
    raw_path = DATA_RAW / dataset_name / "breast_cancer.csv"
    df = pd.read_csv(raw_path)

    n_before = len(df)

    # 1) 去重
    df = df.drop_duplicates()

    # 2) 质量检查：目标列不得缺失
    assert not df[target].isna().any(), f"[process] 目标列 {target} 存在缺失值"

    # 3) 类型规整
    df[target] = df[target].astype("int8")

    # 4) 落盘 processed
    out_dir = DATA_PROCESSED / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "breast_cancer.parquet"
    df.to_parquet(out_path, index=False)

    meta = {"raw_rows": n_before, "processed_rows": len(df), "n_columns": len(df.columns)}
    print(f"[process] 清洗完成 -> {out_path} (rows {n_before} -> {len(df)})")
    return out_path, meta
