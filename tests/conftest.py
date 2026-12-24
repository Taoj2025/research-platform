"""测试夹具：提供真实数据与契约配置的共享实例。"""

from pathlib import Path

import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = ROOT / "configs" / "dataset" / "breast_cancer.yaml"


@pytest.fixture(scope="session")
def contract():
    """数据集契约声明。"""
    return OmegaConf.load(CONTRACT_PATH)


@pytest.fixture(scope="session")
def raw_df():
    """原始乳腺癌数据（与 ingest 产出一致）。"""
    import pandas as pd

    path = ROOT / "data" / "raw" / "breast_cancer" / "breast_cancer.csv"
    if not path.exists():
        pytest.skip("原始数据不存在，先运行 uv run python run.py")
    return pd.read_csv(path)
