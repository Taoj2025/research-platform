"""随机种子管理 —— 可复现性支柱之一。

保证在「代码 + 数据 + 配置 + 环境 + 种子」五要素中，随机性也被固定。
"""

import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """固定 Python 与 NumPy 的随机源；sklearn 各 API 通过 random_state 单独传入。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
