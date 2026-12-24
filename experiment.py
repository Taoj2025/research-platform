"""方法学实验入口：交叉验证 → 超参搜索 → 消融 → 多模型对比。

用法：
    uv run python experiment.py                          # 默认配置
    uv run python experiment.py cv.n_splits=10           # 改折数
    uv run python experiment.py tuning.n_trials=50        # 改搜索预算
    uv run python experiment.py tuning.model=random_forest
"""

import hydra
from omegaconf import DictConfig

from reslab.experiment_runner import run_methodology_experiment


@hydra.main(version_base=None, config_path="configs", config_name="experiment")
def main(cfg: DictConfig) -> None:
    run_methodology_experiment(cfg)


if __name__ == "__main__":
    main()
