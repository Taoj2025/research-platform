"""Hydra 入口。

用法：
    uv run python run.py                        # 默认配置（breast_cancer + logistic）
    uv run python run.py model=random_forest    # 切换模型
    uv run python run.py seed=7                 # 覆盖种子

所有实验统一从 reslab.run.run_experiment 进入。
"""

import hydra
from omegaconf import DictConfig

from reslab.run import run_experiment


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_experiment(cfg)


if __name__ == "__main__":
    main()
