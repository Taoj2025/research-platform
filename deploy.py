"""模型部署入口。

用法：
    uv run python deploy.py                # 导出 ONNX + 校验 + 注册
    uv run python deploy.py model=random_forest
"""

import hydra
from omegaconf import DictConfig

from reslab.deploy_runner import run_deploy, show_registry


@hydra.main(version_base=None, config_path="configs", config_name="deploy")
def main(cfg: DictConfig) -> None:
    if cfg.get("show_registry", False):
        show_registry()
        return
    run_deploy(cfg)


if __name__ == "__main__":
    main()
