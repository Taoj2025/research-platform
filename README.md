# ResLab —— 科研工作平台

> 覆盖「数据采集 → 数据处理 → 数据分析 → 可视化 → 数据挖掘 → 特征建模 → 预测 → 模型部署 → 实验结果 → 论文写作」全流程的科研操作系统。
> 方法论层继承 Supervisor-Skills，工程层借鉴 AgiLab 的可复现范式。详见 `../科研工作平台设计方案.md`。

当前进度：**P0 骨架** —— 打通「采集 → 处理 → 特征 → 建模 → 评估 → MLflow」最小可复现闭环。

## 快速开始

```bash
uv sync                     # 安装依赖（Python 3.12）
uv run python run.py        # 运行一次完整实验（默认 breast_cancer + logistic）
uv run python run.py model=random_forest   # 切换模型
uv run python run.py seed=7                # 覆盖随机种子
```

运行后：
- 数据落盘 `data/raw/`、`data/processed/`
- 图表生成 `reports/figures/`
- 实验记录在 `mlruns/`（可用 `uv run mlflow ui` 打开追踪面板）

## 目录结构

见设计方案 §6；核心代码在 `src/reslab/`，配置在 `configs/`。

## 可复现验收

换一台机器，执行 `uv sync && uv run python run.py`，`mlruns/` 中应得到相同的
accuracy / f1 / roc_auc 指标（同 seed）。
