# ResLab —— 科研工作平台

> 覆盖「数据采集 → 数据处理 → 数据分析 → 可视化 → 数据挖掘 → 特征建模 → 预测 → 模型部署 → 实验结果 → 论文写作」全流程的科研操作系统。
> 方法论层继承 Supervisor-Skills，工程层借鉴 AgiLab 的可复现范式。详见 `../科研工作平台设计方案.md`。

当前进度：**P1 数据链** —— 打通「采集 → 处理（契约强校验）→ EDA → 可视化 → 挖掘 → 特征 → 建模 → 评估 → MLflow」闭环。

## 快速开始

```bash
uv sync                     # 安装依赖（Python 3.12）
uv run python run.py        # 建模主链（采集→处理→EDA→特征→建模→评估→MLflow）
uv run python analyze.py    # 分析链（EDA→可视化→挖掘：聚类/降维/异常检测）
uv run python run.py model=random_forest   # 切换模型
uv run python run.py seed=7                # 覆盖随机种子
```

运行后：
- 数据落盘 `data/raw/`、`data/interim/`、`data/processed/`
- 报告与图表生成 `reports/`（`eda_*.html`、`quality_*.json`、`figures/`）
- 实验记录在 `mlruns/` 与 `mlflow.db`（可用 `uv run mlflow ui` 打开追踪面板）

## 阶段与模块对照

| 阶段 | 模块 | 入口 |
|---|---|---|
| 1 采集 | `src/reslab/ingest.py` | `run.py` |
| 2 处理 | `src/reslab/process.py` + `src/reslab/contract.py` | `run.py` |
| 3 分析 | `src/reslab/analysis.py` | `run.py` / `analyze.py` |
| 4 可视化 | `src/reslab/viz.py` | `analyze.py` |
| 5 挖掘 | `src/reslab/mining.py` | `analyze.py` |
| 6 特征 | `src/reslab/features.py` | `run.py` |
| 7 建模 | `src/reslab/model.py` | `run.py` |
| 8 评估 | `src/reslab/evaluate.py` | `run.py` |

## 数据契约

契约声明在 `configs/dataset/<name>.yaml`，由 pandera 在管道**入口(raw)/出口(processed)**双点强校验，
违规即抛 `ContractError` 阻断下游：

```yaml
schema:
  columns:
    target: {dtype: int8, nullable: false, checks: ["isin:[0, 1]"]}
  features:
    dtype: float64
    nullable: false
    min: 0.0
    checks: ["gte:0.0"]
```

支持的 check 表达式：`isin:[a, b]`、`gte:`、`gt:`、`lte:`、`lt:`、`eq:`。

## 测试

```bash
uv run pytest tests -q
```

## 可复现验收

换一台机器，执行 `uv sync && uv run python run.py`，MLflow 中应得到相同的
accuracy / f1 / roc_auc 指标（同 seed）。当前基线：`accuracy=0.9825`、`f1=0.9861`、`roc_auc=0.9954`。
