# ResLab —— 科研工作平台

> 覆盖「数据采集 → 数据处理 → 数据分析 → 可视化 → 数据挖掘 → 特征建模 → 预测 → 模型部署 → 实验结果 → 论文写作」全流程的科研操作系统。
> 方法论层继承 Supervisor-Skills，工程层借鉴 AgiLab 的可复现范式。详见 `../科研工作平台设计方案.md`。

当前进度：**P3 部署链** —— 阶段 1–9 全部打通，从数据采集到模型上线服务形成闭环。

## 快速开始

```bash
uv sync                     # 安装依赖（Python 3.12）
uv run streamlit run console.py   # 交互式操作台（可点击运行各阶段，推荐入口）
uv run python run.py        # 基线实验（采集→处理→EDA→特征→建模→评估→MLflow）
uv run python analyze.py    # 分析链（EDA→可视化→挖掘：聚类/降维/异常检测）
uv run python experiment.py # 方法学实验（交叉验证→Optuna 搜索→消融→多模型对比→论文图）
uv run python claims.py     # 生成主张-证据链 docs/claims.md 并做门控校验
uv run python deploy.py     # 部署（ONNX 导出→一致性校验→MLflow Registry）
uv run uvicorn serve.app:app --port 8000   # 启动推理服务
```

## 交互式操作台（console.py）

不想记命令？用 Web 操作台：`uv run streamlit run console.py`，浏览器里**点选**即可走完整流程。

- 侧边栏选模型 / 随机种子 / 测试集比例 / CV 折数 / Optuna trial 数；
- 每个阶段一张卡片 + 「▶ 运行」按钮，**逐阶段点击运行**，结果内联展示；
- 阶段之间带依赖提示（例如方法学/部署/主张需要先跑通前面的数据阶段）；
- 底部「🚀 一键全流程」按依赖顺序跑通 采集→处理→建模→方法学→部署→主张。

常用覆盖：
```bash
uv run python run.py model=random_forest   # 切换模型
uv run python run.py seed=7                # 覆盖随机种子
uv run python experiment.py cv.n_splits=10 tuning.n_trials=50
```

运行后：
- 数据落盘 `data/raw/`、`data/interim/`、`data/processed/`
- 报告与图表生成 `reports/`（`eda_*.html`、`quality_*.json`、`figures/`、`paper_figures/`、`experiments/`）
- 主张证据链 `docs/claims.md`（**入库**，长期维护）
- 部署产物 `models/`（ONNX + manifest.json，不入库，可重新生成）
- 实验记录在 `mlruns/` 与 `mlflow.db`（可用 `uv run mlflow ui` 打开追踪面板）

## 阶段与模块对照

| 阶段 | 模块 | 入口 |
|---|---|---|
| 1 采集 | `src/reslab/ingest.py` | `run.py` |
| 2 处理 | `src/reslab/process.py` + `src/reslab/contract.py` | `run.py` |
| 3 分析 | `src/reslab/analysis.py` | `run.py` / `analyze.py` |
| 4 可视化 | `src/reslab/viz.py` / `src/reslab/paper_figures.py` | `analyze.py` / `experiment.py` |
| 5 挖掘 | `src/reslab/mining.py` | `analyze.py` |
| 6 特征 | `src/reslab/features.py` | `run.py` |
| 7 建模 | `src/reslab/model.py` / `src/reslab/experiment.py` | `run.py` / `experiment.py` |
| 8 评估 | `src/reslab/evaluate.py` / `src/reslab/claims.py` | `run.py` / `claims.py` |
| 9 部署 | `src/reslab/deploy.py` + `serve/app.py` | `deploy.py` |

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

## 方法学（experiment.py）

| 能力 | 说明 |
|---|---|
| **交叉验证** | k 折分层 CV，报告均值±标准差；所有模型共用同一组折，保证可比 |
| **超参搜索** | Optuna TPE，目标为 CV roc_auc；按模型定义搜索空间 |
| **消融实验** | 逐项关闭管道组件，量化 ΔROC-AUC 贡献 |
| **多模型对比** | 同一 CV 协议下横向评测 7 个候选模型，输出对比表 |

产物落 `reports/experiments/`（对比表 CSV、消融表 CSV、最优超参 JSON）与 `reports/paper_figures/`（论文级 PNG+PDF）。

## 主张-证据链（claims.py）

生成 `docs/claims.md`：每条主张附 `run_id` / 图路径 / 数据版本指针。

证据强度分五级，**措辞上限由等级决定**（用词的强弱跟着证据的强弱走）：

| 等级 | 含义 | 措辞上限 |
|---|---|---|
| `L0_qualitative` | 仅定性观察 | suggests |
| `L1_single_run` | 单次实验 | indicates |
| `L2_cv` | 交叉验证 | demonstrates |
| `L3_cv_ablation` | 交叉验证 + 消融 | establishes |
| `L4_multi_dataset` | 多数据集印证 | strongly establishes |

门控校验会检查每条主张的指针完整性（run 是否存在、图是否存在、等级与证据是否匹配），
不一致即报告问题。

## 部署（deploy.py / serve）

```bash
uv run python deploy.py                # 导出 ONNX + 一致性校验 + 注册 Registry
uv run uvicorn serve.app:app --port 8000
```

部署包含一道**硬门槛**：ONNX 推理结果必须与 sklearn 原生结果一致（容差 1e-5），
不一致直接抛错、拒绝部署——这是杜绝 train/serve skew 的最后一道防线。

接口：

| 端点 | 说明 |
|---|---|
| `GET /health` | 模型版本、特征维度、run_id（探活与灰度核对） |
| `POST /predict` | 单条预测（pydantic 强校验维度） |

## 测试

```bash
uv run pytest tests -q
```

## 溯源链

每个 MLflow run 自动记录溯源信息，可回答「这个指标来自哪个 commit、哪个数据版本」：

| 参数 | 含义 |
|---|---|
| `prov_git_commit` / `prov_git_branch` / `prov_git_dirty` | 代码版本（dirty=True 表示工作区有未提交改动） |
| `prov_dvc_raw` / `prov_dvc_interim` / `prov_dvc_processed` | 三层数据版本的 DVC hash |
| `data_contract_version` | 数据契约版本 |

数据版本由 DVC 管理：`data/raw.dvc`、`data/interim.dvc`、`data/processed.dvc` 是指针文件，
实体在 `.dvc/cache/`。接入远端存储后即可跨机拉取：

```bash
bash scripts/dvc_remote_setup.sh <remote名> <路径或URL>   # 例：s3 s3://<bucket>/reslab
```

远端配置与凭据写入 `~/.dvc/config`（用户级，**不入 Git**）。

## CI

`.github/workflows/ci.yml` 在每次 push/PR 执行：锁定依赖安装 → pytest → 跑实验并校验指标漂移
（与基线 `accuracy=0.9825` / `f1=0.9861` / `roc_auc=0.9954` 不符即失败）。

## 可复现验收

换一台机器，执行：

```bash
git clone <repo> && cd research-platform
uv sync --locked
uv run dvc pull          # 拉取数据（需已配置 remote）
uv run python run.py
```

MLflow 中应得到相同的 accuracy / f1 / roc_auc 指标（同 seed）。
当前基线：`accuracy=0.9825`、`f1=0.9861`、`roc_auc=0.9954`。
