# ResLab 任务入口（本机未装 make 时，改用 scripts/reproduce.sh 或 uv run python run.py）

PY := uv run python

.PHONY: reproduce analyze clean help

reproduce: ## 一键复现完整实验（采集→处理→特征→建模→评估→MLflow）
	$(PY) run.py

analyze: ## 数据分析链（EDA→可视化→数据挖掘）
	$(PY) analyze.py

train: reproduce ## 训练（等价 reproduce）

clean: ## 清理数据与产物（保留代码与配置）
	rm -rf data/raw data/processed data/interim mlruns mlflow.db reports/figures outputs

help: ## 显示帮助
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'
