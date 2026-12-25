# ResLab 任务入口（本机未装 make 时，改用 scripts/*.sh 或 uv run python <entry>.py）

PY := uv run python

console: ## 交互式操作台（Streamlit，可点击运行各阶段）
	uv run streamlit run console.py

.PHONY: console reproduce analyze experiment claims deploy serve test registry clean help

reproduce: ## 一键复现基线实验（采集→处理→EDA→特征→建模→评估→MLflow）
	$(PY) run.py

analyze: ## 数据分析链（EDA→可视化→数据挖掘）
	$(PY) analyze.py

experiment: ## 方法学实验（交叉验证→超参搜索→消融→多模型对比→论文图）
	$(PY) experiment.py

claims: ## 生成主张-证据链 docs/claims.md 并做门控校验
	$(PY) claims.py

deploy: ## 部署（ONNX 导出→一致性校验→MLflow Registry）
	$(PY) deploy.py

serve: ## 启动推理服务（127.0.0.1:8000）
	uv run uvicorn serve.app:app --host 127.0.0.1 --port 8000

registry: ## 列出已注册模型
	$(PY) deploy.py show_registry=true

test: ## 运行测试
	uv run pytest tests -q

train: reproduce ## 训练（等价 reproduce）

clean: ## 清理数据与产物（保留代码与配置）
	rm -rf data/raw data/processed data/interim mlruns mlflow.db reports/figures reports/paper_figures reports/experiments outputs models/onnx

help: ## 显示帮助
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'
