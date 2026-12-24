#!/usr/bin/env bash
# ResLab 一键复现：采集 → 处理 → 特征 → 建模 → 评估 → MLflow
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run python run.py "$@"
