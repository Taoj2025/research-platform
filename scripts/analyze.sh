#!/usr/bin/env bash
# ResLab 数据分析链：EDA → 可视化 → 数据挖掘
set -euo pipefail
cd "$(dirname "$0")/.."
exec uv run python analyze.py "$@"
