#!/usr/bin/env bash
# DVC remote 接入脚本 —— 一次性配置跨机复现所需的远端存储。
#
# 用法：
#   bash scripts/dvc_remote_setup.sh <remote名> <remote路径或URL>
#   例：bash scripts/dvc_remote_setup.sh s3 s3://my-bucket/reslab
#   例：bash scripts/dvc_remote_setup.sh nas /mnt/nas/reslab
#
# 说明：
#   - 远端配置写入 ~/.dvc/config（用户级），**不进 Git**，凭据安全。
#   - 脚本只做 add + 推送 + 校验，不删除任何本地数据。
set -euo pipefail
cd "$(dirname "$0")/.."

REMOTE_NAME="${1:-}"
REMOTE_URL="${2:-}"

if [[ -z "$REMOTE_NAME" || -z "$REMOTE_URL" ]]; then
  echo "用法: bash scripts/dvc_remote_setup.sh <remote名> <remote路径或URL>" >&2
  echo "" >&2
  echo "可用示例：" >&2
  echo "  bash scripts/dvc_remote_setup.sh s3 s3://<bucket>/reslab" >&2
  echo "  bash scripts/dvc_remote_setup.sh oss oss://<bucket>/reslab" >&2
  echo "  bash scripts/dvc_remote_setup.sh nas /mnt/nas/reslab" >&2
  exit 1
fi

echo "[dvc] 配置 remote: $REMOTE_NAME -> $REMOTE_URL"
uv run dvc remote add -d "$REMOTE_NAME" "$REMOTE_URL"

echo "[dvc] 推送本地缓存到远端"
uv run dvc push

echo "[dvc] 校验远端状态"
uv run dvc status -c

echo ""
echo "[dvc] 完成。跨机复现步骤："
echo "  1. git clone <repo> && cd research-platform"
echo "  2. uv sync --locked"
echo "  3. uv run dvc pull        # 拉取数据"
echo "  4. uv run python run.py   # 复现实验"
