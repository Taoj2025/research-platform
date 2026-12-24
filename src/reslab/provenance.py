"""溯源信息采集 —— 把「代码版本 + 数据版本」写进实验记录。

设计方案 §9 六要素闭环要求：每个 run 能回答
「这张图/这个指标来自哪个 commit、哪个数据版本、哪个契约」。

本模块只读采集，不做任何写操作；采集不到时返回 None 而不是报错，
保证在无 Git/DVC 的环境（如 CI 容器、他人克隆）下实验仍能跑通。
"""

import subprocess
from pathlib import Path
from typing import Optional

from .paths import ROOT


def _run_git(args: list) -> Optional[str]:
    """执行 git 命令，失败或无输出时返回 None。"""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            encoding="utf-8",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    out = result.stdout.strip()
    return out or None


def git_commit() -> Optional[str]:
    """当前 commit 短 hash。"""
    return _run_git(["rev-parse", "--short", "HEAD"])


def git_branch() -> Optional[str]:
    """当前分支名。"""
    return _run_git(["rev-parse", "--abbrev-ref", "HEAD"])


def git_dirty() -> bool:
    """工作区是否有未提交改动（True 表示结果可能无法完全复现）。"""
    status = _run_git(["status", "--porcelain"])
    return bool(status)


def dvc_data_version(dvc_file: Path) -> Optional[str]:
    """读取 .dvc 指针文件里的数据版本 hash。

    dvc_file 例如 data/processed.dvc；文件缺失或格式不符时返回 None。
    """
    if not dvc_file.exists():
        return None
    try:
        for line in dvc_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip().lstrip("-").strip()
            if stripped.startswith("md5:"):
                return stripped.split("md5:", 1)[1].strip()
    except OSError:
        return None
    return None


def collect(dataset_name: str = "breast_cancer") -> dict:
    """汇总当前实验的溯源信息，作为 MLflow params 的一部分。

    键名统一加 `prov_` 前缀，避免与数据/模型参数混淆。
    """
    prov = {
        "prov_git_commit": git_commit(),
        "prov_git_branch": git_branch(),
        "prov_git_dirty": git_dirty(),
        "prov_dvc_raw": dvc_data_version(ROOT / "data" / "raw.dvc"),
        "prov_dvc_interim": dvc_data_version(ROOT / "data" / "interim.dvc"),
        "prov_dvc_processed": dvc_data_version(ROOT / "data" / "processed.dvc"),
        "prov_dvc_cache": bool((ROOT / ".dvc" / "cache").exists()),
    }
    return {k: v for k, v in prov.items() if v is not None}
