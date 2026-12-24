"""阶段 10 前置入口：生成主张-证据链（docs/claims.md）。

把散落在 MLflow / reports / figures 里的证据收敛成一份可审阅、可门控校验的文件。
用法：
    uv run python claims.py
"""

import json
from pathlib import Path
from typing import Dict, Optional

import mlflow
import pandas as pd

from .claims import (
    build_claims_from_results,
    gate_check,
    load_claims,
    validate_claims,
    write_claims,
)
from .paths import CLAIMS, MLFLOW_DB, REPORTS
from .provenance import dvc_data_version
from .paths import ROOT


def _latest_run(experiment_name: str):
    """取指定实验的最新 run 对象。"""
    mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB.resolve().as_posix()}")
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return None
    runs = mlflow.search_runs([exp.experiment_id], order_by=["attributes.start_time DESC"], max_results=1)
    if not len(runs):
        return None
    run_id = runs["run_id"].iloc[0] if "run_id" in runs.columns else runs.iloc[0]["run_id"]
    return mlflow.MlflowClient().get_run(run_id)


def _latest_run_id(experiment_name: str) -> Optional[str]:
    """取指定实验的最新 run_id。"""
    run = _latest_run(experiment_name)
    return run.info.run_id if run is not None else None


def _latest_baseline_metrics(experiment_name: str) -> Dict[str, float]:
    """取基线实验最新 run 的指标。"""
    run = _latest_run(experiment_name)
    if run is None:
        return {}
    return {k: float(v) for k, v in run.data.metrics.items()}


def build_claims_report() -> dict:
    """从已有实验产物构造 claims，写盘并做门控校验。"""
    comparison_path = REPORTS / "experiments" / "experiment_model_comparison.csv"
    ablation_path = REPORTS / "experiments" / "experiment_ablation.csv"

    comparison = pd.read_csv(comparison_path) if comparison_path.exists() else None
    ablation = pd.read_csv(ablation_path) if ablation_path.exists() else None

    if comparison is None:
        raise FileNotFoundError(
            f"[claims] 未找到 {comparison_path}，请先运行 uv run python experiment.py"
        )

    run_ids = {
        "baseline": _latest_run_id("reslab_p0") or "",
        "methodology": _latest_run_id("reslab_p0_methodology") or "",
    }
    baseline_metrics = _latest_baseline_metrics("reslab_p0")

    figures = {
        "fig01_model_comparison": str(REPORTS / "paper_figures" / "fig01_model_comparison.png"),
        "fig02_ablation": str(REPORTS / "paper_figures" / "fig02_ablation.png"),
        "fig03_cv_folds": str(REPORTS / "paper_figures" / "fig03_cv_folds.png"),
        "confusion_matrix": str(REPORTS / "figures" / "confusion_matrix.png"),
    }

    data_versions = {
        "raw": dvc_data_version(ROOT / "data" / "raw.dvc") or "unknown",
        "interim": dvc_data_version(ROOT / "data" / "interim.dvc") or "unknown",
        "processed": dvc_data_version(ROOT / "data" / "processed.dvc") or "unknown",
    }

    claims = build_claims_from_results(
        comparison=comparison,
        ablation=ablation,
        baseline_metrics=baseline_metrics,
        run_ids=run_ids,
        figures=figures,
        data_versions=data_versions,
    )

    out_path = write_claims(claims)

    problems = validate_claims(claims)
    print(f"[claims] 已生成 -> {out_path}（{len(claims)} 条主张）")
    if problems:
        print("[claims] 门控校验发现问题：")
        for cid, msgs in problems.items():
            for m in msgs:
                print(f"  - {cid}: {m}")
    else:
        print("[claims] 门控校验通过：所有主张的证据指针完整")

    return {
        "claims_path": str(out_path),
        "n_claims": len(claims),
        "gate_problems": problems,
    }


def verify_claims() -> dict:
    """只做门控校验（不重新生成），供 CI 使用。"""
    claims = load_claims()
    if not claims:
        return {"n_claims": 0, "gate_problems": {}, "status": "no_claims"}
    problems = gate_check(claims)
    return {
        "n_claims": len(claims),
        "gate_problems": problems,
        "status": "pass" if not problems else "fail",
    }
