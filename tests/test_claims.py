"""P2 产出链测试：主张校验、证据门控、claims.md 生成与反解。"""

from pathlib import Path

import pytest

from reslab.claims import (
    Claim,
    EVIDENCE_LEVELS,
    build_claims_from_results,
    gate_check,
    load_claims,
    render_claims_md,
    validate_claims,
    write_claims,
)
from reslab.paths import CLAIMS


def test_evidence_levels_are_ordered():
    values = [EVIDENCE_LEVELS[k] for k in EVIDENCE_LEVELS]
    assert values == sorted(values)


def test_claim_without_evidence_is_invalid():
    c = Claim(claim_id="X1", text="some claim", evidence_level="L1_single_run")
    problems = c.validate()
    assert any("无法支撑主张" in p for p in problems)


def test_cv_level_claim_requires_run_reference():
    c = Claim(
        claim_id="X2",
        text="model wins",
        evidence_level="L2_cv",
        metrics={"roc_auc": 0.99},
    )
    problems = c.validate()
    assert any("run 引用" in p for p in problems)


def test_valid_claim_has_no_problems():
    c = Claim(
        claim_id="X3",
        text="model wins",
        evidence_level="L2_cv",
        metrics={"roc_auc": 0.99},
        run_ids=["abc123"],
    )
    assert c.validate() == []


def test_missing_figure_is_detected(tmp_path):
    c = Claim(
        claim_id="X4",
        text="model wins",
        evidence_level="L2_cv",
        metrics={"roc_auc": 0.99},
        run_ids=["abc123"],
        figures=[str(tmp_path / "missing.png")],
    )
    problems = validate_claims([c])
    assert "X4" in problems
    assert any("图不存在" in p for p in problems["X4"])


def test_strength_limit_tightens_with_evidence():
    weak = Claim(claim_id="A", text="t", evidence_level="L1_single_run")
    strong = Claim(claim_id="B", text="t", evidence_level="L3_cv_ablation")
    assert weak.allowed_strength != strong.allowed_strength


def test_render_contains_required_sections():
    c = Claim(
        claim_id="C5",
        text="证据充分",
        evidence_level="L2_cv",
        metrics={"roc_auc": 0.995},
        run_ids=["run1"],
    )
    md = render_claims_md([c])
    assert "# 主张与证据链" in md
    assert "## 证据强度等级" in md
    assert "### C5" in md
    assert "roc_auc" in md


def test_write_and_reload_claims(tmp_path):
    path = tmp_path / "claims.md"
    c = Claim(
        claim_id="C6",
        text="可反解的主张",
        evidence_level="L2_cv",
        metrics={"roc_auc": 0.987},
        run_ids=["run-xyz"],
    )
    write_claims([c], path)
    assert path.exists()

    loaded = load_claims(path)
    assert len(loaded) == 1
    assert loaded[0].claim_id == "C6"
    assert loaded[0].metrics["roc_auc"] == pytest.approx(0.987)
    assert "run-xyz" in loaded[0].run_ids


def test_gate_check_on_generated_file():
    claims = load_claims(CLAIMS)
    if not claims:
        pytest.skip("claims.md 尚未生成，先运行 uv run python claims.py")
    problems = gate_check(claims)
    assert problems == {}, f"门控校验失败: {problems}"


def test_build_claims_from_results_creates_three_claims():
    import pandas as pd

    comparison = pd.DataFrame(
        [
            {"model": "logistic", "roc_auc_mean": 0.995, "roc_auc_std": 0.005,
             "f1_mean": 0.979, "f1_std": 0.01, "accuracy_mean": 0.974, "accuracy_std": 0.01},
            {"model": "lda", "roc_auc_mean": 0.990, "roc_auc_std": 0.006,
             "f1_mean": 0.970, "f1_std": 0.02, "accuracy_mean": 0.960, "accuracy_std": 0.02},
        ]
    )
    ablation = pd.DataFrame(
        [
            {"variant": "full", "removed": "-", "roc_auc_mean": 0.995, "roc_auc_std": 0.005,
             "f1_mean": 0.979, "delta_roc_auc": 0.0},
            {"variant": "without_scaler", "removed": "scaler", "roc_auc_mean": 0.990,
             "roc_auc_std": 0.005, "f1_mean": 0.960, "delta_roc_auc": -0.005},
        ]
    )
    claims = build_claims_from_results(
        comparison=comparison,
        ablation=ablation,
        baseline_metrics={"accuracy": 0.9825, "f1": 0.9861, "roc_auc": 0.9954},
        run_ids={"baseline": "r1", "methodology": "r2"},
        figures={"fig01_model_comparison": "f1.png", "fig02_ablation": "f2.png"},
        data_versions={"processed": "abc"},
    )
    assert len(claims) == 3
    assert claims[0].evidence_level == "L2_cv"
    assert claims[1].evidence_level == "L3_cv_ablation"
    assert all(c.run_ids for c in claims)
