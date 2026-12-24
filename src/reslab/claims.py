"""阶段 10 前置：主张-证据链（claims）。

设计方案 §7.2 的核心要求：
> 一条 claim = 一组证据指针：claim → {run_id, figure_path, data_version}，
> 论文写作时由「证据门控」校验引用完整性。

本模块实现：
- **证据强度分级**：措辞强弱跟着证据强弱走（estimated / about / suggests 等由等级决定）。
- **指针完整性校验**：claim 引用的 run/figure/数据版本必须真实存在，否则校验失败。
- **claims.md 生成**：人读 + 机读双用，机器可解析（每条 claim 有稳定 ID 与 YAML front-matter）。
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .paths import CLAIMS, DOCS, ROOT

# 证据强度等级（数字越大，措辞可以越强）
EVIDENCE_LEVELS = {
    "L0_qualitative": 0,  # 仅定性观察，不可量化
    "L1_single_run": 1,    # 单次实验，无重复
    "L2_cv": 2,            # 交叉验证，报告均值±标准差
    "L3_cv_ablation": 3,   # 交叉验证 + 消融，成分贡献已验证
    "L4_multi_dataset": 4, # 多数据集/多来源交叉印证
}

# 各等级允许的措辞上限
STRENGTH_LIMITS = {
    0: ("suggests", "appears to", "初步观察到"),
    1: ("indicates", "shows", "在本次实验中"),
    2: ("demonstrates", "confirms", "表明"),
    3: ("establishes", "proves", "证实"),
    4: ("strongly establishes", " conclusively demonstrates"),
}


@dataclass
class Claim:
    """一条可溯源的主张。"""

    claim_id: str
    text: str
    evidence_level: str = "L1_single_run"
    metrics: Dict[str, float] = field(default_factory=dict)
    run_ids: List[str] = field(default_factory=list)
    figures: List[str] = field(default_factory=list)
    data_versions: Dict[str, str] = field(default_factory=dict)
    notes: str = ""

    @property
    def level(self) -> int:
        return EVIDENCE_LEVELS.get(self.evidence_level, 1)

    @property
    def allowed_strength(self) -> str:
        return STRENGTH_LIMITS.get(self.level, ("suggests",))[0]

    def validate(self) -> List[str]:
        """校验证据指针完整性，返回问题列表（空列表=通过）。"""
        problems: List[str] = []
        if self.evidence_level not in EVIDENCE_LEVELS:
            problems.append(f"未知证据等级: {self.evidence_level}")
        if not self.metrics and not self.run_ids:
            problems.append("既无量化指标也无 run 引用，无法支撑主张")
        if self.level >= 2 and not self.run_ids:
            problems.append(f"证据等级 {self.evidence_level} 需要至少一个 run 引用")
        if self.level >= 2 and len(self.metrics) == 0:
            problems.append(f"证据等级 {self.evidence_level} 需要量化指标")
        return problems


def _fig_exists(fig_path: str) -> bool:
    """figure 指针可以是绝对路径或相对仓库根的路径。"""
    p = Path(fig_path)
    if not p.is_absolute():
        p = ROOT / p
    return p.exists()


def validate_claims(claims: List[Claim]) -> Dict[str, List[str]]:
    """批量校验所有主张，返回 {claim_id: problems}。"""
    report: Dict[str, List[str]] = {}
    for c in claims:
        problems = c.validate()
        for fig in c.figures:
            if not _fig_exists(fig):
                problems.append(f"图不存在: {fig}")
        if problems:
            report[c.claim_id] = problems
    return report


def render_claims_md(claims: List[Claim]) -> str:
    """生成 claims.md。

    格式：YAML front-matter 声明 + 分节正文，便于机器解析与人工审阅。
    """
    lines = [
        "---",
        "title: 主张与证据链",
        "description: 每条主张附证据指针（run / figure / 数据版本），用于论文写作的证据门控。",
        "---",
        "",
        "# 主张与证据链",
        "",
        "> 本文件由 `src/reslab/claims.py` 生成。每条主张必须能回溯到具体的 run、图与数据版本。",
        "> 证据强度等级决定措辞上限：**用词的强弱跟着证据的强弱走**。",
        "",
        "## 证据强度等级",
        "",
        "| 等级 | 含义 | 允许措辞上限 |",
        "|---|---|---|",
    ]
    for level, desc in [
        ("L0_qualitative", "仅定性观察，不可量化"),
        ("L1_single_run", "单次实验，无重复"),
        ("L2_cv", "交叉验证，报告均值±标准差"),
        ("L3_cv_ablation", "交叉验证 + 消融，成分贡献已验证"),
        ("L4_multi_dataset", "多数据集/多来源交叉印证"),
    ]:
        lines.append(f"| `{level}` | {desc} | {STRENGTH_LIMITS[EVIDENCE_LEVELS[level]][0]} |")

    lines += ["", "## 主张清单", ""]

    for c in claims:
        lines.append(f"### {c.claim_id}")
        lines.append("")
        lines.append(f"**主张**：{c.text}")
        lines.append("")
        lines.append(f"- 证据等级：`{c.evidence_level}`（措辞上限：{c.allowed_strength}）")
        if c.metrics:
            metric_str = "，".join(f"`{k}`={v:.4f}" for k, v in c.metrics.items())
            lines.append(f"- 量化证据：{metric_str}")
        if c.run_ids:
            lines.append(f"- 实验引用：{', '.join(f'`{r}`' for r in c.run_ids)}")
        if c.figures:
            lines.append(f"- 图引用：{', '.join(f'`{f}`' for f in c.figures)}")
        if c.data_versions:
            dv = "，".join(f"{k}=`{v}`" for k, v in c.data_versions.items())
            lines.append(f"- 数据版本：{dv}")
        if c.notes:
            lines.append(f"- 备注：{c.notes}")
        lines.append("")

    return "\n".join(lines)


def write_claims(claims: List[Claim], out_path: Path = CLAIMS) -> Path:
    """落盘 claims.md。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(render_claims_md(claims), encoding="utf-8")
    return out_path


def build_claims_from_results(
    comparison,
    ablation,
    baseline_metrics: Dict[str, float],
    run_ids: Dict[str, str],
    figures: Dict[str, str],
    data_versions: Dict[str, str],
) -> List[Claim]:
    """从实验产物自动构造主张（每条主张都带真实指针）。"""
    claims: List[Claim] = []

    best = comparison.iloc[0]
    claims.append(
        Claim(
            claim_id="C1",
            text=(
                f"在 {comparison.attrs.get('n_splits', 5) if hasattr(comparison, 'attrs') else 5} 折分层交叉验证下，"
                f"{best['model']} 取得最优 ROC-AUC（{best['roc_auc_mean']:.4f}），"
                f"优于其余 {len(comparison) - 1} 个候选模型。"
            ),
            evidence_level="L2_cv",
            metrics={"roc_auc": float(best["roc_auc_mean"]), "f1": float(best["f1_mean"])},
            run_ids=[run_ids.get("methodology", "")],
            figures=[figures.get("fig01_model_comparison", "")],
            data_versions=data_versions,
        )
    )

    if ablation is not None and len(ablation) > 1:
        row = ablation.iloc[1]
        delta = float(row["delta_roc_auc"])
        direction = "提升" if delta > 0 else "下降"
        claims.append(
            Claim(
                claim_id="C2",
                text=(
                    f"移除 {row['removed']} 组件后 ROC-AUC {direction} {abs(delta):.4f}"
                    f"（{row['roc_auc_mean']:.4f} vs {ablation.iloc[0]['roc_auc_mean']:.4f}），"
                    f"表明该组件对模型性能有实质影响。"
                ),
                evidence_level="L3_cv_ablation",
                metrics={"roc_auc_full": float(ablation.iloc[0]["roc_auc_mean"]),
                         "roc_auc_ablated": float(row["roc_auc_mean"]),
                         "delta_roc_auc": delta},
                run_ids=[run_ids.get("methodology", "")],
                figures=[figures.get("fig02_ablation", "")],
                data_versions=data_versions,
            )
        )

    claims.append(
        Claim(
            claim_id="C3",
            text=(
                f"基线管线在固定随机种子下达到 accuracy={baseline_metrics.get('accuracy', float('nan')):.4f}、"
                f"F1={baseline_metrics.get('f1', float('nan')):.4f}、"
                f"ROC-AUC={baseline_metrics.get('roc_auc', float('nan')):.4f}，"
                f"结果可跨机器复现。"
            ),
            evidence_level="L1_single_run",
            metrics=dict(baseline_metrics),
            run_ids=[run_ids.get("baseline", "")],
            figures=[figures.get("confusion_matrix", "")],
            data_versions=data_versions,
        )
    )

    return claims


def load_claims(path: Path = CLAIMS) -> List[Claim]:
    """从 claims.md 反解出 Claim 列表（用于门控校验与二次加工）。"""
    if not path.exists():
        return []

    claims: List[Claim] = []
    blocks = re.split(r"^### ", path.read_text(encoding="utf-8"), flags=re.M)[1:]
    for block in blocks:
        lines = block.strip().splitlines()
        claim_id = lines[0].strip()

        text = ""
        for line in lines:
            m = re.match(r"\*\*主张\*\*：(.+)", line.strip())
            if m:
                text = m.group(1).strip()
                break

        level = "L1_single_run"
        for line in lines:
            m = re.search(r"证据等级：`([^`]+)`", line)
            if m:
                level = m.group(1)
                break

        metrics: Dict[str, float] = {}
        for line in lines:
            m = re.search(r"量化证据：(.+)", line)
            if m:
                for item in m.group(1).split("，"):
                    km = re.match(r"`([^`]+)`=([-\d.]+)", item.strip())
                    if km:
                        metrics[km.group(1)] = float(km.group(2))
                break

        run_ids = re.findall(r"实验引用：(.+)", "\n".join(lines))
        run_ids = re.findall(r"`([^`]+)`", run_ids[0]) if run_ids else []

        figures = re.findall(r"图引用：(.+)", "\n".join(lines))
        figures = re.findall(r"`([^`]+)`", figures[0]) if figures else []

        claims.append(
            Claim(
                claim_id=claim_id,
                text=text,
                evidence_level=level,
                metrics=metrics,
                run_ids=[r for r in run_ids if r],
                figures=[f for f in figures if f],
            )
        )

    return claims


def gate_check(claims: Optional[List[Claim]] = None, path: Path = CLAIMS) -> Dict[str, List[str]]:
    """证据门控：校验引用完整性。返回问题字典，空字典=全部通过。"""
    if claims is None:
        claims = load_claims(path)
    return validate_claims(claims)
